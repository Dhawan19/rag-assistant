"""Read common tabular and document formats into cleaned LangChain documents."""
import io
import json
import re
from html.parser import HTMLParser

import fitz  # PyMuPDF
import pandas as pd
from docx import Document as WordDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pptx import Presentation

from config import CHUNK_OVERLAP, CHUNK_SIZE
from utils.security import validate


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def table_docs(df, name, location_prefix=""):
    df = df.replace(r"^\s*$", pd.NA, regex=True)
    key = [c for c in ("question", "answer") if c in df.columns]
    df = df.dropna(subset=key) if key else df.dropna(how="all")
    df = df.astype("string").drop_duplicates()
    return [
        Document(
            page_content=clean(" | ".join(f"{c}: {v}" for c, v in row.items() if pd.notna(v))),
            metadata={
                "source": name,
                "location": f"{location_prefix + ', ' if location_prefix else ''}record {i + 1}",
            },
        )
        for i, row in df.iterrows()
    ]


def load_file(name, data):
    validate(name, data)
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "csv":
        docs = table_docs(pd.read_csv(io.BytesIO(data)), name)
    elif ext == "json":
        payload = json.loads(data.decode("utf-8-sig"))
        if isinstance(payload, dict):
            payload = payload.get("records", payload.get("data", payload))
        frame = pd.json_normalize(payload if isinstance(payload, list) else [payload])
        docs = table_docs(frame, name)
    elif ext in {"xlsx", "xls"}:
        docs = []
        for sheet_name, frame in pd.read_excel(io.BytesIO(data), sheet_name=None).items():
            docs.extend(table_docs(frame, name, location_prefix=f"sheet {sheet_name}"))
    elif ext == "pdf":
        with fitz.open(stream=data, filetype="pdf") as pdf:
            docs = [
                Document(page_content=clean(p.get_text()), metadata={"source": name, "location": f"page {n}"})
                for n, p in enumerate(pdf, 1)
            ]
    elif ext == "docx":
        word = WordDocument(io.BytesIO(data))
        parts = [paragraph.text for paragraph in word.paragraphs if paragraph.text.strip()]
        for table in word.tables:
            parts.extend(" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows)
        docs = [Document(page_content=clean("\n".join(parts)), metadata={"source": name, "location": "document"})]
    elif ext == "pptx":
        presentation = Presentation(io.BytesIO(data))
        docs = []
        for number, slide in enumerate(presentation.slides, 1):
            parts = [shape.text for shape in slide.shapes if getattr(shape, "has_text_frame", False) and shape.text.strip()]
            docs.append(Document(
                page_content=clean("\n".join(parts)),
                metadata={"source": name, "location": f"slide {number}"},
            ))
    elif ext in {"html", "htm"}:
        class TextExtractor(HTMLParser):
            def __init__(self):
                super().__init__()
                self.parts = []

            def handle_data(self, value):
                self.parts.append(value)

        parser = TextExtractor()
        parser.feed(data.decode("utf-8", errors="replace"))
        docs = [Document(page_content=clean(" ".join(parser.parts)), metadata={"source": name, "location": "text"})]
    else:
        text = data.decode("utf-8", errors="replace")
        docs = [Document(page_content=clean(text), metadata={"source": name, "location": "text"})]
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents([d for d in docs if d.page_content])
    if not chunks:
        raise ValueError(f"{name}: no readable text (scanned PDFs are not supported)")
    return chunks
