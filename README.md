# College FAQ RAG Chatbot

A Streamlit chatbot that answers questions from an uploaded dataset. It retrieves the most relevant records, shows their sources and similarity scores, and instructs the selected Groq model to refuse unsupported questions.

## Features

- Reads CSV, JSON, Excel (`.xlsx`/`.xls`), PDF, Word (`.docx`), PowerPoint (`.pptx`), TXT, Markdown, and HTML files.
- Removes blank and duplicate tabular rows, chunks long documents, and rejects unsupported, empty, malformed PDF, or oversized uploads.
- Uses Sentence Transformers (`BAAI/bge-small-en-v1.5`) to embed records and FAISS for cosine-similarity search.
- Reranks candidate records with a CrossEncoder before sending context to Groq.
- Offers two Groq model choices: `openai/gpt-oss-20b` and `openai/gpt-oss-120b`.
- Shows retrieved source text, location, similarity, chat history, and basic usage analytics.
- Includes an 11-question grounding evaluation and Ragas metrics.

## Architecture

```text
CSV / JSON / Excel / PDF / Word / PowerPoint / TXT / Markdown / HTML
          ↓
Clean and chunk → BGE-small embeddings → FAISS cosine search (top 12)
          ↓
CrossEncoder reranking → Top-k context → Groq grounded answer → Streamlit sources
```

The index and conversation live in the Streamlit session and reset when it ends. Scanned PDFs need OCR first. Uploaded files are held in memory and are not persisted by the app.

## Setup on Windows

Use Python 3.11 or 3.12. From this project folder, run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace `paste_your_key_here` with a Groq API key. Keep `.env` private; it is excluded by `.gitignore`.

## Run

```powershell
python -m streamlit run app.py
```

Open the local address printed by Streamlit. Select **Datasets**, load the included sample FAQ or upload one or more files, then return to **Chat**. The first indexing run downloads the embedding and reranker models. If no Groq key is configured, the app can load and index files but disables question submission.

## Tests and evaluation

Run the automated ingestion and retrieval checks:

```powershell
python -m pytest
```

With `GROQ_API_KEY` in `.env`, run the factual, paraphrased, and out-of-dataset questions and Ragas evaluation:

```powershell
python -m evaluation.run_eval
```

The command writes `TEST_REPORT.md` with expected and actual answers and grounding checks, and `evaluation/results.json` with the check details and mean Ragas scores. The LLM evaluation uses Groq and can incur API usage. No evaluation scores are included until that command completes successfully.

## Project structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit chat, upload, dataset, and analytics pages |
| `config.py` | Models, thresholds, chunking, and environment settings |
| `data/college_faq.csv` | Included fictional college FAQ dataset |
| `ingestion/loader.py` | Supported file extraction, cleaning, and chunking |
| `embeddings/model.py` | Sentence Transformers embedding model |
| `vectorstore/store.py` | In-memory FAISS index |
| `retrieval/retriever.py` | Similarity thresholding and reranking |
| `generation/chain.py` | Follow-up rewriting and context-only answer prompts |
| `evaluation/run_eval.py` | Grounding checks and Ragas metrics |
| `tests/` | Offline tests for ingestion, validation, and retrieval |
| `screenshots/` | Instructions for capturing genuine app screenshots after setup |

## GitHub

Before pushing, confirm `.env` is not staged. The included `.gitignore` excludes credentials, virtual environments, Python caches, and pytest caches.
