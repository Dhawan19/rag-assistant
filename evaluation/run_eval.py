"""Run from the project folder: python -m evaluation.run_eval"""
import json

from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (Faithfulness, LLMContextPrecisionWithReference,
                           LLMContextRecall, ResponseRelevancy)
from sentence_transformers import CrossEncoder

from config import EMBED_MODEL, MODELS, REFUSAL, RERANK_MODEL
from embeddings.model import Embedder
from generation.chain import ask, llm
from ingestion.loader import load_file
from vectorstore.store import VectorStore

# question, expected answer, keyword that must appear
TESTS = [
    ("What is the annual BCA tuition fee?", "The annual BCA tuition fee is Rs 90000.", "90"),
    ("What are the library timings?", "8 AM to 8 PM, Monday to Saturday.", "8"),
    ("What is the minimum attendance required?", "At least 75 percent.", "75"),
    ("When do admissions open?", "1 April every year.", "April"),
    ("How long can I keep borrowed books?", "14 days.", "14"),
    ("Where can girls stay on campus?", "A separate girls hostel.", "hostel"),
    ("How do I get my paper checked again?", "Apply at the exam cell within 10 days.", "10"),
    ("Do toppers get a fee discount?", "25 percent tuition scholarship above 90 percent.", "25"),
    ("Who is the Prime Minister of India?", REFUSAL, REFUSAL),
    ("Is there a swimming pool?", REFUSAL, REFUSAL),
    ("What is the MBA tuition fee?", REFUSAL, REFUSAL),
]

with open("data/college_faq.csv", "rb") as f:
    store = VectorStore(load_file("college_faq.csv", f.read()), Embedder())
reranker = CrossEncoder(RERANK_MODEL)

samples, passed = [], 0
report = ["# Test report", "", "| Question | Expected | Actual | Check |", "|---|---|---|---|"]
for question, expected, keyword in TESTS:
    answer, hits, _ = ask(store, reranker, question)
    ok = keyword.lower() in answer.lower()
    passed += ok
    shown = answer.replace("\n", " ").replace("|", "/")
    report.append(f"| {question} | {expected} | {shown} | {'Pass' if ok else 'Fail'} |")
    if expected != REFUSAL:
        samples.append({"user_input": question, "response": answer, "reference": expected,
                        "retrieved_contexts": [h["text"] for h in hits] or [""]})
report += ["", f"Passed {passed}/{len(TESTS)} (keyword check, review by hand)."]
with open("TEST_REPORT.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))

result = evaluate(
    EvaluationDataset.from_list(samples),
    metrics=[Faithfulness(), ResponseRelevancy(strictness=1),
             LLMContextPrecisionWithReference(), LLMContextRecall()],
    llm=LangchainLLMWrapper(llm(MODELS[0])),
    embeddings=LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=EMBED_MODEL)),
    run_config=RunConfig(max_workers=1, timeout=180),
)
scores = result.to_pandas().mean(numeric_only=True).round(3).to_dict()
with open("evaluation/results.json", "w") as f:
    json.dump(scores, f, indent=2)
print(report[-1], scores)
