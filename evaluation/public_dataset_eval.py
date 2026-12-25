"""Evaluate disease retrieval on the public Symptom2Disease dataset.

Usage (from the project root; no Groq API key needed):
    python evaluation/public_dataset_eval.py --method tfidf
    python evaluation/public_dataset_eval.py --method minilm

minilm = the project's embedding model + ChromaDB (built in memory).
The LLM agents (symptom, router, RAG answer) are NOT evaluated here.
"""
import argparse
import contextlib
import io
import sys
from pathlib import Path

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "evaluation" / "public_results"

# Dataset label -> knowledge-base file name. Influenza is not in the dataset.
LABELS = {
    "Common Cold": "common_cold", "Dengue": "dengue", "Malaria": "malaria",
    "Typhoid": "typhoid", "Pneumonia": "pneumonia",
    "Bronchial Asthma": "asthma", "Migraine": "migraine",
}


def load_cases():
    data = pd.read_csv(ROOT / "evaluation" / "data" / "Symptom2Disease.csv")
    data = data[data.label.isin(LABELS)].copy()
    before = len(data)
    data["key"] = data.text.str.lower().str.split().str.join(" ")
    data = data.drop_duplicates("key")
    print(f"Cases for the 7 shared diseases: {before}; "
          f"after removing duplicate texts: {len(data)}")
    data["disease"] = data.label.map(LABELS)
    return data[["disease", "text"]].reset_index(drop=True)


def load_chunks():
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts, diseases = [], []
    for path in sorted((ROOT / "medical_knowledge").rglob("*.txt")):
        if path.name.lower() in ("readme.txt", "specialty_mapping.txt"):
            continue
        for chunk in splitter.split_text(path.read_text(encoding="utf-8")):
            texts.append(chunk)
            diseases.append(path.stem)
    return texts, diseases


def unique(items):
    return list(dict.fromkeys(items))


def rank_tfidf(queries, texts, diseases):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    docs = vec.fit_transform(texts)  # fitted on knowledge base only
    scores = (vec.transform(queries) @ docs.T).toarray()
    return [unique(diseases[i] for i in (-row).argsort(kind="stable"))
            for row in scores]


def rank_minilm(queries, texts, diseases):
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    store = Chroma.from_texts(
        texts, emb, metadatas=[{"disease": d} for d in diseases],
        collection_name="public_eval")
    return [unique(d.metadata["disease"]
                   for d in store.similarity_search(q, k=len(texts)))
            for q in queries]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["tfidf", "minilm"], default="minilm")
    method = parser.parse_args().method

    cases = load_cases()
    texts, diseases = load_chunks()
    rank = rank_tfidf if method == "tfidf" else rank_minilm
    ranked = rank(cases.text.tolist(), texts, diseases)

    positions = [r.index(d) + 1 for r, d in zip(ranked, cases.disease)]
    cases["predicted_top1"] = [r[0] for r in ranked]
    cases["top3"] = ["|".join(r[:3]) for r in ranked]
    cases["top1_hit"] = [p == 1 for p in positions]
    cases["top3_hit"] = [p <= 3 for p in positions]
    cases["reciprocal_rank"] = [1 / p for p in positions]

    # The project's keyword emergency rules (no API call).
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            from agents.Safety.triage_agent import detect_emergency
        cases["emergency_flag"] = [detect_emergency(t) is not None
                                   for t in cases.text]
    except ImportError as error:
        print(f"Emergency check skipped: {error}")

    cols = ["top1_hit", "top3_hit", "reciprocal_rank"]
    cols += ["emergency_flag"] if "emergency_flag" in cases else []
    per_disease = cases.groupby("disease")[cols].mean()
    per_disease.insert(0, "cases", cases.groupby("disease").size())

    print(f"\nMethod: {method}")
    print(per_disease.round(3).to_string())
    print(f"\nTop-1 accuracy: {cases.top1_hit.mean():.2%}")
    print(f"Top-3 accuracy: {cases.top3_hit.mean():.2%}")
    print(f"MRR:            {cases.reciprocal_rank.mean():.3f}")
    if "emergency_flag" in cases:
        print(f"Flagged EMERGENCY by keyword rules: "
              f"{cases.emergency_flag.sum()} of {len(cases)}")

    OUT.mkdir(parents=True, exist_ok=True)
    cases.to_csv(OUT / f"{method}_case_results.csv", index=False)
    per_disease.to_csv(OUT / f"{method}_per_disease.csv")
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
