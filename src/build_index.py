
"""
Построение TF‑IDF индекса по собранным материалам.
Нарезает текст на чанки и сериализует артефакты.
"""
from __future__ import annotations
import os, re, json, pathlib, math
from typing import List, Dict, Tuple
from dataclasses import dataclass
from tqdm import tqdm
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .config import CHUNK_SIZE, CHUNK_OVERLAP

BASE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS = BASE_DIR / "models"
MODELS.mkdir(parents=True, exist_ok=True)

def read_docs() -> List[Tuple[str, str]]:
    items = []
    for p in DATA_DIR.glob("*.text.md"):
        did = p.stem.replace(".text", "")
        txt = p.read_text(encoding="utf-8")
        items.append((did, txt))
    return items

def split_chunks(text: str, size=600, overlap=120) -> List[str]:
    tokens = re.split(r"(\s+)", text)
    chunks, cur = [], []
    cur_len = 0
    for t in tokens:
        cur.append(t)
        cur_len += len(t)
        if cur_len >= size:
            chunks.append("".join(cur).strip())
            # overlap
            keep = "".join(cur)[-overlap:]
            cur = [keep]
            cur_len = len(keep)
    if cur:
        chunks.append("".join(cur).strip())
    return [c for c in chunks if c]

def main():
    docs = read_docs()
    chunk_texts, chunk_meta = [], []
    for did, txt in docs:
        chunks = split_chunks(txt, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        for i, ch in enumerate(chunks):
            chunk_texts.append(ch)
            chunk_meta.append({"doc_id": did, "chunk_id": i})
    # обучаем векторизацию
    vectorizer = TfidfVectorizer(min_df=1, ngram_range=(1,2))
    X = vectorizer.fit_transform(chunk_texts)
    # сериализация
    np.save(MODELS / "tfidf.npy", X.toarray())
    (MODELS / "chunks.json").write_text(json.dumps({"texts": chunk_texts, "meta": chunk_meta}, ensure_ascii=False), encoding="utf-8")
    import joblib
    joblib.dump(vectorizer, MODELS / "vectorizer.pkl")
    print(f"Built index: {X.shape} -> {MODELS}")

if __name__ == "__main__":
    main()
