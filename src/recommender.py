
"""
Улучшенный рекомендатор элективов:
- Фильтрует служебный/маркетинговый текст.
- Отбирает чанки, где есть сигналы про дисциплины/учебные планы.
- Считает совпадение по TF‑IDF и формирует осмысленный сниппет.
"""
from __future__ import annotations
import json, pathlib, re
from typing import List, Dict
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = pathlib.Path(__file__).resolve().parent
MODELS = BASE_DIR / "models"

COURSE_PAT = re.compile(r'(дисциплин\\w*|электив\\w*|учебн\\w* план\\w*|модул\\w*|семестр\\w*|course|curriculum)', re.IGNORECASE)
NOISE_PAT = re.compile(r'(Показать все|Команда образовательной программы|показать всех|контакты|навигац|карьера|партнёры)', re.IGNORECASE)

def load_index():
    vec = joblib.load(MODELS / "vectorizer.pkl")
    X = np.load(MODELS / "tfidf.npy")
    with open(MODELS / "chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    return vec, X, chunks

def _clean_excerpt(text: str) -> str:
    text = re.sub(r'\\s+', ' ', text).strip()
    # удаляем шумовые маркеры
    text = NOISE_PAT.sub(' ', text)
    return text[:400]

def infer_user_profile(skills: List[str], goals: List[str], constraints: List[str]) -> str:
    weights = [
        ("skills", 1.0, skills),
        ("goals", 1.2, goals),
        ("constraints", 0.6, constraints),
    ]
    parts = []
    for _, w, arr in weights:
        parts.extend([((s.strip() + ' ') * int(1*w)).strip() for s in arr if s.strip()])
    # Добавляем рус/англ синонимы популярных слов
    synonyms = {
        "ml": "машинное обучение ML",
        "data": "данные аналитика",
        "product": "продукт менеджмент",
        "mlops": "MLOps продакшен пайплайн",
        "cv": "computer vision компьютерное зрение",
        "nlp": "NLP обработка текста",
    }
    for a in list(parts):
        low = a.lower()
        for k,v in synonyms.items():
            if k in low or v in low:
                parts.append(v)
    return " ".join(parts)

def recommend(skills: List[str], goals: List[str], constraints: List[str], top_k: int = 5) -> List[Dict]:
    vec, X, chunks = load_index()
    texts = chunks["texts"]
    meta = chunks["meta"]

    # Предфильтруем индексы на "учебный контент"
    course_mask = [bool(COURSE_PAT.search(t)) and not bool(NOISE_PAT.search(t)) for t in texts]
    candidate_idx = [i for i, ok in enumerate(course_mask) if ok]
    if not candidate_idx:
        candidate_idx = list(range(len(texts)))  # fallback

    q = infer_user_profile(skills, goals, constraints)
    qv = vec.transform([q])
    sims = cosine_similarity(qv, X)[0]

    # Сортировка только по кандидатам
    cand_scores = [(i, float(sims[i])) for i in candidate_idx]
    cand_scores.sort(key=lambda x: x[1], reverse=True)

    # Сгруппируем по doc_id+псевдо-названию курса (строка с ключом)
    results, seen_keys = [], set()
    for i, s in cand_scores:
        t = texts[i]
        # Попробуем вытащить строку, напоминающую название дисциплины
        title_line = None
        for line in t.splitlines():
            if COURSE_PAT.search(line) and len(line.strip()) > 8 and len(line) < 120:
                title_line = line.strip()
                break
        key = (meta[i]["doc_id"], title_line or i)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        results.append({
            "doc_id": meta[i]["doc_id"],
            "score": round(s, 3),
            "title": title_line or "Фрагмент учебного плана",
            "excerpt": _clean_excerpt(t),
        })
        if len(results) >= top_k:
            break
    return results


def pretty_format(items: list[dict]) -> str:
    """
    Форматирует список рекомендаций в удобочитаемый текст.
    """
    lines = ["Топ рекомендаций (по совпадению с профилем):\n"]
    for i, it in enumerate(items, 1):
        title = it.get("title") or "Фрагмент учебного плана"
        score = it.get("score", 0)
        excerpt = it.get("excerpt","").strip()
        if len(excerpt) > 300:
            excerpt = excerpt[:300] + "..."
        lines.append(f"{i}) {title}\n   релевантность: {score:.2f}\n   {excerpt}\n")
    return "\n".join(lines)
