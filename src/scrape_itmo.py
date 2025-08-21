
"""
Сборщик данных с официальных страниц магистерских программ ИТМО.
Извлекает чистый текст и таблицы учебных планов.
"""
from __future__ import annotations
import os, re, json, hashlib, pathlib
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
import pandas as pd
from tqdm import tqdm

BASE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROCESSED = DATA_DIR / "processed"
SEEDS = DATA_DIR / "seeds" / "seed_urls.txt"
PROCESSED.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "ITMO-Admission-Bot/1.0 (+https://example.local)"}  # корректный UA

def fetch(url: str) -> str:
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.text

COURSE_KEYWORDS = ['дисциплин', 'электив', 'учебный план', 'courses', 'curriculum']
def clean_text(soup: BeautifulSoup) -> str:
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    # Удаляем навигацию/футер по эвристике
    for cls in ["header", "footer", "menu", "nav"]:
        for tag in soup.select(f".{cls}"):
            tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    # Убираем повторяющиеся служебные куски
    bad = ['Показать все', 'Команда образовательной программы', 'показать всех']
    for b in bad:
        text = text.replace(b, '')
    text = re.sub(r"\n{2,}", "\n", text)
    return text

def extract_tables(html: str) -> list[dict]:
    tables = []
    try:
        dfs = pd.read_html(html, flavor="bs4")
    except ValueError:
        dfs = []
    for i, df in enumerate(dfs):
        # нормализуем названия колонок
        df.columns = [str(c).strip() for c in df.columns]
        # эвристика: учебные планы обычно содержат слова "семестр", "з.е.", "часы", "дисциплина" и т.д.
        if any(k in " ".join(df.columns).lower() for k in ["семестр", "з.е", "зач", "часы", "дисцип", "credit"]):
            tables.append({
                "index": i,
                "columns": list(df.columns),
                "rows": df.fillna("").astype(str).values.tolist()
            })
    return tables

def doc_id(url: str) -> str:
    return hashlib.md5(url.encode("utf-8")).hexdigest()[:12]

def save_artifacts(url: str, html: str, text: str, tables: list[dict]) -> None:
    did = doc_id(url)
    (PROCESSED / f"{did}.raw.html").write_text(html, encoding="utf-8")
    (PROCESSED / f"{did}.text.md").write_text(text, encoding="utf-8")
    meta = {"url": url, "doc_id": did, "tables": tables}
    (PROCESSED / f"{did}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

def main():
    urls = [u.strip() for u in open(SEEDS, encoding="utf-8").read().splitlines() if u.strip()]
    for url in tqdm(urls, desc="Fetch & parse"):
        html = fetch(url)
        soup = BeautifulSoup(html, "lxml")
        text = clean_text(soup)
        tables = extract_tables(html)
        save_artifacts(url, html, text, tables)
    print(f"Saved to: {PROCESSED}")

if __name__ == "__main__":
    main()
