
import os

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
# Порог уверенности ответа по релевантности (косинус в TF‑IDF пространстве)
ANSWER_THRESHOLD = float(os.getenv("ANSWER_THRESHOLD", "0.25"))
# Кол-во кандидатов из ретривера
TOP_K = int(os.getenv("TOP_K", "5"))
# Язык и параметры нарезки
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
