
"""
Telegram-бот: Q&A через ChatGPT + рекомендации.
"""
from __future__ import annotations
import os, logging, re, json, pathlib
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters, ConversationHandler

from .config import TELEGRAM_BOT_TOKEN
from .recommender import recommend, pretty_format, pretty_format
import openai



logging.basicConfig(level=logging.INFO)
openai.api_key = os.getenv("OPENAI_API_KEY", "")



# --- Проверка релевантности ---
def is_relevant(query: str) -> bool:
    q = query.lower()
    keys = [
        "итмо", "магистр", "магистрат", "учебн", "дисцип", "план",
        "поступ", "предмет", "семестр", "зачет", "экзам",
        "ai", "искусствен", "продукт"
    ]
    return any(k in q for k in keys)

# --- Команды ---
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "Привет! Я бот‑помощник абитуриента ИТМО.\n\n"
        "Я расскажу про две магистерские программы: "
        "«Искусственный интеллект» и «Управление ИИ‑продуктами», "
        "помогу ответами по учебным планам и подскажу элективы.\n\n"
        "Команды:\n"
        "/qa — задать вопрос по программам (через ChatGPT)\n"
        "/recommend — рекомендации по выборным дисциплинам\n"
        "/plan — где посмотреть учебные планы\n"
        "/help — подсказка\n"
    )
    await update.message.reply_text(text)

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Задавайте вопросы только по поступлению/учебным планам/дисциплинам двух программ. "
        "Нерелевантные темы я не обсуждаю. Команды: /qa, /recommend, /plan."
    )

async def plan_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Официальные страницы программ:\n"
        "• Искусственный интеллект — https://abit.itmo.ru/program/master/ai\n"
        "• Управление ИИ‑продуктами — https://abit.itmo.ru/program/master/ai_product"
    )

async def qa_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Задайте свой вопрос по программам ИТМО.")

# --- QA через ChatGPT ---

async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.message is None or not update.message.text:
        return
    q = update.message.text.strip()
    if not is_relevant(q):
        await update.message.reply_text("Похоже, вопрос вне моей тематики. Я отвечаю только по программам ИТМО и учебным планам. Попробуйте переформулировать.")
        return
    # QA через ChatGPT
    try:
        resp = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content":
            "Ты бот-помощник абитуриента ИТМО. Отвечай только по двум магистерским программам: "
            "«Искусственный интеллект» и «Управление ИИ-продуктами». Отвечай кратко и по делу. "
            "Если информации недостаточно, скажи, что не уверен."},
            {"role": "user", "content": q},
            ],
        temperature=0.3,
        max_tokens=600,
        )
        answer = resp["choices"][0]["message"]["content"].strip()
        if not answer:
            raise RuntimeError("Empty answer")
        await update.message.reply_text(answer)
    except Exception as e:
        # Fallback: дружелюбное сообщение
        await update.message.reply_text("Не получилось получить ответ от ChatGPT. Попробуйте переформулировать вопрос или повторить чуть позже.")
def build_app() -> Application:
    token = TELEGRAM_BOT_TOKEN
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN не задан")
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("plan", plan_cmd))
    app.add_handler(CommandHandler("qa", qa_cmd))

    rec_conv = ConversationHandler(
        entry_points=[CommandHandler("recommend", recommend_cmd)],
        states={
            ASK_SKILLS: [MessageHandler(filters.TEXT & ~filters.COMMAND, rec_skills)],
            ASK_GOALS: [MessageHandler(filters.TEXT & ~filters.COMMAND, rec_goals)],
            ASK_CONS: [MessageHandler(filters.TEXT & ~filters.COMMAND, rec_cons)],
        },
        fallbacks=[CommandHandler("cancel", start)],
    )
    app.add_handler(rec_conv)

    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))
    return app

def main():
    app = build_app()
    app.run_polling()

if __name__ == "__main__":
    main()
