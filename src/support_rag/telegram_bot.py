"""Telegram bot adapter over SupportService."""

from __future__ import annotations

import logging

from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from support_rag.config import Settings, get_settings
from support_rag.service import SupportService

logger = logging.getLogger(__name__)


def build_telegram_application(
    settings: Settings | None = None,
    service: SupportService | None = None,
) -> Application:
    """Build a python-telegram-bot Application backed by SupportService."""
    cfg = settings or get_settings()
    if not cfg.telegram_bot_token:
        raise ValueError("TELEGRAM_BOT_TOKEN (or SUPPORT_RAG_TELEGRAM_BOT_TOKEN) is required.")

    svc = service or SupportService(settings=cfg)

    async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message:
            await update.message.reply_text(
                "سلام! من دستیار هوشمند پشتیبانی هستم. سوال خود را بپرسید تا راهنماییتون کنم."
            )

    async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message:
            await update.message.reply_text(
                "سوالتون رو در مورد سرورها، GPU، صورتحساب یا تنظیمات شبکه ارسال کنید.\n"
                "/start - شروع گفتگو\n"
                "/stats - وضعیت پایگاه دانش"
            )

    async def stats_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message:
            st = svc.stats()
            await update.message.reply_text(
                f"Provider: {st.provider} ({st.model})\n"
                f"Indexed chunks: {st.indexed_chunks}\n"
                f"Collection: {st.collection_name}"
            )

    async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.text:
            return
        chat_id = str(update.effective_chat.id if update.effective_chat else "tg-default")
        thread_id = f"tg:{chat_id}"
        response = svc.ask(query=update.message.text, thread_id=thread_id)
        await update.message.reply_text(response.answer)

    application = Application.builder().token(cfg.telegram_bot_token).build()
    application.add_handler(CommandHandler("start", start_cmd))
    application.add_handler(CommandHandler("help", help_cmd))
    application.add_handler(CommandHandler("stats", stats_cmd))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    return application


def run_telegram_bot(settings: Settings | None = None) -> None:
    """Start long-polling Telegram bot."""
    app = build_telegram_application(settings=settings)
    logger.info("Starting Telegram bot polling...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)
