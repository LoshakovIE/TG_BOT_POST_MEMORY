"""точка входа персонального Telegram-ассистента."""

import asyncio
import io
import logging
import re

from aiogram import Bot, Dispatcher, F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandStart
from aiogram.types import BotCommand, Message

from config import Settings
from database import MemoryStore
from llm import OpenRouterClient, ProviderError

settings = Settings.from_environment()
router = Router()
store = MemoryStore(settings.database_path)
model = OpenRouterClient(settings)
user_locks: dict[int, asyncio.Lock] = {}

MEMORY_REQUEST = re.compile(
    r"^\s*(?:пожалуйста,\s*)?(?:запомни|сохрани|запиши)"
    r"(?:\s*,?\s*(?:что|,))?\s+(.+\S)\s*[.!?]*\s*$",
    re.IGNORECASE | re.DOTALL,
)
MEMORY_EMPTY_REQUEST = re.compile(
    r"^\s*(?:пожалуйста,\s*)?(?:запомни|сохрани|запиши)"
    r"\s*(?:что\s*|,\s*)?(?:пожалуйста[.!?]*)?\s*$",
    re.IGNORECASE,
)
MEMORY_CATEGORIES = {
    "project": re.compile(r"\b(?:проект|проектом|работаю над|занимаюсь)\b", re.IGNORECASE),
    "work": re.compile(r"\b(?:работаю|работа|должность|профессия|учусь|учёба|учеба)\b", re.IGNORECASE),
    "preference": re.compile(r"\b(?:предпочитаю|люблю|нравится|не люблю|предпочтение)\b", re.IGNORECASE),
}


def detect_category(text: str) -> str:
    for category, pattern in MEMORY_CATEGORIES.items():
        if pattern.search(text):
            return category
    return "fact"


def split_message(text: str, limit: int = 4000) -> list[str]:
    """Делит ответ на части в пределах максимальной длины сообщения Telegram."""
    parts: list[str] = []
    remaining = text.strip()
    while len(remaining) > limit:
        split_at = remaining.rfind("\n", 0, limit + 1)
        if split_at < limit // 2:
            split_at = remaining.rfind(" ", 0, limit + 1)
        if split_at < limit // 2:
            split_at = limit
        parts.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    if remaining:
        parts.append(remaining)
    return parts


async def respond(message: Message, text: str) -> None:
    for part in split_message(text):
        await message.answer(part)


def authorized(message: Message) -> bool:
    """Принимает только личные сообщения и, по настройке, разрешённые Telegram ID."""
    if message.from_user is None or message.chat.type != "private":
        return False
    return not settings.allowed_user_ids or message.from_user.id in settings.allowed_user_ids


async def save_fact(user_id: int, user_text: str, fact_text: str) -> str:
    fact_text = fact_text.strip()
    embedding = None
    if settings.openrouter_api_key:
        try:
            embedding = await model.embed(fact_text)
        except ProviderError as error:
            logging.warning("Сохранение факта без векторного индекса: %s", error)
    fact_id = store.save_fact(user_id, fact_text, detect_category(fact_text), embedding)
    store.add_message(user_id, "user", user_text)
    answer = f"Запомнил: {fact_text} (факт №{fact_id}). Посмотреть, изменить или удалить факт можно командами /facts, /edit и /forget."
    store.add_message(user_id, "assistant", answer)
    return answer


def record_exchange(message: Message, answer: str) -> None:
    store.add_message(message.from_user.id, "user", message.text or "")
    store.add_message(message.from_user.id, "assistant", answer)


@router.message(CommandStart())
async def start(message: Message) -> None:
    if not authorized(message):
        return
    answer = (
        "Привет! Я персональный ассистент с долговременной памятью. "
        "Факты и историю я храню отдельно для вашего аккаунта и сохраняю после перезапуска.\n\n"
        "Чтобы добавить факт в память, напишите: «Запомни, что я работаю над проектом „Витрина“».\n"
        "Вопросы можно задавать текстом или голосом. Обычные сообщения сохраняются в истории, "
        "но сами по себе фактами не становятся.\n\n"
        "Команды: /remember — сохранить факт, /facts — посмотреть факты, "
        "/edit — изменить факт, /forget — удалить факт, /forget_all да — очистить память, "
        "/clear_history да — очистить переписку, /help — инструкция."
    )
    record_exchange(message, answer)
    await respond(message, answer)


@router.message(Command("help"))
async def help_command(message: Message) -> None:
    if not authorized(message):
        return
    answer = (
        "Факты и история сохраняются в локальной базе данных. Перед ответом я ищу подходящие "
        "воспоминания, ищу совпадения по смыслу и передаю их языковой модели. Поддерживаются текстовые "
        "вопросы, голосовые сообщения и видео-кружки.\n\n"
        "Запомнить факт: /remember Я работаю над проектом «Витрина»\n"
        "Посмотреть факты: /facts\n"
        "Изменить факт: /edit 1 Новый текст факта\n"
        "Удалить факт: /forget 1\n"
        "Удалить все факты: /forget_all да\n"
        "Очистить историю переписки: /clear_history да\n\n"
        "Также можно отправить голосовое сообщение, например: «Запомни, что ...». "
        "История обычных сообщений сохраняется, "
        "но новые факты добавляются в память только по вашей явной просьбе."
    )
    record_exchange(message, answer)
    await respond(message, answer)


@router.message(Command("remember"))
async def remember_command(message: Message) -> None:
    if not authorized(message) or message.from_user is None:
        return
    fact_text = (message.text or "").partition(" ")[2].strip()
    if not fact_text:
        await respond(message, "Укажите факт: /remember Я работаю над проектом «Витрина»")
        return
    await respond(message, await save_fact(message.from_user.id, message.text or "", fact_text))


@router.message(Command("facts"))
async def facts_command(message: Message) -> None:
    if not authorized(message) or message.from_user is None:
        return
    facts = store.list_facts(message.from_user.id)
    answer = (
        "Сохранённых фактов пока нет. Запишите нужный факт командой /remember."
        if not facts
        else "Ваши сохранённые факты:\n" + "\n".join(f"№{fact.id} · {fact.text}" for fact in facts)
    )
    record_exchange(message, answer)
    await respond(message, answer)


@router.message(Command("forget"))
async def forget_command(message: Message) -> None:
    if not authorized(message) or message.from_user is None:
        return
    argument = (message.text or "").partition(" ")[2].strip()
    if not argument.isdecimal():
        await respond(message, "Укажите номер факта: /forget 1. Посмотреть список можно командой /facts.")
        return
    deleted = store.delete_fact(message.from_user.id, int(argument))
    answer = "Факт удалён." if deleted else "Факт с таким номером не найден. Посмотреть список можно командой /facts."
    record_exchange(message, answer)
    await respond(message, answer)


@router.message(Command("forget_all"))
async def forget_all_command(message: Message) -> None:
    if not authorized(message) or message.from_user is None:
        return
    confirmation = (message.text or "").partition(" ")[2].strip().casefold()
    if confirmation not in {"да", "yes"}:
        await respond(message, "Чтобы удалить все ваши факты, подтвердите действие командой /forget_all да.")
        return
    deleted = store.delete_all_facts(message.from_user.id)
    answer = f"Удалено ваших фактов: {deleted}. История переписки осталась доступной."
    record_exchange(message, answer)
    await respond(message, answer)


@router.message(Command("clear_history"))
async def clear_history_command(message: Message) -> None:
    if not authorized(message) or message.from_user is None:
        return
    confirmation = (message.text or "").partition(" ")[2].strip().casefold()
    if confirmation not in {"да", "yes"}:
        await respond(message, "Чтобы удалить вашу историю диалога, подтвердите действие командой /clear_history да.")
        return
    deleted = store.clear_history(message.from_user.id)
    store.add_message(message.from_user.id, "user", "/clear_history да — подтверждено")
    answer = f"Удалено сообщений из вашей истории: {deleted}. Сохранённые факты остались доступны."
    store.add_message(message.from_user.id, "assistant", answer)
    await respond(message, answer)


@router.message(Command("edit"))
async def edit_command(message: Message) -> None:
    if not authorized(message) or message.from_user is None:
        return
    argument = (message.text or "").partition(" ")[2].strip()
    fact_id_text, separator, fact_text = argument.partition(" ")
    if not separator or not fact_id_text.isdecimal() or not fact_text.strip():
        await respond(message, "Укажите номер и новый текст: /edit 1 Теперь я работаю над проектом «Альфа».")
        return
    fact_id = int(fact_id_text)
    old_facts = store.list_facts(message.from_user.id)
    previous = next((fact for fact in old_facts if fact.id == fact_id), None)
    if previous is None:
        answer = "Факт с таким номером не найден. Посмотреть список можно командой /facts."
    else:
        embedding = None
        if settings.openrouter_api_key:
            try:
                embedding = await model.embed(fact_text.strip())
            except ProviderError as error:
                logging.warning("Обновление факта без векторного индекса: %s", error)
        updated = store.update_fact(
            message.from_user.id,
            fact_id,
            fact_text.strip(),
            detect_category(fact_text),
            embedding,
        )
        answer = f"Факт №{fact_id} обновлён." if updated else "Не получилось изменить факт. Попробуйте ещё раз."
    record_exchange(message, answer)
    await respond(message, answer)


async def process_text(user_id: int, user_text: str) -> str | None:
    lock = user_locks.setdefault(user_id, asyncio.Lock())
    async with lock:
        return await process_text_in_order(user_id, user_text)


async def process_text_in_order(user_id: int, user_text: str) -> str | None:
    user_text = user_text.strip()
    if not user_text:
        return None

    memory_request = MEMORY_REQUEST.fullmatch(user_text)
    if memory_request:
        fact_text = memory_request.group(1).strip()
        return await save_fact(user_id, user_text, fact_text)

    if MEMORY_EMPTY_REQUEST.fullmatch(user_text):
        return "Напишите, какой именно факт запомнить. Например: «Запомни, что я работаю над проектом „Витрина“»."

    store.add_message(user_id, "user", user_text)
    if not settings.openrouter_api_key:
        return (
            "Сейчас я работаю без подключённой языковой модели. Сообщение сохранено в истории. "
            "Добавьте OPENROUTER_API_KEY в файл .env, чтобы включить ответы, голосовой ввод и поиск по смыслу."
        )

    all_facts = store.list_facts(user_id)
    query_embedding = None
    if all_facts:
        pending_facts = store.facts_missing_embeddings(user_id, limit=32)
        for start in range(0, len(pending_facts), 32):
            batch = pending_facts[start : start + 32]
            try:
                embeddings = await model.embed_many([fact.text for fact in batch])
            except ProviderError as error:
                logging.warning("Обновление индекса памяти отложено до следующего запроса: %s", error)
                break
            for fact, embedding in zip(batch, embeddings):
                store.set_fact_embedding(user_id, fact.id, embedding)
        try:
            query_embedding = await model.embed(user_text)
        except ProviderError as error:
            logging.warning("Используется текстовый поиск по долговременной памяти: %s", error)
    relevant_facts = store.search_facts(
        user_id,
        user_text,
        settings.memory_search_limit,
        query_embedding=query_embedding,
    )
    recent_history = store.recent_messages(
        user_id,
        settings.history_messages,
        exclude_latest_user_message=True,
    )
    try:
        answer = await model.reply(user_text, relevant_facts, recent_history)
    except ProviderError as error:
        logging.warning("Ошибка языковой модели: %s", error)
        if "HTTP 402" in str(error):
            return "Баланс или лимит OpenRouter исчерпан. Проверьте баланс: https://openrouter.ai/credits"
        if "HTTP 401" in str(error) or "HTTP 403" in str(error):
            return "OpenRouter отклонил API-ключ. Проверьте его в .env и настройки доступа к выбранной модели."
        if "HTTP 429" in str(error):
            return "OpenRouter временно ограничил число запросов. Подождите немного и попробуйте снова."
        if "HTTP 404" in str(error):
            return "OpenRouter не нашёл выбранную модель. Проверьте OPENROUTER_MODEL в файле .env."
        return "Не удалось получить ответ языковой модели. Сообщение сохранено; попробуйте ещё раз позднее."

    store.add_message(user_id, "assistant", answer)
    return answer


@router.message(F.text)
async def handle_text(message: Message) -> None:
    if not authorized(message) or message.from_user is None or message.text is None:
        return
    answer = await process_text(message.from_user.id, message.text)
    if answer is not None:
        await respond(message, answer)


@router.message(F.voice | F.audio)
async def handle_audio(message: Message) -> None:
    if not authorized(message) or message.from_user is None:
        return

    audio = message.voice or message.audio or message.video_note
    if audio is None:
        return
    if audio.file_size and audio.file_size > settings.max_audio_bytes:
        await respond(message, f"Аудиозапись слишком большая. Ограничение — {settings.max_audio_bytes // (1024 * 1024)} МБ.")
        return
    if not settings.openrouter_api_key:
        await respond(message, "Для расшифровки голоса добавьте OPENROUTER_API_KEY в файл .env.")
        return

    async with user_locks.setdefault(message.from_user.id, asyncio.Lock()):
        try:
            telegram_file = await message.bot.get_file(audio.file_id)
            audio_buffer = io.BytesIO()
            await message.bot.download_file(telegram_file.file_path, destination=audio_buffer)
            filename = telegram_file.file_path.rsplit("/", maxsplit=1)[-1] or "voice.ogg"
            transcript = await model.transcribe(audio_buffer.getvalue(), filename)
        except (ProviderError, TelegramAPIError, OSError, RuntimeError, ValueError) as error:
            logging.warning("Не удалось получить расшифровку голоса: %s", error)
            await respond(message, "Не получилось расшифровать запись. Проверьте подключение к Telegram и OpenRouter и попробуйте ещё раз.")
            return

        answer = await process_text_in_order(message.from_user.id, transcript)
        await respond(message, f"Распознано: «{transcript}»")
    if answer is not None:
        await respond(message, answer)


@router.message(F.video_note)
async def handle_video_note(message: Message) -> None:
    if not authorized(message) or message.from_user is None or message.video_note is None:
        return

    if message.video_note.file_size > settings.max_audio_bytes:
        await respond(message, f"Кружок слишком большой. Ограничение — {settings.max_audio_bytes // (1024 * 1024)} МБ.")
        return
    if not settings.openrouter_api_key:
        await respond(message, "Для распознавания речи в кружках добавьте OPENROUTER_API_KEY в файл .env.")
        return

    async with user_locks.setdefault(message.from_user.id, asyncio.Lock()):
        try:
            telegram_file = await message.bot.get_file(message.video_note.file_id)
            video_buffer = io.BytesIO()
            await message.bot.download_file(telegram_file.file_path, destination=video_buffer)
            filename = telegram_file.file_path.rsplit("/", maxsplit=1)[-1] or "video.mp4"
            transcript = await model.transcribe(video_buffer.getvalue(), filename)
        except (ProviderError, TelegramAPIError, OSError, RuntimeError, ValueError) as error:
            logging.warning("Не удалось расшифровать речь в кружке: %s", error)
            await respond(message, "Не получилось распознать речь. Попробуйте отправить кружок как голосовое сообщение.")
            return

        answer = await process_text_in_order(message.from_user.id, transcript)
        await respond(message, f"Распознано: «{transcript}»")
    if answer is not None:
        await respond(message, answer)


@router.message()
async def unsupported_message(message: Message) -> None:
    if authorized(message):
        await respond(
            message,
            "Поддерживаются текст, голосовые сообщения, аудио и видео-кружки. "
            "Я пока не обрабатываю изображения и документы. Воспользуйтесь командой /help.",
        )


async def main() -> None:
    settings.validate_for_startup()

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    store.initialize()
    bot = Bot(token=settings.telegram_bot_token)
    dispatcher = Dispatcher()
    dispatcher.include_router(router)
    try:
        await bot.set_my_commands(
            [
                BotCommand(command="start", description="Начать работу"),
                BotCommand(command="help", description="Справка"),
                BotCommand(command="remember", description="Сохранить факт"),
                BotCommand(command="facts", description="Мои факты"),
                BotCommand(command="edit", description="Изменить факт"),
                BotCommand(command="forget", description="Удалить факт"),
                BotCommand(command="forget_all", description="Удалить все факты"),
                BotCommand(command="clear_history", description="Очистить историю"),
            ]
        )
        await bot.set_chat_menu_button()
        await dispatcher.start_polling(bot, allowed_updates=dispatcher.resolve_used_update_types())
    finally:
        await bot.session.close()
        await model.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logging.info("Ассистент остановлен.")
