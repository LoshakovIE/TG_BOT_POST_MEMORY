"""загрузка настроек из окружения и расположенного рядом файла .env."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")


def positive_integer(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError as error:
        raise SystemExit(f"Переменная {name} должна содержать целое число.") from error
    if value <= 0:
        raise SystemExit(f"Переменная {name} должна быть больше нуля.")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    telegram_bot_token: str
    openrouter_api_key: str
    openrouter_model: str
    openrouter_embedding_model: str
    openrouter_transcription_model: str
    openrouter_base_url: str
    database_path: Path
    allowed_user_ids: frozenset[int]
    memory_search_limit: int
    history_messages: int
    max_audio_bytes: int
    log_level: str

    @classmethod
    def from_environment(cls) -> "Settings":
        raw_ids = os.getenv("ALLOWED_USER_IDS", "").strip()
        try:
            allowed_ids = frozenset(
                int(value.strip()) for value in raw_ids.split(",") if value.strip()
            )
        except ValueError as error:
            raise SystemExit(
                "ALLOWED_USER_IDS должен содержать числовые Telegram ID через запятую."
            ) from error
        database_path = Path(os.getenv("DATABASE_PATH", "data/assistant.sqlite3")).expanduser()
        if not database_path.is_absolute():
            database_path = PROJECT_DIR / database_path
        return cls(
            telegram_bot_token=os.getenv("BOT_TOKEN", "").strip(),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
            openrouter_model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini").strip(),
            openrouter_embedding_model=os.getenv(
                "OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small"
            ).strip(),
            openrouter_transcription_model=os.getenv(
                "OPENROUTER_TRANSCRIPTION_MODEL", "openai/whisper-large-v3"
            ).strip(),
            openrouter_base_url=os.getenv(
                "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
            ).rstrip("/"),
            database_path=database_path,
            allowed_user_ids=allowed_ids,
            memory_search_limit=positive_integer("MEMORY_SEARCH_LIMIT", 5),
            history_messages=positive_integer("HISTORY_MESSAGES", 12),
            max_audio_bytes=positive_integer("MAX_AUDIO_MB", 20) * 1024 * 1024,
            log_level=os.getenv("LOG_LEVEL", "INFO").strip() or "INFO",
        )

    def validate_for_startup(self) -> None:
        if not self.allowed_user_ids:
            raise SystemExit(
                "Не задан ALLOWED_USER_IDS. Узнайте свой цифровой Telegram ID, например у @userinfobot, "
                "и добавьте его в .env. Без персонального ID бот не запускается."
            )
        if not self.telegram_bot_token:
            raise SystemExit("Не задан BOT_TOKEN. Укажите токен бота от @BotFather в .env.")
        if not self.openrouter_api_key:
            raise SystemExit(
                "Не задан OPENROUTER_API_KEY. Он нужен для ответов, поиска по памяти и распознавания голоса."
            )
        if self.openrouter_api_key.casefold() in {
            "test", "test-key", "example-key", "demo", "none", "null"
        }:
            raise SystemExit(
                "OPENROUTER_API_KEY содержит тестовое значение. Укажите настоящий ключ OpenRouter из личного кабинета."
            )
