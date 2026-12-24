"""Проверка настроек запуска без вывода секретов на экран."""

import sys

from dotenv import dotenv_values

from config import PROJECT_DIR


def main() -> int:
    values = dotenv_values(PROJECT_DIR / ".env")
    missing = [
        name
        for name in (
            "BOT_TOKEN",
            "OPENROUTER_API_KEY",
            "OPENROUTER_MODEL",
            "OPENROUTER_EMBEDDING_MODEL",
            "OPENROUTER_TRANSCRIPTION_MODEL",
            "OPENROUTER_BASE_URL",
            "ALLOWED_USER_IDS",
        )
        if not values.get(name, "").strip()
    ]
    if missing:
        print(f"Заполните в .env переменные: {', '.join(missing)}")
        print("Для личного доступа добавьте собственный цифровой Telegram ID в ALLOWED_USER_IDS.")
        return 1

    try:
        user_ids = [
            int(value.strip())
            for value in values["ALLOWED_USER_IDS"].split(",")
            if value.strip()
        ]
    except ValueError:
        print("Проверьте ALLOWED_USER_IDS: нужны только числовые Telegram ID, перечисленные через запятую.")
        return 1

    if not user_ids or any(user_id <= 0 for user_id in user_ids):
        print("Укажите свой положительный числовой Telegram ID в ALLOWED_USER_IDS.")
        return 1

    print("Обязательные настройки заполнены; значения секретов не выводятся.")
    print("Векторы памяти: " + str(bool(values.get("OPENROUTER_EMBEDDING_MODEL", "").strip())))
    print("Распознавание речи: " + str(bool(values.get("OPENROUTER_TRANSCRIPTION_MODEL", "").strip())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
