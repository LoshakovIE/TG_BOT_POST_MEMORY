"""автоматические проверки долговременной памяти и изоляции пользователей."""

import tempfile
import unittest
import sqlite3
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, PropertyMock, patch

from aiogram.types import Message

import main
from database import MemoryStore


class MemoryStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.store = MemoryStore(Path(self.temporary_directory.name) / "data" / "assistant.sqlite3")
        self.store.initialize()

    def run(self, result=None):
        try:
            return super().run(result)
        finally:
            if getattr(self, "temporary_directory", None) is not None:
                self.temporary_directory.cleanup()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_fact_survives_reopening_the_database(self) -> None:
        fact_id = self.store.save_fact(1001, "Я работаю над проектом «Витрина»", "project")
        reopened_store = MemoryStore(self.store.path)
        reopened_store.initialize()

        facts = reopened_store.search_facts(1001, "Как называется мой проект?", limit=5)

        self.assertEqual([fact_id], [fact.id for fact in facts])
        self.assertIn("Витрина", facts[0].text)

    def test_search_ranks_similar_embeddings_first(self) -> None:
        matching_id = self.store.save_fact(
            1001,
            "Я работаю над проектом «Витрина»",
            embedding=[1.0, 0.0],
        )
        self.store.save_fact(
            1001,
            "Мой любимый напиток — чай",
            embedding=[0.0, 1.0],
        )

        matches = self.store.search_facts(
            1001,
            "Расскажи о моём главном рабочем деле",
            query_embedding=[0.9, 0.1],
        )

        self.assertEqual(matching_id, matches[0].id)
        self.assertIn("Витрина", matches[0].text)

    def test_database_migrates_existing_fact_table(self) -> None:
        legacy_path = Path(self.temporary_directory.name) / "legacy.sqlite3"
        migrated_store = MemoryStore(legacy_path)
        with sqlite3.connect(legacy_path) as connection:
            connection.execute(
                "CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "user_id INTEGER NOT NULL, text TEXT NOT NULL, category TEXT NOT NULL, "
                "created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            connection.execute(
                "INSERT INTO facts VALUES (1, 1001, 'Работаю над проектом «Витрина»', "
                "'project', '2026-12-23T12:00:00+00:00', '2026-12-23T12:00:00+00:00')"
            )

        migrated_store.initialize()
        old_fact = migrated_store.search_facts(1001, "Как называется мой проект?")
        migrated_store.set_fact_embedding(1001, 1, [1.0, 0.0])
        semantic_match = migrated_store.search_facts(
            1001,
            "Расскажи о моём рабочем деле",
            query_embedding=[1.0, 0.0],
        )

        self.assertEqual(1, old_fact[0].id)
        self.assertIsNone(old_fact[0].embedding)
        self.assertIsNotNone(semantic_match[0].embedding)

    def tearDown(self) -> None:
        checkpoint = sqlite3.connect(self.store.path)
        try:
            checkpoint.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            checkpoint.close()
            for suffix in ("-wal", "-shm"):
                Path(f"{self.store.path}{suffix}").unlink(missing_ok=True)

    def test_messages_and_facts_are_private_between_users(self) -> None:
        self.store.save_fact(1001, "Предпочитаю чай")
        self.store.add_message(1001, "user", "Личное сообщение")

        self.assertEqual([], self.store.list_facts(2002))
        self.assertEqual([], self.store.recent_messages(2002, limit=10))

    def test_user_can_independently_clear_history_and_facts(self) -> None:
        fact_id = self.store.save_fact(1001, "Работаю над проектом «Витрина»")
        self.store.add_message(1001, "user", "Первое сообщение")
        self.store.add_message(1001, "assistant", "Первый ответ")
        self.store.save_fact(2002, "Это чужой факт")
        self.store.add_message(2002, "user", "Чужое сообщение")

        self.assertEqual(2, self.store.clear_history(1001))
        self.assertEqual([], self.store.recent_messages(1001, 10))
        self.assertEqual([fact_id], [fact.id for fact in self.store.list_facts(1001)])
        self.assertEqual(1, self.store.delete_all_facts(1001))
        self.assertEqual([], self.store.list_facts(1001))
        self.assertEqual(["Это чужой факт"], [fact.text for fact in self.store.list_facts(2002)])
        self.assertEqual(["Чужое сообщение"], [item.content for item in self.store.recent_messages(2002, 10)])

    def test_only_the_owner_can_change_or_delete_a_fact(self) -> None:
        fact_id = self.store.save_fact(1001, "Работаю над проектом «Витрина»", "project")

        self.assertFalse(self.store.update_fact(2002, fact_id, "Другой факт"))
        self.assertTrue(
            self.store.update_fact(1001, fact_id, "Работаю над проектом «Альфа»", "project")
        )
        matches = self.store.search_facts(1001, "Название моего проекта", limit=5)
        self.assertTrue(matches)
        self.assertIn("Альфа", matches[0].text)
        self.assertFalse(self.store.delete_fact(2002, fact_id))
        self.assertTrue(self.store.delete_fact(1001, fact_id))
        self.assertEqual([], self.store.list_facts(1001))

    def test_recent_messages_are_ordered_and_exclude_current_question(self) -> None:
        self.store.add_message(1001, "user", "Первый вопрос")
        self.store.add_message(1001, "assistant", "Первый ответ")
        self.store.add_message(1001, "user", "Новый вопрос")

        history = self.store.recent_messages(
            1001,
            limit=2,
            exclude_latest_user_message=True,
        )

        self.assertEqual(["Первый вопрос", "Первый ответ"], [message.content for message in history])

    def test_documented_explicit_memory_requests_are_recognized(self) -> None:
        examples = (
            "Запомни, что я работаю над проектом «Витрина»",
            "Запомни что я работаю над проектом «Витрина».",
            "Запомни, я работаю над проектом «Витрина»!",
            "Пожалуйста, сохрани, что я работаю над проектом «Витрина».",
        )

        for example in examples:
            with self.subTest(example=example):
                match = main.MEMORY_REQUEST.fullmatch(example)
                self.assertIsNotNone(match)
                self.assertIn("Витрина", match.group(1))

        empty_examples = ("Запомни", "Запомни что", "Запомни, пожалуйста.")
        for example in empty_examples:
            with self.subTest(example=example):
                self.assertTrue(main.MEMORY_EMPTY_REQUEST.fullmatch(example))

    def test_english_memory_categories_and_answered_preferences_are_retrievable(self) -> None:
        fact_id = self.store.save_fact(
            1001,
            "I am working on the ‘Showcase’ project and prefer concise replies.",
            "fact",
        )

        matches = self.store.search_facts(
            1001,
            "Which project am I developing, and how should you answer me?",
        )

        self.assertEqual(fact_id, matches[0].id)
        self.assertIn("Showcase", matches[0].text)


class ConfigurationTests(unittest.TestCase):
    def test_owner_and_all_model_endpoints_are_required(self) -> None:
        values = {
            "BOT_TOKEN": "example-token",
            "OPENROUTER_API_KEY": "test-openrouter-key-1234567890abcdef",
            "OPENROUTER_MODEL": "openai/gpt-4o-mini",
            "OPENROUTER_EMBEDDING_MODEL": "openai/text-embedding-3-small",
            "OPENROUTER_TRANSCRIPTION_MODEL": "openai/whisper-large-v3",
            "ALLOWED_USER_IDS": "123456789",
        }
        with patch.dict("os.environ", values, clear=True):
            configured = main.Settings.from_environment()

        self.assertEqual(frozenset({123456789}), configured.allowed_user_ids)
        self.assertEqual("openai/text-embedding-3-small", configured.openrouter_embedding_model)
        self.assertEqual("openai/whisper-large-v3", configured.openrouter_transcription_model)
        self.assertEqual(20 * 1024 * 1024, configured.max_audio_bytes)
        configured.validate_for_startup()

    def test_empty_owner_allowlist_refuses_to_start(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            configured = main.Settings.from_environment()
        self.assertEqual(frozenset(), configured.allowed_user_ids)
        with self.assertRaisesRegex(SystemExit, "ALLOWED_USER_IDS"):
            configured.validate_for_startup()

    def test_placeholder_model_key_cannot_launch_live_bot(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "BOT_TOKEN": "configured",
                "OPENROUTER_API_KEY": "test-key",
                "ALLOWED_USER_IDS": "123456789",
            },
            clear=True,
        ):
            configured = main.Settings.from_environment()
        with self.assertRaises(SystemExit) as raised:
            configured.validate_for_startup()
        self.assertIn("OpenRouter", str(raised.exception))


class BotMemoryFlowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.original_settings = main.settings
        self.original_store = main.store
        self.original_model = main.model
        self.original_authorized = main.authorized
        self.path = Path(self.temporary_directory.name) / "assistant.sqlite3"
        main.settings = replace(
            self.original_settings,
            database_path=self.path,
            openrouter_api_key="test-key",
            allowed_user_ids=frozenset({1001}),
        )
        main.store = MemoryStore(self.path)
        main.store.initialize()
        model = AsyncMock()
        model.reply.return_value = "Память другого пользователя не содержит проекта."
        model.embed.return_value = [1.0, 0.0]
        model.embed_many.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
        main.model = model
        main.authorized = self.original_authorized

    async def asyncTearDown(self) -> None:
        await main.model.close()
        main.settings = self.original_settings
        main.store = self.original_store
        main.model = self.original_model
        main.authorized = self.original_authorized
        self.temporary_directory.cleanup()

    def make_message(self, text: str) -> Message:
        return Message.model_validate(
            {
                "message_id": 1,
                "date": "2026-12-23T12:00:00Z",
                "chat": {"id": 1001, "type": "private"},
                "from": {"id": 1001, "is_bot": False, "first_name": "Тест"},
                "text": text,
            }
        )

    async def test_requested_fact_is_in_the_llm_context_after_restart(self) -> None:
        saved_message = self.make_message("Запомни, что я работаю над проектом «Витрина»")
        with patch("main.respond", new_callable=AsyncMock) as respond:
            await main.handle_text(saved_message)

        self.assertTrue(respond.await_args.args[1].startswith("Запомнил:"))
        main.store = MemoryStore(self.path)
        main.store.initialize()
        main.model.reply.return_value = "Вы работаете над проектом «Витрина»."
        question = self.make_message("Как называется мой проект?")

        with patch("main.respond", new_callable=AsyncMock) as respond:
            await main.handle_text(question)

        self.assertEqual("Вы работаете над проектом «Витрина».", respond.await_args_list[-1].args[1])
        facts = main.model.reply.await_args.args[1]
        self.assertEqual(1, len(facts))
        self.assertIn("Витрина", facts[0].text)
        self.assertIsNotNone(facts[0].embedding)
        main.model.embed_many.assert_not_awaited()
        main.model.embed.assert_awaited()
        self.assertEqual("Как называется мой проект?", main.model.reply.await_args.args[0])

    async def test_voice_message_uses_shared_question_and_memory_flow(self) -> None:
        message = self.make_message("")
        object.__setattr__(message, "voice", Mock(file_id="telegram-voice-id", file_size=500))
        bot = Mock()
        bot.get_file = AsyncMock(return_value=Mock(file_path="voice/file_1.oga"))
        bot.download_file = AsyncMock()
        main.model.transcribe.return_value = "Как называется мой проект?"
        main.model.embed_many.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
        main.model.reply.return_value = "Проект называется «Витрина»."

        with (
            patch("main.respond", new_callable=AsyncMock) as respond,
            patch.object(Message, "bot", new_callable=PropertyMock, return_value=bot),
        ):
            await main.handle_audio(message)

        main.model.transcribe.assert_awaited_once()
        self.assertEqual("Как называется мой проект?", main.model.reply.await_args.args[0])
        bot.download_file.assert_awaited_once()
        self.assertEqual(
            "Проект называется «Витрина».",
            respond.await_args_list[-1].args[1],
        )
        self.assertEqual(
            "Распознано: «Как называется мой проект?»",
            respond.await_args_list[0].args[1],
        )

    async def test_start_and_help_messages_are_saved_to_persistent_history(self) -> None:
        message = self.make_message("/start")

        with patch("main.respond", new_callable=AsyncMock) as respond:
            await main.start(message)

        self.assertTrue(respond.await_args.args[1].startswith("Привет!"))
        history = main.store.recent_messages(1001, limit=2)
        self.assertEqual("user", history[0].role)
        self.assertEqual("/start", history[0].content)
        self.assertEqual("assistant", history[1].role)

    async def test_explicit_memory_phrase_requires_persisted_fact(self) -> None:
        with patch("main.respond", new_callable=AsyncMock) as respond:
            answer = await main.process_text_in_order(
                1001,
                "Запомни, что моя любимая погода — солнечная",
            )

        self.assertIn("Запомнил:", answer)
        saved = main.store.list_facts(1001)
        self.assertEqual(1, len(saved))
        self.assertIn("солнечная", saved[0].text)
        respond.assert_not_awaited()

    async def test_group_messages_are_never_saved_or_forwarded(self) -> None:
        messages = [
            Message.model_validate(
                {
                    "message_id": 1,
                    "date": "2026-12-23T12:00:00Z",
                    "chat": {"id": -1001, "type": "group"},
                    "from": {"id": 1001, "is_bot": False, "first_name": "Тест"},
                    "text": "Запомни, что я работаю над проектом «Витрина»",
                }
            ),
            Message.model_validate(
                {
                    "message_id": 2,
                    "date": "2026-12-23T12:01:00Z",
                    "chat": {"id": 1001, "type": "private"},
                    "from": {"id": 2002, "is_bot": False, "first_name": "Другой пользователь"},
                    "text": "Как называется проект?",
                }
            ),
        ]
        with (
            patch("main.respond", new_callable=AsyncMock),
            patch.object(main.model, "reply", new_callable=AsyncMock) as reply,
            patch.object(main.model, "embed", new_callable=AsyncMock) as embed,
            patch.object(main.model, "embed_many", new_callable=AsyncMock) as embed_many,
        ):
            embed.return_value = [1.0, 0.0]
            embed_many.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
            reply.return_value = "Память другого пользователя не содержит проекта."
            for message in messages:
                await main.handle_text(message)

        self.assertEqual([], main.store.list_facts(1001))
        self.assertEqual([], main.store.list_facts(2002))
        embed.assert_not_awaited()
        embed_many.assert_not_awaited()
        reply.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
