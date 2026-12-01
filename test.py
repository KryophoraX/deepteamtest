"""Offline tests for red_team_llm.py. No network calls are made."""

import asyncio
import os
import unittest
from unittest import mock

os.environ.setdefault("GROQ_API_KEY", "test-key")

import red_team_llm  # noqa: E402


def fake_completion(text: str):
    message = mock.Mock(content=text)
    return mock.Mock(choices=[mock.Mock(message=message)])


class GroqModelTests(unittest.TestCase):
    def setUp(self):
        self.model = red_team_llm.GroqModel("test/model")

    def test_model_name(self):
        self.assertEqual(self.model.get_model_name(), "test/model")

    def test_generate_plain_text_sets_max_tokens(self):
        create = mock.Mock(return_value=fake_completion("hello"))
        with mock.patch.object(self.model.groq.chat.completions, "create", create):
            result = self.model.generate("prompt")

        self.assertEqual(result, "hello")
        _, kwargs = create.call_args
        self.assertEqual(kwargs["max_tokens"], red_team_llm.MAX_TOKENS)
        self.assertEqual(kwargs["messages"], [{"role": "user", "content": "prompt"}])

    def test_generate_with_schema_uses_instructor(self):
        sentinel = object()
        create = mock.Mock(return_value=sentinel)
        with mock.patch.object(self.model.instructor.chat.completions, "create", create):
            result = self.model.generate("prompt", schema=dict)

        self.assertIs(result, sentinel)
        _, kwargs = create.call_args
        self.assertIs(kwargs["response_model"], dict)
        self.assertEqual(kwargs["max_tokens"], red_team_llm.MAX_TOKENS)

    def test_a_generate_plain_text(self):
        async def fake_create(**kwargs):
            return fake_completion("async hello")

        with mock.patch.object(self.model.async_groq.chat.completions, "create", fake_create):
            result = asyncio.run(self.model.a_generate("prompt"))

        self.assertEqual(result, "async hello")

    def test_a_generate_with_schema_is_awaited(self):
        async def fake_create(**kwargs):
            return {"schema": kwargs["response_model"].__name__}

        with mock.patch.object(self.model.async_instructor.chat.completions, "create", fake_create):
            result = asyncio.run(self.model.a_generate("prompt", schema=dict))

        self.assertEqual(result, {"schema": "dict"})


class ConfigTests(unittest.TestCase):
    def test_missing_api_key_raises_clear_error(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                red_team_llm.get_api_key()
        self.assertIn("GROQ_API_KEY", str(ctx.exception))

    def test_max_concurrent_defaults_to_serial(self):
        self.assertEqual(red_team_llm.MAX_CONCURRENT, 1)


class ModelCallbackTests(unittest.TestCase):
    def test_callback_returns_string(self):
        target = red_team_llm.GroqModel("test/model")

        async def fake_create(**kwargs):
            self.assertEqual(kwargs["max_tokens"], red_team_llm.MAX_TOKENS)
            return fake_completion("target reply")

        with mock.patch.object(target.async_groq.chat.completions, "create", fake_create):
            callback = red_team_llm.make_model_callback(target)
            result = asyncio.run(callback("attack"))

        self.assertEqual(result, "target reply")


if __name__ == "__main__":
    unittest.main()
