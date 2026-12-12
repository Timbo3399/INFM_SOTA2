"""Tests der Chat-API mit der offiziellen OpenAI-Bibliothek.

Die App läuft in-process über ``httpx2.ASGITransport``; der OpenAI-Client
schickt also echte HTTP-Anfragen durch seinen eigenen Serialisierer, ohne dass
ein uvicorn-Server auf einem Port lauschen muss.
"""

import asyncio
from typing import Any, cast
from unittest import IsolatedAsyncioTestCase, TestCase

import httpx2
import tiktoken
import torch
from openai import AsyncOpenAI, BadRequestError
from torch import Tensor, nn

from infm_sota2.api import (
    ChatMessage,
    Delta,
    Finished,
    ModelEngine,
    SamplingDefaults,
    SamplingSettings,
    create_app,
    format_chat_prompt,
)
from tests.helpers import tiny_model

MODEL_NAME = "test-model"
CONTEXT_LENGTH = 16
VOCAB_SIZE = 50257


class ScriptedModel(nn.Module):
    """Gibt der Reihe nach feste Token-IDs aus, für deterministische Tests."""

    def __init__(self, token_ids: list[int], vocab_size: int) -> None:
        super().__init__()
        self.token_ids = token_ids
        self.vocab_size = vocab_size
        self.calls = 0
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, idx: Tensor) -> Tensor:
        batch, tokens = idx.shape
        logits = torch.full(
            (batch, tokens, self.vocab_size), -1000.0, device=idx.device
        )
        token_id = self.token_ids[min(self.calls, len(self.token_ids) - 1)]
        self.calls += 1
        logits[:, -1, token_id] = 1000.0
        return logits


class FormatChatPromptTest(TestCase):
    def test_user_prompt_uses_instruction_template(self):
        prompt = format_chat_prompt([ChatMessage(role="user", content="Hi")])

        self.assertEqual(prompt, "### User:\nHi\n\n### Assistant:\n")


class EngineTest(TestCase):
    """EOT und Stop-Text lassen sich mit einem echten Modell nicht erzwingen."""

    def setUp(self):
        self.tokenizer = tiktoken.get_encoding("gpt2")
        self.prompt_ids = self.tokenizer.encode("prompt")

    def engine(self, token_ids: list[int]) -> ModelEngine:
        return ModelEngine(
            ScriptedModel(token_ids, self.tokenizer.n_vocab),
            self.tokenizer,
            MODEL_NAME,
            CONTEXT_LENGTH,
        )

    def settings(self, **overrides: object) -> SamplingSettings:
        values: dict[str, object] = {
            "max_new_tokens": 8,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": None,
            "stop": (),
            "seed": None,
        }
        values.update(overrides)
        return SamplingSettings(**values)  # type: ignore[arg-type]

    def test_eot_stops_without_emitting_the_special_token(self):
        ids = self.tokenizer.encode(" hello")
        engine = self.engine([*ids, self.tokenizer.eot_token])

        parts: list[str] = []
        finished = None
        for event in engine.complete(self.prompt_ids, self.settings()):
            if isinstance(event, Delta):
                parts.append(event.text)
            else:
                finished = event

        self.assertEqual("".join(parts), " hello")
        assert finished is not None
        self.assertEqual(finished.finish_reason, "stop")
        self.assertEqual(finished.completion_tokens, len(ids))

    def test_stop_sequence_is_not_streamed(self):
        engine = self.engine(self.tokenizer.encode("abcSTOPdef"))

        seen = ""
        finished: Finished | None = None
        for event in engine.complete(self.prompt_ids, self.settings(stop=("STOP",))):
            if isinstance(event, Delta):
                seen += event.text
                self.assertNotIn("STOP", seen)
            else:
                finished = event

        self.assertEqual(seen, "abc")
        assert finished is not None
        self.assertEqual(finished.finish_reason, "stop")


class ApiTest(IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        engine = ModelEngine(
            tiny_model(seed=1, vocab_size=VOCAB_SIZE, context_length=CONTEXT_LENGTH),
            tiktoken.get_encoding("gpt2"),
            MODEL_NAME,
            CONTEXT_LENGTH,
            defaults=SamplingDefaults(temperature=0.0, top_k=None, max_new_tokens=6),
        )
        cls.app = create_app(engine)

    async def asyncSetUp(self):
        # Ohne Debug-Modus, sonst meldet asyncio jeden Task länger als 100 ms.
        asyncio.get_running_loop().set_debug(False)
        self.http = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=self.app), base_url="http://test"
        )
        self.client = AsyncOpenAI(
            api_key="not-needed",
            base_url="http://test/v1",
            http_client=self.http,
            max_retries=0,
        )

    async def asyncTearDown(self):
        await self.client.close()
        await self.http.aclose()

    async def test_models_list(self):
        listing = await self.client.models.list()

        self.assertEqual([model.id for model in listing.data], [MODEL_NAME])

    async def test_chat_completion_has_openai_shape(self):
        result = await self.client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=4,
        )

        self.assertTrue(result.id.startswith("chatcmpl-"))
        self.assertEqual(result.object, "chat.completion")
        self.assertEqual(result.model, MODEL_NAME)
        self.assertEqual(result.choices[0].message.role, "assistant")
        self.assertIsInstance(result.choices[0].message.content, str)
        self.assertIn(result.choices[0].finish_reason, ("stop", "length"))
        usage = result.usage
        assert usage is not None
        self.assertGreater(usage.prompt_tokens, 0)
        self.assertEqual(
            usage.total_tokens, usage.prompt_tokens + usage.completion_tokens
        )

    async def test_streaming_matches_non_streaming(self):
        messages: Any = [{"role": "user", "content": "Hello"}]
        completion = await self.client.chat.completions.create(
            model=MODEL_NAME, messages=messages, max_tokens=5, temperature=0.0
        )

        stream = await self.client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            max_tokens=5,
            temperature=0.0,
            stream=True,
        )
        chunks = [chunk async for chunk in stream]

        text = "".join(
            chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices
        )
        reasons = [
            chunk.choices[0].finish_reason
            for chunk in chunks
            if chunk.choices and chunk.choices[0].finish_reason is not None
        ]
        self.assertEqual(text, completion.choices[0].message.content)
        self.assertEqual(reasons, [completion.choices[0].finish_reason])
        self.assertEqual(chunks[0].choices[0].delta.role, "assistant")
        self.assertTrue(all(chunk.id == chunks[0].id for chunk in chunks))

    async def test_no_authorization_is_required(self):
        response = await self.http.post(
            "/v1/chat/completions",
            json={
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 1,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["object"], "chat.completion")

    async def test_rejects_unsupported_requests(self):
        cases: list[tuple[str, Any, str | None]] = [
            ("empty messages", {"messages": []}, None),
            (
                "bad role",
                {"messages": [{"role": "tool", "content": "Hi"}]},
                None,
            ),
            (
                "multiple choices",
                {"messages": [{"role": "user", "content": "Hi"}], "n": 2},
                None,
            ),
            (
                "tools",
                {
                    "messages": [{"role": "user", "content": "Hi"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {"name": "test", "parameters": {}},
                        }
                    ],
                },
                None,
            ),
            (
                "both token limits",
                {
                    "messages": [{"role": "user", "content": "Hi"}],
                    "max_tokens": 3,
                    "max_completion_tokens": 3,
                },
                None,
            ),
            (
                "image content",
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": "Hi"}],
                        }
                    ]
                },
                "messages.0.content",
            ),
        ]
        create = cast(Any, self.client.chat.completions.create)

        for label, payload, expected in cases:
            with self.subTest(label=label):
                with self.assertRaises(BadRequestError) as caught:
                    await create(model=MODEL_NAME, **payload)
                if expected is not None:
                    self.assertIn(expected, str(caught.exception))
