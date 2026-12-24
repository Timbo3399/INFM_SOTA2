"""OpenAI-kompatible Chat-API für ein trainiertes Modell.

Die API bildet den Standard von ``POST /v1/chat/completions`` nach, damit die
offizielle OpenAI-Bibliothek und Chat-Oberflächen nur die ``base_url`` ändern
müssen. Unterstützt werden reine Textanfragen, ohne Bilder, Werkzeuge oder
Anmeldung. ``stream: true`` liefert Server-Sent Events.

``ModelEngine`` hält Modell, Tokenizer und die Sperre, die immer nur eine
Generierung gleichzeitig laufen lässt. ``create_app`` baut daraus die FastAPI-App;
``serve.py`` lädt die Gewichte und startet uvicorn.
"""

import json
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import tiktoken
import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from torch import nn

from infm_sota2.instruct import Message, format_conversation
from infm_sota2.report import iter_generate

FinishReason = Literal["stop", "length"]
Role = Literal["system", "user", "assistant", "developer"]


@dataclass(frozen=True)
class SamplingDefaults:
    """Werte für Anfragen ohne eigene Temperatur, Top-k oder Tokenzahl.

    ``max_new_tokens=None`` heißt wie bei OpenAI: bis zum EOT-Token oder bis der
    Kontext voll ist.
    """

    temperature: float = 0.8
    top_p: float = 1.0
    top_k: int | None = 40
    max_new_tokens: int | None = None


@dataclass(frozen=True)
class SamplingSettings:
    max_new_tokens: int | None
    temperature: float
    top_p: float
    top_k: int | None
    stop: tuple[str, ...]
    seed: int | None


@dataclass(frozen=True)
class Delta:
    """Ein Stück fertig decodierten Text."""

    text: str


@dataclass(frozen=True)
class Finished:
    """Ende der Generierung mit Grund und verbrauchten Tokens."""

    finish_reason: FinishReason
    completion_tokens: int


class ApiError(Exception):
    """Fehler, den die API im Format von OpenAI zurückgibt."""

    def __init__(
        self,
        message: str,
        *,
        param: str | None = None,
        code: str | None = None,
        status_code: int = 400,
        error_type: str = "invalid_request_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.param = param
        self.code = code
        self.status_code = status_code
        self.error_type = error_type


class ChatMessage(BaseModel):
    role: Role
    content: str


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    n: int = Field(default=1, ge=1)
    # Nicht unterstützt, aber als Feld deklariert, damit die Antwort ein
    # verständlicher 400er ist statt eines still ignorierten Parameters.
    tools: list[dict[str, Any]] | None = None
    logprobs: bool | None = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatCompletionMessage
    finish_reason: FinishReason
    logprobs: None = None


class ChatCompletion(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: Usage


class ChoiceDelta(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None


class ChunkChoice(BaseModel):
    index: int = 0
    delta: ChoiceDelta
    finish_reason: FinishReason | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChunkChoice]
    usage: Usage | None = None


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "infm-sota2"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class ModelEngine:
    """Modell, Tokenizer und Generierung hinter einer gemeinsamen Sperre."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: tiktoken.Encoding,
        model_name: str,
        context_length: int,
        defaults: SamplingDefaults | None = None,
    ) -> None:
        if context_length < 2:
            raise ValueError(f"context_length must be >= 2, got {context_length}")
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.context_length = context_length
        self.defaults = defaults or SamplingDefaults()
        self._lock = threading.Lock()

    def encode_messages(self, messages: list[ChatMessage]) -> list[int]:
        """Token wie im Training, links gekürzt, ein Platz bleibt für die Antwort."""
        ids = encode_chat_prompt(messages, self.tokenizer)
        return ids[-(self.context_length - 1) :]

    def complete(
        self, prompt_ids: list[int], settings: SamplingSettings
    ) -> Iterator[Delta | Finished]:
        """Generiert Text als Folge von ``Delta`` und einem ``Finished``.

        Die Sperre gilt ab dem ersten Token bis zum Ende der Iteration. Bricht
        der Aufrufer ab, gibt der ``finally``-Block sie wieder frei.
        """
        if not prompt_ids:
            raise ApiError("prompt is empty", param="messages")
        room = self.context_length - len(prompt_ids)
        max_new_tokens = (
            room
            if settings.max_new_tokens is None
            else min(settings.max_new_tokens, room)
        )
        if max_new_tokens < 1:
            raise ApiError("prompt leaves no room for a response", param="messages")

        device = next(self.model.parameters()).device
        generator = (
            None
            if settings.seed is None
            else torch.Generator(device=device).manual_seed(settings.seed)
        )
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        stops = settings.stop
        max_stop = max((len(stop) for stop in stops), default=0)
        generated: list[int] = []
        emitted = ""
        finish_reason: FinishReason = "length"
        cut: int | None = None

        with self._lock:
            for next_id in iter_generate(
                self.model,
                idx,
                max_new_tokens=max_new_tokens,
                context_size=self.context_length,
                temperature=settings.temperature,
                top_k=settings.top_k,
                generator=generator,
                top_p=settings.top_p,
                use_cache=True,
            ):
                token_id = int(next_id[0, 0])
                if token_id == self.tokenizer.eot_token:
                    finish_reason = "stop"
                    break
                generated.append(token_id)
                text = self.tokenizer.decode(generated)
                cut = _first_stop(text, stops)
                if cut is not None:
                    visible = text[:cut]
                    if len(visible) > len(emitted):
                        yield Delta(visible[len(emitted) :])
                        emitted = visible
                    finish_reason = "stop"
                    break
                visible = text
                if max_stop > 1:
                    # Ein Stop-Wort könnte über die nächste Tokengrenze reichen.
                    visible = visible[: max(len(visible) - (max_stop - 1), 0)]
                if len(visible) > len(emitted):
                    yield Delta(visible[len(emitted) :])
                    emitted = visible

            full = self.tokenizer.decode(generated)
            if cut is not None:
                full = full[:cut]
            if len(full) > len(emitted):
                yield Delta(full[len(emitted) :])
            yield Finished(finish_reason, len(generated))


def encode_chat_prompt(
    messages: list[ChatMessage], tokenizer: tiktoken.Encoding
) -> list[int]:
    """Token genau wie beim Instruction-Tuning, dann ``### Assistant:``.

    Der Verlauf geht durch ``format_conversation``: Nach jeder Antwort steht das
    EOT-Token, und jedes Stück wird einzeln tokenisiert. Am Stück tokenisiert
    würde ``"\n\n###"`` zu anderen Token als im Training. Endet die Anfrage mit
    einer Assistant-Nachricht, setzt das Modell sie fort, ohne EOT dahinter.
    """
    history = [
        Message("system" if m.role == "developer" else m.role, m.content)
        for m in messages
    ]
    started = history.pop().content if history[-1].role == "assistant" else ""
    ids, _ = format_conversation(history, tokenizer)
    for text in ("### Assistant:\n", started):
        ids += tokenizer.encode(text, disallowed_special=())
    return ids


def create_app(engine: ModelEngine) -> FastAPI:
    """Baut die FastAPI-App aus einem geladenen Modell. Bewusst ohne Anmeldung."""
    created = int(time.time())
    app = FastAPI(
        title="INFM SOTA2 Chat API",
        version="0.1.0",
        description="OpenAI-kompatible Chat-Completions für ein trainiertes Modell.",
    )

    @app.exception_handler(ApiError)
    async def handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
        return _error_response(
            exc.message,
            param=exc.param,
            code=exc.code,
            status_code=exc.status_code,
            error_type=exc.error_type,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        first = errors[0] if errors else {}
        param = (
            ".".join(str(part) for part in first.get("loc", ()) if part != "body")
            or None
        )
        message = str(first.get("msg", "invalid request"))
        if param is not None:
            message = f"{param}: {message}"
        return _error_response(message, param=param, status_code=400)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models", response_model=ModelList)
    def list_models() -> ModelList:
        return ModelList(data=[_model_card(engine.model_name, created)])

    @app.get("/v1/models/{model_id}", response_model=ModelCard)
    def get_model(model_id: str) -> ModelCard:
        if model_id != engine.model_name:
            raise ApiError(
                f"The model {model_id!r} does not exist",
                param="model",
                code="model_not_found",
                status_code=404,
            )
        return _model_card(engine.model_name, created)

    @app.post(
        "/v1/chat/completions",
        response_model=ChatCompletion,
        response_model_exclude_none=True,
    )
    def chat_completions(
        request: ChatCompletionRequest,
    ) -> ChatCompletion | StreamingResponse:
        settings = _sampling_settings(engine, request)
        prompt_ids = engine.encode_messages(request.messages)
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        now = int(time.time())
        if request.stream:
            include_usage = bool(
                request.stream_options and request.stream_options.include_usage
            )
            return StreamingResponse(
                _stream_chat(
                    engine,
                    completion_id,
                    now,
                    prompt_ids,
                    settings,
                    include_usage,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        text, finish_reason, completion_tokens = _collect(engine, prompt_ids, settings)
        return ChatCompletion(
            id=completion_id,
            created=now,
            model=engine.model_name,
            choices=[
                ChatChoice(
                    message=ChatCompletionMessage(content=text),
                    finish_reason=finish_reason,
                )
            ],
            usage=Usage(
                prompt_tokens=len(prompt_ids),
                completion_tokens=completion_tokens,
                total_tokens=len(prompt_ids) + completion_tokens,
            ),
        )

    return app


def _sampling_settings(
    engine: ModelEngine, request: ChatCompletionRequest
) -> SamplingSettings:
    """Prüft die nicht unterstützten Parameter und füllt Defaults auf."""
    if request.n != 1:
        raise ApiError("Only n=1 is supported", param="n")
    if request.tools:
        raise ApiError("Tools are not supported", param="tools")
    if request.logprobs:
        raise ApiError("logprobs are not supported", param="logprobs")
    if request.max_tokens is not None and request.max_completion_tokens is not None:
        raise ApiError(
            "send either max_tokens or max_completion_tokens, not both",
            param="max_tokens",
        )

    max_new_tokens = request.max_completion_tokens
    if max_new_tokens is None:
        max_new_tokens = request.max_tokens
    if max_new_tokens is None:
        max_new_tokens = engine.defaults.max_new_tokens

    return SamplingSettings(
        max_new_tokens=max_new_tokens,
        temperature=(
            engine.defaults.temperature
            if request.temperature is None
            else request.temperature
        ),
        top_p=engine.defaults.top_p if request.top_p is None else request.top_p,
        top_k=engine.defaults.top_k if request.top_k is None else request.top_k,
        stop=_stops(request.stop),
        seed=request.seed,
    )


def _stops(value: str | list[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    stops = (value,) if isinstance(value, str) else tuple(value)
    if any(stop == "" for stop in stops):
        raise ApiError("stop must not be empty", param="stop")
    return stops


def _first_stop(text: str, stops: tuple[str, ...]) -> int | None:
    """Erste Position eines Stop-Worts in ``text``, sonst ``None``."""
    positions = [position for stop in stops if (position := text.find(stop)) >= 0]
    return min(positions) if positions else None


def _collect(
    engine: ModelEngine, prompt_ids: list[int], settings: SamplingSettings
) -> tuple[str, FinishReason, int]:
    parts: list[str] = []
    finish_reason: FinishReason = "stop"
    completion_tokens = 0
    for event in engine.complete(prompt_ids, settings):
        if isinstance(event, Delta):
            parts.append(event.text)
        else:
            finish_reason = event.finish_reason
            completion_tokens = event.completion_tokens
    return "".join(parts), finish_reason, completion_tokens


def _stream_chat(
    engine: ModelEngine,
    completion_id: str,
    created: int,
    prompt_ids: list[int],
    settings: SamplingSettings,
    include_usage: bool,
) -> Iterator[str]:
    """Server-Sent Events im Format von OpenAI, am Ende ``data: [DONE]``."""

    def chunk(
        choices: list[ChunkChoice], usage: Usage | None = None
    ) -> ChatCompletionChunk:
        return ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=engine.model_name,
            choices=choices,
            usage=usage,
        )

    yield _sse(chunk([ChunkChoice(delta=ChoiceDelta(role="assistant"))]))
    finish_reason: FinishReason = "stop"
    completion_tokens = 0
    for event in engine.complete(prompt_ids, settings):
        if isinstance(event, Delta):
            if event.text:
                delta = ChoiceDelta(content=event.text)
                yield _sse(chunk([ChunkChoice(delta=delta)]))
        else:
            finish_reason = event.finish_reason
            completion_tokens = event.completion_tokens
            delta = ChoiceDelta()
            yield _sse(chunk([ChunkChoice(delta=delta, finish_reason=finish_reason)]))
    if include_usage:
        usage = Usage(
            prompt_tokens=len(prompt_ids),
            completion_tokens=completion_tokens,
            total_tokens=len(prompt_ids) + completion_tokens,
        )
        yield _sse(chunk([], usage=usage))
    yield "data: [DONE]\n\n"


def _sse(chunk: ChatCompletionChunk) -> str:
    data = chunk.model_dump(exclude_none=True)
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _model_card(model_name: str, created: int) -> ModelCard:
    return ModelCard(id=model_name, created=created)


def _error_response(
    message: str,
    *,
    param: str | None = None,
    code: str | None = None,
    status_code: int = 400,
    error_type: str = "invalid_request_error",
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code,
            }
        },
    )
