"""Model providers behind one small interface, so the agent loop does not know which it is using.

A conversation is a list in the provider's own format. It only ever grows: both providers
tie prompt caching and replayed reasoning to an unchanged prefix.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import anthropic
import openai
from pydantic import BaseModel

KEY_FILE = Path("~/.config/vouchlens/openai_key")


class RunAborted(RuntimeError):
    """A problem that would hit every line, such as a rejected key."""


class ServiceError(RuntimeError):
    """The provider failed on this request, after the SDK's own retries."""


@dataclass
class Call:
    id: str
    name: str
    args: dict | None  # None when the arguments were not valid JSON


@dataclass
class Turn:
    """One model reply. `stop` is "tools", "done", or the provider's reason for ending early."""

    stop: str
    text: str
    calls: list[Call]
    raw: list
    model: str
    input_tokens: int  # excludes tokens read from or written to the cache
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass
class ToolResult:
    call_id: str
    parts: list = field(default_factory=list)  # str for text, bytes for a PNG
    is_error: bool = False


def schema(model: type[BaseModel]) -> dict:
    """JSON Schema with every property required and no extras, as both providers' strict modes need."""
    return anthropic.transform_schema(model)


def provider_of(model: str) -> str:
    return "openai" if model.startswith("gpt-") else "anthropic"


def client_for(model: str, key: str):
    """An SDK client that uses this key and nothing the server's owner has configured.

    Both SDKs fill gaps from the environment (organization, address, extra headers), so every
    setting that could carry the owner's account is given explicitly.
    """
    if not key:
        raise ValueError("a key is required")
    if provider_of(model) == "openai":
        return openai.OpenAI(
            api_key=key,
            base_url="https://api.openai.com/v1",
            default_headers={"OpenAI-Organization": openai.omit, "OpenAI-Project": openai.omit},
            max_retries=4,
        )
    if os.environ.get("ANTHROPIC_CUSTOM_HEADERS"):  # the SDK adds these to every client, credentials included
        raise RunAborted("this server sets ANTHROPIC_CUSTOM_HEADERS, so it cannot run on a visitor's Claude key")
    return anthropic.Anthropic(api_key=key, base_url="https://api.anthropic.com", max_retries=4)


def connect(model: str, effort: str, client=None):
    return (OpenAIProvider if provider_of(model) == "openai" else AnthropicProvider)(model, effort, client)


class AnthropicProvider:
    name = "Anthropic"

    def __init__(self, model: str, effort: str, client: anthropic.Anthropic | None = None):
        self.model, self.effort = model, effort
        self.client = client or anthropic.Anthropic(max_retries=4)

    @staticmethod
    def _parts(parts: list) -> list[dict]:
        return [
            dict(type="text", text=p)
            if isinstance(p, str)
            else dict(
                type="image",
                source=dict(type="base64", media_type="image/png", data=base64.standard_b64encode(p).decode()),
            )
            for p in parts
        ]

    def start(self, parts: list, system: str = "") -> list:
        return self.say([], parts)

    def say(self, conversation: list, parts: list) -> list:
        return [*conversation, dict(role="user", content=self._parts(parts))]

    def reply(self, conversation: list, turn: Turn) -> list:
        return [*conversation, dict(role="assistant", content=turn.raw)]

    def results(self, conversation: list, results: list[ToolResult]) -> list:
        blocks = [
            dict(type="tool_result", tool_use_id=r.call_id, content=self._parts(r.parts), is_error=r.is_error)
            for r in results
        ]
        return [*conversation, dict(role="user", content=blocks)]

    def send(self, conversation: list, *, system: str = "", tools: dict | None = None, output=None) -> Turn:
        config, kw = dict(effort=self.effort), {}
        if tools:
            kw["tools"] = [
                dict(name=n, description=about, input_schema=schema(m), strict=True) for n, (m, about) in tools.items()
            ]
            kw |= dict(system=system, cache_control=dict(type="ephemeral"))
        if output:
            config["format"] = dict(type="json_schema", schema=schema(output))
        try:
            r = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=conversation,
                output_config=config,
                **kw,
            )
        except anthropic.AuthenticationError as e:  # the provider's own text can repeat part of the key
            raise RunAborted("Anthropic rejected the API key") from e
        except (
            anthropic.PermissionDeniedError,
            anthropic.NotFoundError,
            anthropic.BadRequestError,
        ) as e:
            raise RunAborted(f"the Claude API refused the request: {e.message}") from e
        except anthropic.APIError as e:
            raise ServiceError(type(e).__name__) from e
        except TypeError as e:  # the SDK's error when it finds no credentials at all
            raise RunAborted("no Claude API credentials found; run `ant auth login` or set ANTHROPIC_API_KEY") from e
        u = r.usage
        return Turn(
            stop={"tool_use": "tools", "end_turn": "done"}.get(r.stop_reason, r.stop_reason or "unknown"),
            text=next((b.text for b in reversed(r.content) if b.type == "text"), ""),
            calls=[Call(b.id, b.name, b.input) for b in r.content if b.type == "tool_use"],
            raw=r.content,
            model=r.model,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cache_read_tokens=u.cache_read_input_tokens or 0,
            cache_write_tokens=u.cache_creation_input_tokens or 0,
        )


def openai_key() -> str:
    """OPENAI_API_KEY, or a private file so the key need not sit in a shell profile."""
    if key := os.environ.get("OPENAI_API_KEY", "").strip():
        return key
    path = KEY_FILE.expanduser()
    if path.exists() and (key := path.read_text().strip()):
        return key
    raise RunAborted(f"no OpenAI key found; set OPENAI_API_KEY or save the key in {KEY_FILE}")


class OpenAIProvider:
    name = "OpenAI"

    def __init__(self, model: str, effort: str, client: openai.OpenAI | None = None):
        self.model, self.effort = model, effort
        self.client = client or openai.OpenAI(api_key=openai_key(), max_retries=4)

    @staticmethod
    def _parts(parts: list) -> list[dict]:
        return [
            dict(type="input_text", text=p)
            if isinstance(p, str)
            else dict(
                type="input_image",
                image_url="data:image/png;base64," + base64.standard_b64encode(p).decode(),
                detail="high",
            )
            for p in parts
        ]

    def start(self, parts: list, system: str = "") -> list:
        # A leading developer message is cacheable; the top-level `instructions` field is not.
        lead = [dict(role="developer", content=[dict(type="input_text", text=system)])] if system else []
        return self.say(lead, parts)

    def say(self, conversation: list, parts: list) -> list:
        return [*conversation, dict(role="user", content=self._parts(parts))]

    def reply(self, conversation: list, turn: Turn) -> list:
        return [*conversation, *turn.raw]

    def results(self, conversation: list, results: list[ToolResult]) -> list:
        return [
            *conversation,
            *(dict(type="function_call_output", call_id=r.call_id, output=self._parts(r.parts)) for r in results),
        ]

    def send(self, conversation: list, *, system: str = "", tools: dict | None = None, output=None) -> Turn:
        kw = {}
        if tools:
            kw["tools"] = [
                dict(type="function", name=n, description=about, parameters=schema(m), strict=True)
                for n, (m, about) in tools.items()
            ]
        if output:
            kw["text"] = dict(
                format=dict(type="json_schema", name=output.__name__.lower(), schema=schema(output), strict=True)
            )
        try:
            r = self.client.responses.create(
                model=self.model,
                input=conversation,
                max_output_tokens=25000,
                reasoning=dict(effort=self.effort),
                store=False,  # reasoning comes back encrypted and is replayed from our own copy
                **kw,
            )
        except openai.AuthenticationError as e:
            raise RunAborted("OpenAI rejected the API key") from e
        except (
            openai.PermissionDeniedError,
            openai.NotFoundError,
            openai.BadRequestError,
        ) as e:
            raise RunAborted(f"the OpenAI API refused the request: {e.message}") from e
        except openai.RateLimitError as e:
            if e.code == "insufficient_quota":  # no credit left: retrying cannot help
                raise RunAborted(f"the OpenAI account has no credit available: {e.message}") from e
            raise ServiceError(type(e).__name__) from e
        except openai.APIError as e:
            raise ServiceError(type(e).__name__) from e
        calls, refused = [], False
        for item in r.output:
            if item.type == "function_call":
                try:
                    args = json.loads(item.arguments)
                except json.JSONDecodeError:
                    args = None
                calls.append(Call(item.call_id, item.name, args))
            elif item.type == "message":
                refused |= any(c.type == "refusal" for c in item.content)
        if r.status != "completed":
            stop = (r.incomplete_details and r.incomplete_details.reason) or r.status or "unknown"
        else:
            stop = "refusal" if refused else "tools" if calls else "done"
        u = r.usage
        read = u.input_tokens_details.cached_tokens or 0 if u else 0
        write = getattr(u.input_tokens_details, "cache_write_tokens", 0) or 0 if u else 0
        return Turn(
            stop=stop,
            text=r.output_text,
            calls=calls,
            raw=[item.model_dump(mode="json", by_alias=True, exclude_none=True) for item in r.output],
            model=r.model,
            input_tokens=u.input_tokens - read - write if u else 0,
            output_tokens=u.output_tokens if u else 0,
            cache_read_tokens=read,
            cache_write_tokens=write,
        )
