"""Recover from LLM tool-call validation errors instead of failing the whole turn.

Providers such as Groq validate tool calls server-side. If the model invents a tool name
('checkavailableslots'), produces garbled tokens, or leaves out a required argument, the
request fails with HTTP 400 and the caller hears nothing. These helpers retry with a short
correction note and temperature 0, and if that still fails, ask for a plain spoken reply so
the call keeps going.

Works with any OpenAI-compatible client (groq.Groq, groq.AsyncGroq, openai.OpenAI, ...):

    resp = create_with_tool_retry(client.chat.completions.create,
                                  model=MODEL, messages=messages, tools=tools, temperature=0.3)

    resp = await acreate_with_tool_retry(async_client.chat.completions.create, ...)
"""

import logging
from typing import Any, Awaitable, Callable

log = logging.getLogger(__name__)


def tool_call_error(exc: BaseException) -> str | None:
    """Return the provider's message if `exc` is a rejected tool call, else None."""
    if getattr(exc, "status_code", None) != 400:
        return None
    body = getattr(exc, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(err, dict):
        err = {}
    message = str(err.get("message") or exc)
    if err.get("code") == "tool_use_failed" or "tool call validation failed" in message.lower():
        return message
    return None


def _tool_names(tools: list[dict[str, Any]]) -> list[str]:
    names = []
    for t in tools or []:
        fn = t.get("function", t)  # Chat Completions format or flat Realtime format
        if fn.get("name"):
            names.append(fn["name"])
    return names


def _correction(detail: str, names: list[str]) -> dict[str, str]:
    return {
        "role": "system",
        "content": (
            f"Your previous tool call was rejected: {detail}. "
            f"Use only these exact tool names: {', '.join(names)}. "
            "Include every required argument, taking details the caller already gave "
            "earlier in this conversation. If a detail is still missing, ask the caller for it instead."
        ),
    }


_FALLBACK = {
    "role": "system",
    "content": (
        "Do not call any tool in this reply. In one short sentence, tell the caller you need a "
        "moment and ask them to confirm the last detail they gave."
    ),
}


def create_with_tool_retry(
    create: Callable[..., Any],
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_retries: int = 2,
    **kwargs: Any,
) -> Any:
    names = _tool_names(tools or [])
    attempt_messages = list(messages)
    for attempt in range(max_retries + 1):
        try:
            return create(messages=attempt_messages, tools=tools, **kwargs)
        except Exception as exc:
            detail = tool_call_error(exc)
            if detail is None or not tools:
                raise
            log.warning("Tool call rejected (attempt %d): %s", attempt + 1, detail)
            attempt_messages = list(messages) + [_correction(detail, names)]
            kwargs["temperature"] = 0.0
    kwargs.pop("tool_choice", None)
    return create(messages=attempt_messages + [_FALLBACK], tools=tools, tool_choice="none", **kwargs)


async def acreate_with_tool_retry(
    create: Callable[..., Awaitable[Any]],
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_retries: int = 2,
    **kwargs: Any,
) -> Any:
    names = _tool_names(tools or [])
    attempt_messages = list(messages)
    for attempt in range(max_retries + 1):
        try:
            return await create(messages=attempt_messages, tools=tools, **kwargs)
        except Exception as exc:
            detail = tool_call_error(exc)
            if detail is None or not tools:
                raise
            log.warning("Tool call rejected (attempt %d): %s", attempt + 1, detail)
            attempt_messages = list(messages) + [_correction(detail, names)]
            kwargs["temperature"] = 0.0
    kwargs.pop("tool_choice", None)
    return await create(messages=attempt_messages + [_FALLBACK], tools=tools, tool_choice="none", **kwargs)
