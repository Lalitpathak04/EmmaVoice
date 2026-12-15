import os
from typing import Any

from openai import AsyncOpenAI

from speech_to_speech.LLM.llm_retry import acreate_with_tool_retry


def _sanitize_history(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop tool calls that never got a result, and results with no matching call.

    The API rejects the whole request (HTTP 400) if an assistant tool call has no
    tool reply, e.g. after a barge-in or when the model made two calls at once.
    """
    replied = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    valid_ids: set[str] = set()
    clean: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            ids = [tc.get("id") for tc in m["tool_calls"]]
            if all(i in replied for i in ids):
                clean.append(m)
                valid_ids.update(ids)
            elif m.get("content"):
                clean.append({"role": "assistant", "content": m["content"]})
            continue
        if m.get("role") == "tool" and m.get("tool_call_id") not in valid_ids:
            continue
        clean.append(m)
    return clean


class OpenAICompatLLM:
    def __init__(self) -> None:
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        self.api_key = os.getenv("LLM_API_KEY", os.getenv("GROQ_API_KEY", ""))
        self.model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
        self.temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))
        self.client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)

    async def generate(
        self,
        instructions: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        api_messages: list[dict[str, Any]] = []
        if instructions:
            api_messages.append({"role": "system", "content": instructions})
        api_messages.extend(_sanitize_history(messages))

        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                },
            }
            for t in tools
            if t.get("type") == "function"
        ]

        kwargs: dict[str, Any] = {"model": self.model, "temperature": self.temperature}
        if openai_tools:
            kwargs["tool_choice"] = "auto"
            # Retries rejected tool calls (bad names, missing arguments) with a correction
            # note at temperature 0, then falls back to a plain spoken reply.
            resp = await acreate_with_tool_retry(
                self.client.chat.completions.create,
                messages=api_messages,
                tools=openai_tools,
                **kwargs,
            )
        else:
            resp = await self.client.chat.completions.create(messages=api_messages, **kwargs)

        choice = resp.choices[0].message
        tool_calls = []
        for tc in choice.tool_calls or []:
            tool_calls.append({
                "call_id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments or "{}",
            })

        return {"text": (choice.content or "").strip(), "tool_calls": tool_calls}
