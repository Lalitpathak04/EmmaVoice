import os
from typing import Any
from openai import AsyncOpenAI


class OpenAICompatLLM:
    def __init__(self) -> None:
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        self.api_key = os.getenv("LLM_API_KEY", os.getenv("GROQ_API_KEY", ""))
        self.model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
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
        api_messages.extend(messages)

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

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": api_messages,
            "temperature": 0.2,
        }
        if openai_tools:
            kwargs["tools"] = openai_tools
            kwargs["tool_choice"] = "auto"

        resp = await self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0].message

        tool_calls = []
        if choice.tool_calls:
            for tc in choice.tool_calls:
                tool_calls.append({
                    "call_id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                })

        return {
            "text": (choice.content or "").strip(),
            "tool_calls": tool_calls,
        }