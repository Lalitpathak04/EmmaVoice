import asyncio
import base64
import json
import uuid
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn

from speech_to_speech.VAD.energy_vad import FrameVAD
from speech_to_speech.STT.whisper_stt import WhisperSTT
from speech_to_speech.LLM.openai_compat_llm import OpenAICompatLLM
from speech_to_speech.TTS.piper_tts import PiperTTS
from speech_to_speech.VAD.silero_vad import SileroFrameVAD

load_dotenv()

app = FastAPI(title="EmmaVoice Realtime Server")

stt_engine = WhisperSTT(model_size="base.en", device="cpu", compute_type="int8")
llm_engine = OpenAICompatLLM()
tts_engine = PiperTTS()

MIN_UTTERANCE_BYTES = int(16000 * 2 * 0.4)  # 0.4s of 16 kHz mono int16 audio


@dataclass
class SessionMemory:
    verified: bool = False
    patient_id: str | None = None
    patient_name: str | None = None
    last_booking_ref: str | None = None


@dataclass
class SessionState:
    session_id: str = field(default_factory=lambda: f"sess_{uuid.uuid4().hex[:12]}")
    instructions: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)
    turn_detection: dict[str, Any] | None = field(
        default_factory=lambda: {"type": "server_vad", "interrupt_response": True}
    )
    history: list[dict[str, Any]] = field(default_factory=list)
    active_task: asyncio.Task[Any] | None = None
    vad: SileroFrameVAD = field(default_factory=SileroFrameVAD)
    memory: SessionMemory = field(default_factory=SessionMemory)


async def send_event(ws: WebSocket, payload: dict[str, Any]) -> None:
    try:
        await ws.send_text(json.dumps(payload))
    except (WebSocketDisconnect, RuntimeError):
        pass


async def run_response(ws: WebSocket, state: SessionState) -> None:
    response_id = f"resp_{uuid.uuid4().hex[:12]}"
    item_id = f"item_{uuid.uuid4().hex[:12]}"

    await send_event(ws, {
        "type": "response.created",
        "response": {"id": response_id, "status": "in_progress"},
    })

    try:
        result = await llm_engine.generate(
            instructions=state.instructions,
            messages=state.history,
            tools=state.tools,
        )

        # 1. Handle tool calls if present
        if result["tool_calls"]:
            assistant_tool_calls = []
            for tc in result["tool_calls"]:
                assistant_tool_calls.append({
                    "id": tc["call_id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                })
                await send_event(ws, {
                    "type": "response.function_call_arguments.done",
                    "response_id": response_id,
                    "item_id": item_id,
                    "call_id": tc["call_id"],
                    "name": tc["name"],
                    "arguments": tc["arguments"],
                })

            state.history.append({
                "role": "assistant",
                "content": result["text"] or None,
                "tool_calls": assistant_tool_calls,
            })

            await send_event(ws, {
                "type": "response.done",
                "response": {"id": response_id, "status": "completed"},
            })
            return

        # 2. Handle spoken text response
        reply_text = result["text"]
        if reply_text:
            state.history.append({"role": "assistant", "content": reply_text})

            await send_event(ws, {
                "type": "response.output_audio_transcript.delta",
                "response_id": response_id,
                "item_id": item_id,
                "delta": reply_text,
            })
            await send_event(ws, {
                "type": "response.output_audio_transcript.done",
                "response_id": response_id,
                "item_id": item_id,
                "transcript": reply_text,
            })

            pcm_audio = await tts_engine.synthesize(reply_text)
            if pcm_audio:
                chunk_size = 4096
                for i in range(0, len(pcm_audio), chunk_size):
                    b64_chunk = base64.b64encode(pcm_audio[i : i + chunk_size]).decode("ascii")
                    await send_event(ws, {
                        "type": "response.output_audio.delta",
                        "response_id": response_id,
                        "item_id": item_id,
                        "delta": b64_chunk,
                    })
                await send_event(ws, {
                    "type": "response.output_audio.done",
                    "response_id": response_id,
                    "item_id": item_id,
                })

        await send_event(ws, {
            "type": "response.done",
            "response": {"id": response_id, "status": "completed"},
        })

    except asyncio.CancelledError:
        await send_event(ws, {
            "type": "response.done",
            "response": {
                "id": response_id,
                "status": "cancelled",
                "status_details": {"reason": "turn_detected"},
            },
        })
        raise
    except Exception as exc:
        await send_event(ws, {
            "type": "error",
            "error": {"type": "server_error", "message": str(exc)},
        })
        await send_event(ws, {
            "type": "response.done",
            "response": {"id": response_id, "status": "failed"},
        })


def trigger_response(ws: WebSocket, state: SessionState) -> None:
    if state.active_task and not state.active_task.done():
        state.active_task.cancel()
    state.active_task = asyncio.create_task(run_response(ws, state))


@app.get("/v1/realtime/capabilities")
async def capabilities() -> dict[str, Any]:
    return {
        "pipelines": [{
            "index": 0,
            "stt": {"languages": [{"code": "en", "name": "english"}], "supports_language_selection": True, "supports_auto": True},
            "tts": {"languages": [{"code": "en", "name": "english"}], "supports_language_selection": True, "supports_auto": False},
            "conversation": {"languages": [{"code": "en", "name": "english"}], "selectable_languages": [{"code": "en", "name": "english"}], "session_auto_supported": True},
        }]
    }


@app.websocket("/v1/realtime")
async def realtime_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    state = SessionState()

    await send_event(ws, {
        "type": "session.created",
        "session": {
            "id": state.session_id,
            "instructions": state.instructions,
            "tools": state.tools,
            "turn_detection": state.turn_detection,
        },
    })

    try:
        while True:
            raw = await ws.receive_text()
            event = json.loads(raw)
            etype = event.get("type", "")

            if etype == "session.update":
                sess = event.get("session", {})
                if "instructions" in sess:
                    state.instructions = sess["instructions"]
                if "tools" in sess:
                    state.tools = sess["tools"]
                if "turn_detection" in sess:
                    state.turn_detection = sess["turn_detection"]

                await send_event(ws, {
                    "type": "session.updated",
                    "session": {
                        "id": state.session_id,
                        "instructions": state.instructions,
                        "tools": state.tools,
                        "turn_detection": state.turn_detection,
                    },
                })

            elif etype == "input_audio_buffer.append":
                b64_audio = event.get("audio", "")
                if not b64_audio:
                    continue
                pcm_chunk = base64.b64decode(b64_audio)
                vad_event, utterance = state.vad.process_chunk(pcm_chunk)

                if vad_event == "speech_started":
                    if state.active_task and not state.active_task.done():
                        state.active_task.cancel()
                    await send_event(ws, {"type": "input_audio_buffer.speech_started"})

                elif vad_event == "speech_stopped" and utterance:
                    await send_event(ws, {"type": "input_audio_buffer.speech_stopped"})
                    if len(utterance) < MIN_UTTERANCE_BYTES:
                        continue
                    transcript = await stt_engine.transcribe(utterance)
                    if transcript:
                        item_id = f"item_{uuid.uuid4().hex[:12]}"
                        state.history.append({"role": "user", "content": transcript})
                        await send_event(ws, {
                            "type": "conversation.item.input_audio_transcription.completed",
                            "item_id": item_id,
                            "transcript": transcript,
                        })
                        trigger_response(ws, state)

            elif etype == "conversation.item.create":
                item = event.get("item", {})
                item_type = item.get("type")
                if item_type == "message" and item.get("role") == "user":
                    texts = [
                        c.get("text", "")
                        for c in item.get("content", [])
                        if c.get("type") == "input_text"
                    ]
                    joined = " ".join(texts).strip()
                    if joined:
                        state.history.append({"role": "user", "content": joined})
                        await send_event(ws, {"type": "conversation.item.created", "item": item})
                elif item_type == "function_call_output":
                    output_str = item.get("output", "{}")
                    state.history.append({
                        "role": "tool",
                        "tool_call_id": item.get("call_id", ""),
                        "content": output_str,
                    })
                    try:
                        parsed = json.loads(output_str)
                        if isinstance(parsed, dict):
                            if parsed.get("verified") is True:
                                state.memory.verified = True
                                state.memory.patient_id = parsed.get("patient_id") or state.memory.patient_id
                                state.memory.patient_name = parsed.get("full_name") or parsed.get("name") or state.memory.patient_name
                            if parsed.get("booking_ref") or parsed.get("reference"):
                                state.memory.last_booking_ref = parsed.get("booking_ref") or parsed.get("reference")
                    except (json.JSONDecodeError, TypeError):
                        pass

            elif etype == "response.create":
                trigger_response(ws, state)

            elif etype == "response.cancel":
                if state.active_task and not state.active_task.done():
                    state.active_task.cancel()

            else:
                await send_event(ws, {
                    "type": "error",
                    "error": {"type": "unknown_or_invalid_event", "message": f"Unsupported event: {etype}"},
                })

    except WebSocketDisconnect:
        state.vad.reset()
        if state.active_task and not state.active_task.done():
            state.active_task.cancel()


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8765)


if __name__ == "__main__":
    main()