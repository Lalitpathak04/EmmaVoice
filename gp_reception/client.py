import argparse
import asyncio
import base64
import contextlib
import json
import os
import queue
import uuid

import numpy as np
import sounddevice as sd
import websockets
from websockets.exceptions import ConnectionClosed

from gp_reception.prompts import GP_SYSTEM_INSTRUCTIONS, has_red_flag_keyword
from gp_reception.tools import GP_TOOLS, execute_gp_tool

REALTIME_URL = os.getenv("REALTIME_URL", "ws://127.0.0.1:8765/v1/realtime")
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SAMPLES = 512  # 32 ms at 16 kHz
TTS_SAMPLE_RATE = int(os.getenv("TTS_SAMPLE_RATE", "22050"))
BARGE_IN_GRACE_SECONDS = float(os.getenv("BARGE_IN_GRACE_SECONDS", "0.4"))


class AudioOutputPlayer:
    """Thread-safe non-blocking PCM16 output buffer with instant barge-in clear."""

    def __init__(self, sample_rate: int = TTS_SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self._buf = bytearray()
        self._stream: sd.RawOutputStream | None = None

    def start(self) -> None:
        self._stream = sd.RawOutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=1024,
            callback=self._callback,
        )
        self._stream.start()

    def _callback(self, outdata: memoryview, frames: int, time_info, status) -> None:
        nbytes = frames * 2  # 2 bytes per int16 sample
        available = len(self._buf)
        if available >= nbytes:
            outdata[:nbytes] = self._buf[:nbytes]
            del self._buf[:nbytes]
        elif available > 0:
            outdata[:available] = self._buf[:available]
            outdata[available:nbytes] = b"\x00" * (nbytes - available)
            self._buf.clear()
        else:
            outdata[:nbytes] = b"\x00" * nbytes

    def enqueue(self, pcm16_bytes: bytes) -> None:
        self._buf.extend(pcm16_bytes)

    def clear(self) -> None:
        self._buf.clear()

    def stop(self) -> None:
        if self._stream is not None:
            with contextlib.suppress(sd.PortAudioError):
                self._stream.stop()
                self._stream.close()
            self._stream = None


async def safe_send(ws: websockets.ClientConnection, payload: dict) -> bool:
    try:
        await ws.send(json.dumps(payload))
        return True
    except (ConnectionClosed, RuntimeError):
        return False


async def send_session_update(ws: websockets.ClientConnection) -> None:
    await safe_send(
        ws,
        {
            "type": "session.update",
            "session": {
                "instructions": GP_SYSTEM_INSTRUCTIONS,
                "tools": GP_TOOLS,
                "turn_detection": {
                    "type": "server_vad",
                    "interrupt_response": True,
                },
            },
        },
    )


async def send_initial_greeting(ws: websockets.ClientConnection) -> None:
    await safe_send(
        ws,
        {
            "type": "conversation.item.create",
            "item": {
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "[Call connected. Greet the caller briefly as Emma from the GP surgery and ask how you can help.]",
                    }
                ],
            },
        },
    )
    await safe_send(ws, {"type": "response.create"})


async def send_user_text(ws: websockets.ClientConnection, text: str) -> None:
    if has_red_flag_keyword(text):
        print(f"[SAFETY ALERT] Red-flag keyword detected in input: {text!r}")

    ok = await safe_send(
        ws,
        {
            "type": "conversation.item.create",
            "item": {
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        },
    )
    if ok:
        await safe_send(ws, {"type": "response.create"})


async def mic_stream_loop(
    ws: websockets.ClientConnection,
    session_ready: asyncio.Event,
    stop_event: asyncio.Event,
    device: int | str | None = None,
) -> None:
    """Capture 16 kHz mono int16 mic audio in 512-sample chunks and stream base64 PCM."""
    await session_ready.wait()
    audio_q: queue.Queue[bytes] = queue.Queue(maxsize=100)

    def audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            print(f"\n[Mic Warning] {status}")
        pcm_bytes = indata.tobytes()
        try:
            audio_q.put_nowait(pcm_bytes)
        except queue.Full:
            pass

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        blocksize=CHUNK_SAMPLES,
        device=device,
        callback=audio_callback,
    )

    print(f"[Mic] Streaming live audio ({SAMPLE_RATE} Hz, {CHUNK_SAMPLES} samples/chunk). Speak anytime (barge-in enabled)...")
    try:
        with stream:
            while not stop_event.is_set():
                try:
                    pcm_chunk = await asyncio.to_thread(audio_q.get, True, 0.1)
                except queue.Empty:
                    continue

                b64_pcm = base64.b64encode(pcm_chunk).decode("ascii")
                sent = await safe_send(
                    ws,
                    {
                        "type": "input_audio_buffer.append",
                        "audio": b64_pcm,
                    },
                )
                if not sent:
                    stop_event.set()
                    break
    except asyncio.CancelledError:
        pass


async def receive_loop(
    ws: websockets.ClientConnection,
    session_ready: asyncio.Event,
    stop_event: asyncio.Event,
    player: AudioOutputPlayer | None = None,
) -> None:
    assistant_speaking_until = 0.0
    try:
        async for raw in ws:
            msg = json.loads(raw)
            etype = msg.get("type", "")

            if etype == "session.created":
                print("[Server] session.created -> sending session.update")
                await send_session_update(ws)

            elif etype == "session.updated":
                print("[Server] session.updated (GP instructions & tools active)")
                session_ready.set()
                await send_initial_greeting(ws)

            elif etype == "input_audio_buffer.speech_started":
                now = asyncio.get_running_loop().time()
                if now < assistant_speaking_until:
                    # Brief guard against speaker bleed right as assistant speech begins
                    continue
                print("\n[VAD] Speech started (barge-in)")
                if player is not None:
                    player.clear()

            elif etype == "input_audio_buffer.speech_stopped":
                print("[VAD] Speech stopped -> transcribing...")

            elif etype == "conversation.item.input_audio_transcription.completed":
                transcript = msg.get("transcript", "")
                print(f"[Caller] {transcript}")
                if has_red_flag_keyword(transcript):
                    print("[SAFETY ALERT] Red-flag keyword in caller speech!")

            elif etype == "response.output_audio_transcript.delta":
                print(msg.get("delta", ""), end="", flush=True)

            elif etype == "response.output_audio_transcript.done":
                print()

            elif etype == "response.output_audio.delta":
                b64_audio = msg.get("delta", "")
                if b64_audio:
                    pcm = base64.b64decode(b64_audio)
                    if player is not None:
                        player.enqueue(pcm)
                    chunk_dur = len(pcm) / (TTS_SAMPLE_RATE * 2)
                    assistant_speaking_until = max(
                        assistant_speaking_until,
                        asyncio.get_running_loop().time() + chunk_dur + BARGE_IN_GRACE_SECONDS,
                    )

            elif etype == "response.function_call_arguments.done":
                call_id = msg.get("call_id", "")
                fn_name = msg.get("name", "")
                fn_args = msg.get("arguments", "{}")
                print(f"\n[Tool Call] {fn_name}({fn_args})")
                output = execute_gp_tool(fn_name, fn_args)
                print(f"[Tool Output] {output}")

                await safe_send(
                    ws,
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": output,
                        },
                    },
                )
                await safe_send(ws, {"type": "response.create"})

            elif etype == "response.done":
                status = msg.get("response", {}).get("status")
                if status and status not in {"completed", "cancelled"}:
                    print(f"[Response Status] {status}: {msg.get('response', {}).get('status_details')}")

            elif etype == "error":
                print(f"\n[Protocol Error] {msg}")
    except (ConnectionClosed, asyncio.CancelledError):
        pass
    finally:
        stop_event.set()


async def text_input_loop(
    ws: websockets.ClientConnection,
    session_ready: asyncio.Event,
    stop_event: asyncio.Event,
) -> None:
    await session_ready.wait()
    loop = asyncio.get_running_loop()
    print("Type a message anytime (or 'quit' to exit):")
    try:
        while not stop_event.is_set():
            line = await loop.run_in_executor(None, lambda: input("> "))
            if stop_event.is_set():
                break
            line = line.strip()
            if not line:
                continue
            if line.lower() in {"quit", "exit"}:
                stop_event.set()
                with contextlib.suppress(ConnectionClosed, RuntimeError):
                    await ws.close()
                break
            await send_user_text(ws, line)
    except (EOFError, asyncio.CancelledError):
        stop_event.set()


async def main() -> None:
    parser = argparse.ArgumentParser(description="EmmaVoice GP Reception Realtime Client")
    parser.add_argument("--text-only", action="store_true", help="Disable live microphone capture")
    parser.add_argument("--no-speaker", action="store_true", help="Disable speaker playback")
    parser.add_argument("--input-device", type=int, default=None, help="Sounddevice input device index")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    session_ready = asyncio.Event()
    stop_event = asyncio.Event()

    player: AudioOutputPlayer | None = None
    if not args.no_speaker:
        player = AudioOutputPlayer(sample_rate=TTS_SAMPLE_RATE)
        player.start()

    try:
        async with websockets.connect(REALTIME_URL) as ws:
            tasks = [
                asyncio.create_task(receive_loop(ws, session_ready, stop_event, player)),
                asyncio.create_task(text_input_loop(ws, session_ready, stop_event)),
            ]
            if not args.text_only:
                tasks.append(
                    asyncio.create_task(
                        mic_stream_loop(ws, session_ready, stop_event, device=args.input_device)
                    )
                )

            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            stop_event.set()
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                with contextlib.suppress(asyncio.CancelledError, ConnectionClosed):
                    task.result()
    finally:
        if player is not None:
            player.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nDisconnected.")