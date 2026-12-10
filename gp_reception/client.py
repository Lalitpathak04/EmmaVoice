import argparse
import asyncio
import base64
import contextlib
import json
import os
import queue
import threading
import time
import uuid
from collections import deque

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
BARGE_IN_GRACE_SECONDS = float(os.getenv("BARGE_IN_GRACE_SECONDS", "0.25"))
BARGE_IN_MIN_RMS = float(os.getenv("BARGE_IN_MIN_RMS", "420"))
BARGE_IN_ECHO_RATIO = float(os.getenv("BARGE_IN_ECHO_RATIO", "1.35"))
ALLOW_BARGE_IN = os.getenv("ALLOW_BARGE_IN", "1").lower() not in {"0", "false", "no"}


class BargeInGate:
    """Sends silence while the assistant plays, until the caller clearly talks over it."""

    def __init__(self) -> None:
        self._held: deque[bytes] = deque(maxlen=16)
        self._loud: deque[bool] = deque(maxlen=10)
        self._reset()

    def _reset(self) -> None:
        self._held.clear()
        self._loud.clear()
        self._echo = 0.0
        self._seen = 0
        self._open = False

    def process(self, chunk: bytes, playing: bool) -> list[bytes]:
        if not playing:
            self._reset()
            return [chunk]
        if self._open:
            return [chunk]

        samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(samples * samples)))
        silence = bytes(len(chunk))
        self._held.append(chunk)
        self._seen += 1

        if self._seen <= 15:  # first ~480 ms: measure the echo level
            self._echo = max(self._echo, rms)
            return [silence]

        loud = rms >= max(BARGE_IN_MIN_RMS, self._echo * BARGE_IN_ECHO_RATIO)
        self._loud.append(loud)
        if not loud:
            self._echo = max(rms, self._echo * 0.995)

        if sum(self._loud) >= 5:
            self._open = True
            print(f"\n[Gate] Caller talking over assistant (rms={rms:.0f}, echo={self._echo:.0f})")
            return list(self._held)  # include the start of what they said
        return [silence]


class AudioOutputPlayer:
    """Thread-safe non-blocking PCM16 output buffer with instant barge-in clear."""

    def __init__(self, sample_rate: int = TTS_SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self._buf = bytearray()
        self._stream: sd.RawOutputStream | None = None
        self._lock = threading.Lock()  # callback runs on the audio thread
        self._last_audio = 0.0

    def is_playing(self) -> bool:
        with self._lock:
            has_queued = bool(self._buf)
        return has_queued or (time.monotonic() - self._last_audio < BARGE_IN_GRACE_SECONDS)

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
        with self._lock:
            data = bytes(self._buf[:nbytes])
            del self._buf[:nbytes]
        if data:
            self._last_audio = time.monotonic()
        outdata[:nbytes] = data + b"\x00" * (nbytes - len(data))

    def enqueue(self, pcm16_bytes: bytes) -> None:
        with self._lock:
            self._buf.extend(pcm16_bytes)

    def clear(self) -> None:
        with self._lock:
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


async def send_session_update(ws: websockets.ClientConnection, allow_barge_in: bool) -> None:
    await safe_send(
        ws,
        {
            "type": "session.update",
            "session": {
                "instructions": GP_SYSTEM_INSTRUCTIONS,
                "tools": GP_TOOLS,
                "turn_detection": {
                    "type": "server_vad",
                    "interrupt_response": allow_barge_in,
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
    player: AudioOutputPlayer | None = None,
    allow_barge_in: bool = True,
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

    gate = BargeInGate()
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        blocksize=CHUNK_SAMPLES,
        device=device,
        callback=audio_callback,
    )

    mode_label = "barge-in enabled" if allow_barge_in else "barge-in disabled (speaker-safe)"
    print(f"[Mic] Streaming live audio ({SAMPLE_RATE} Hz, {CHUNK_SAMPLES} samples/chunk). Speak anytime ({mode_label})...")
    try:
        with stream:
            while not stop_event.is_set():
                try:
                    pcm_chunk = await asyncio.to_thread(audio_q.get, True, 0.1)
                except queue.Empty:
                    continue

                playing = player is not None and player.is_playing()
                if playing and not allow_barge_in:
                    # Pause outbound audio while assistant plays to prevent speaker echo/interrupts
                    continue

                chunks_to_send = gate.process(pcm_chunk, playing) if allow_barge_in else [pcm_chunk]
                for out_chunk in chunks_to_send:
                    sent = await safe_send(
                        ws,
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(out_chunk).decode("ascii"),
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
    allow_barge_in: bool = True,
) -> None:
    try:
        async for raw in ws:
            msg = json.loads(raw)
            etype = msg.get("type", "")

            if etype == "session.created":
                print("[Server] session.created -> sending session.update")
                await send_session_update(ws, allow_barge_in=allow_barge_in)

            elif etype == "session.updated":
                print("[Server] session.updated (GP instructions & tools active)")
                session_ready.set()
                await send_initial_greeting(ws)

            elif etype == "input_audio_buffer.speech_started":
                if allow_barge_in:
                    print("\n[VAD] Speech started (barge-in)")
                    if player is not None:
                        player.clear()
                else:
                    print("\n[VAD] Speech started")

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
    parser.add_argument("--no-barge-in", action="store_true", help="Pause mic streaming while Emma is speaking")
    parser.add_argument("--input-device", type=int, default=None, help="Sounddevice input device index")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    allow_barge_in = ALLOW_BARGE_IN and not args.no_barge_in
    session_ready = asyncio.Event()
    stop_event = asyncio.Event()

    player: AudioOutputPlayer | None = None
    if not args.no_speaker:
        player = AudioOutputPlayer(sample_rate=TTS_SAMPLE_RATE)
        player.start()

    try:
        async with websockets.connect(REALTIME_URL) as ws:
            tasks = [
                asyncio.create_task(
                    receive_loop(ws, session_ready, stop_event, player, allow_barge_in=allow_barge_in)
                ),
                asyncio.create_task(text_input_loop(ws, session_ready, stop_event)),
            ]
            if not args.text_only:
                tasks.append(
                    asyncio.create_task(
                        mic_stream_loop(
                            ws,
                            session_ready,
                            stop_event,
                            device=args.input_device,
                            player=player,
                            allow_barge_in=allow_barge_in,
                        )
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