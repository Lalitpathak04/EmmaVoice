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

try:
    from gp_reception.audio_processing import WebRTCAudioProcessor
except ImportError:  # `pip install livekit` to enable WebRTC echo cancellation / noise suppression
    WebRTCAudioProcessor = None

REALTIME_URL = os.getenv("REALTIME_URL", "ws://127.0.0.1:8765/v1/realtime")
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SAMPLES = 512  # 32 ms at 16 kHz
TTS_SAMPLE_RATE = int(os.getenv("TTS_SAMPLE_RATE", "22050"))

# Lower output volume = less echo for the mic to pick up. 0.6-0.8 is a good start on laptop speakers.
TTS_OUTPUT_GAIN = float(os.getenv("TTS_OUTPUT_GAIN", "1.0"))
# Extra time after the last sample leaves the buffer, on top of the device latency (room reverb tail).
BARGE_IN_GRACE_SECONDS = float(os.getenv("BARGE_IN_GRACE_SECONDS", "0.35"))
BARGE_IN_MIN_RMS = float(os.getenv("BARGE_IN_MIN_RMS", "420"))
# The mic must be this many times louder than the echo we predict from what the speaker is playing.
BARGE_IN_ECHO_MARGIN = float(os.getenv("BARGE_IN_ECHO_MARGIN", "2.0"))
BARGE_IN_CALIBRATION_CHUNKS = 10  # ~320 ms at the start of each playback used to learn speaker->mic coupling
REF_LOOKBACK_SECONDS = 0.35       # covers mic latency + room echo tail
MIC_HIGHPASS_HZ = float(os.getenv("MIC_HIGHPASS_HZ", "100"))  # 0 disables
USE_WEBRTC_APM = os.getenv("USE_WEBRTC_APM", "1").lower() not in {"0", "false", "no"}
APM_NOISE_SUPPRESSION = os.getenv("APM_NOISE_SUPPRESSION", "1").lower() not in {"0", "false", "no"}
APM_AUTO_GAIN = os.getenv("APM_AUTO_GAIN", "0").lower() not in {"0", "false", "no"}
ALLOW_BARGE_IN = os.getenv("ALLOW_BARGE_IN", "1").lower() not in {"0", "false", "no"}


def _rms(pcm16: bytes) -> float:
    if not pcm16:
        return 0.0
    samples = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(samples * samples)))


class HighPassFilter:
    """First-order high-pass that strips fan rumble, desk thumps, handling noise and DC offset.

    These low frequencies carry no speech information but inflate RMS levels and
    confuse both the barge-in gate and the VAD.
    """

    def __init__(self, cutoff_hz: float, sample_rate: int = SAMPLE_RATE) -> None:
        rc = 1.0 / (2.0 * np.pi * cutoff_hz)
        dt = 1.0 / sample_rate
        self._a = rc / (rc + dt)
        self._prev_x = 0.0
        self._prev_y = 0.0

    def process(self, chunk: bytes) -> bytes:
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float32).tolist()
        a, px, py = self._a, self._prev_x, self._prev_y
        out = []
        for xi in x:
            py = a * (py + xi - px)
            px = xi
            out.append(py)
        self._prev_x, self._prev_y = px, py
        return np.clip(np.asarray(out, dtype=np.float32), -32768, 32767).astype(np.int16).tobytes()


class AudioOutputPlayer:
    """Thread-safe non-blocking PCM16 output buffer with instant barge-in clear.

    Also keeps a short history of how loud the speaker was, so the mic gate can
    predict how much echo to expect at any moment.
    """

    def __init__(self, sample_rate: int = TTS_SAMPLE_RATE, gain: float = TTS_OUTPUT_GAIN) -> None:
        self.sample_rate = sample_rate
        self.gain = gain
        self._buf = bytearray()
        self._stream: sd.RawOutputStream | None = None
        self._lock = threading.Lock()  # callback runs on the audio thread
        self._last_audio = 0.0         # monotonic time the last real sample is *heard*
        self._latency = 0.0
        self._ref: deque[tuple[float, float]] = deque(maxlen=256)  # (heard_at, rms)
        # Called with every block sent to the speaker (silence included); feeds the echo canceller.
        self.on_output = None

    @property
    def latency(self) -> float:
        return self._latency

    def is_playing(self) -> bool:
        with self._lock:
            has_queued = bool(self._buf)
            last = self._last_audio
        return has_queued or time.monotonic() < last + BARGE_IN_GRACE_SECONDS

    def reference_rms(self, lookback: float = REF_LOOKBACK_SECONDS) -> float:
        """Loudest speaker output that was audible during the last `lookback` seconds."""
        now = time.monotonic()
        with self._lock:
            vals = [r for t, r in self._ref if now - lookback <= t <= now]
        return max(vals) if vals else 0.0

    def start(self) -> None:
        self._stream = sd.RawOutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=1024,
            latency="low",
            callback=self._callback,
        )
        self._stream.start()
        # Audio handed to the device now is actually heard this much later.
        self._latency = float(self._stream.latency)
        print(f"[Speaker] Output latency {self._latency * 1000:.0f} ms")

    def _callback(self, outdata: memoryview, frames: int, time_info, status) -> None:
        nbytes = frames * 2  # 2 bytes per int16 sample
        heard_at = time.monotonic() + self._latency
        with self._lock:
            data = bytes(self._buf[:nbytes])
            del self._buf[:nbytes]
            rms = _rms(data[: len(data) // 2 * 2]) if data else 0.0
            if data:
                self._last_audio = heard_at + len(data) / 2 / self.sample_rate
            self._ref.append((heard_at, rms))
        block = data + b"\x00" * (nbytes - len(data))
        outdata[:nbytes] = block
        if self.on_output is not None:
            try:
                self.on_output(block)
            except Exception as exc:  # never let the reference path break playback
                print(f"\n[Speaker Warning] echo reference failed: {exc}")
                self.on_output = None

    def enqueue(self, pcm16_bytes: bytes) -> None:
        if self.gain != 1.0 and pcm16_bytes:
            even = pcm16_bytes[: len(pcm16_bytes) // 2 * 2]
            samples = np.frombuffer(even, dtype=np.int16).astype(np.float32) * self.gain
            pcm16_bytes = np.clip(samples, -32768, 32767).astype(np.int16).tobytes()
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


class BargeInGate:
    """Sends silence while the assistant plays, until the caller clearly talks over it.

    Instead of one fixed echo level, it learns how strongly the speaker leaks into the
    mic (the "coupling") and compares each mic chunk with the echo predicted from what
    the speaker is playing right now. Loud TTS syllables raise the bar; pauses between
    sentences lower it, which is exactly when callers tend to interrupt.
    """

    def __init__(self, player: AudioOutputPlayer | None) -> None:
        self._player = player
        self._held: deque[bytes] = deque(maxlen=16)
        self._loud: deque[bool] = deque(maxlen=8)
        self._coupling: float | None = None  # mic_rms / speaker_rms; kept across turns
        self._reset()

    def _reset(self) -> None:
        self._held.clear()
        self._loud.clear()
        self._seen = 0
        self._open = False

    def _learn(self, rms: float, ref: float, rate: float) -> None:
        if ref < 200:  # speaker too quiet to say anything useful about coupling
            return
        ratio = rms / ref
        if self._coupling is None:
            self._coupling = ratio
        else:
            self._coupling = (1 - rate) * self._coupling + rate * ratio

    def process(self, chunk: bytes, playing: bool) -> list[bytes]:
        if not playing:
            self._reset()
            return [chunk]
        if self._open:
            return [chunk]

        rms = _rms(chunk)
        ref = self._player.reference_rms() if self._player is not None else 0.0
        silence = bytes(len(chunk))
        self._held.append(chunk)
        self._seen += 1

        if self._seen <= BARGE_IN_CALIBRATION_CHUNKS:
            self._learn(rms, ref, rate=0.3)
            return [silence]

        coupling = self._coupling if self._coupling is not None else 1.0
        expected_echo = coupling * ref
        threshold = max(BARGE_IN_MIN_RMS, expected_echo * BARGE_IN_ECHO_MARGIN)
        loud = rms >= threshold
        self._loud.append(loud)
        if not loud:
            self._learn(rms, ref, rate=0.02)  # slow drift tracking while it's clearly echo

        if sum(self._loud) >= 5:  # ~160 ms of the last ~256 ms above the echo prediction
            self._open = True
            print(f"\n[Gate] Caller talking over assistant (rms={rms:.0f}, predicted echo={expected_echo:.0f})")
            return list(self._held)  # include the start of what they said
        return [silence]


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
    apm: "WebRTCAudioProcessor | None" = None,
) -> None:
    """Capture 16 kHz mono int16 mic audio in 512-sample chunks and stream base64 PCM."""
    await session_ready.wait()
    audio_q: queue.Queue[bytes] = queue.Queue(maxsize=100)
    dropped = 0

    def audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
        nonlocal dropped
        if status:
            print(f"\n[Mic Warning] {status}")
        try:
            audio_q.put_nowait(indata.tobytes())
        except queue.Full:
            dropped += 1

    gate = BargeInGate(player)
    # The APM has its own high-pass filter, so only use ours without it.
    hpf = HighPassFilter(MIC_HIGHPASS_HZ) if MIC_HIGHPASS_HZ > 0 and apm is None else None
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        blocksize=CHUNK_SAMPLES,
        latency="low",
        device=device,
        callback=audio_callback,
    )

    mode_label = "barge-in enabled" if allow_barge_in else "barge-in disabled (speaker-safe)"
    if apm is not None:
        print("[Mic] WebRTC audio processing on (echo cancellation: "
              f"{'on' if apm.echo_cancellation else 'off'}, noise suppression: {'on' if APM_NOISE_SUPPRESSION else 'off'})")
    print(f"[Mic] Streaming live audio ({SAMPLE_RATE} Hz, {CHUNK_SAMPLES} samples/chunk). Speak anytime ({mode_label})...")
    try:
        with stream:
            if apm is not None and player is not None:
                delay_ms = (float(stream.latency) + player.latency) * 1000
                apm.set_delay_ms(delay_ms)
                print(f"[Mic] Echo path delay estimate {delay_ms:.0f} ms")
            while not stop_event.is_set():
                try:
                    pcm_chunk = await asyncio.to_thread(audio_q.get, True, 0.1)
                except queue.Empty:
                    continue

                if dropped:
                    print(f"\n[Mic Warning] dropped {dropped} chunks (event loop too slow)")
                    dropped = 0

                if apm is not None:
                    cleaned = apm.process(pcm_chunk)
                elif hpf is not None:
                    cleaned = [hpf.process(pcm_chunk)]
                else:
                    cleaned = [pcm_chunk]

                for clean_chunk in cleaned:
                    playing = player is not None and player.is_playing()
                    if playing and not allow_barge_in:
                        # Send silence (not nothing) so the server VAD's timing stays continuous.
                        chunks_to_send = [bytes(len(clean_chunk))]
                    elif allow_barge_in:
                        # Still useful with AEC: covers the first second or two while the
                        # echo canceller converges, and learns the (now much smaller) residual echo.
                        chunks_to_send = gate.process(clean_chunk, playing)
                    else:
                        chunks_to_send = [clean_chunk]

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
                    if stop_event.is_set():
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
    current_response_id: str | None = None
    interrupted_response_id: str | None = None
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

            elif etype == "response.created":
                current_response_id = msg.get("response", {}).get("id") or current_response_id

            elif etype == "input_audio_buffer.speech_started":
                if allow_barge_in:
                    was_playing = player is not None and player.is_playing()
                    print("\n[VAD] Speech started" + (" (barge-in)" if was_playing else ""))
                    if player is not None:
                        player.clear()
                    # Audio for this response may still be in flight from the server; drop it.
                    interrupted_response_id = current_response_id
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
                rid = msg.get("response_id")
                if rid:
                    current_response_id = rid
                    if rid == interrupted_response_id:
                        continue  # stale audio from a response the caller interrupted
                b64_audio = msg.get("delta", "")
                if b64_audio and player is not None:
                    player.enqueue(base64.b64decode(b64_audio))

            elif etype == "response.function_call_arguments.done":
                call_id = msg.get("call_id", "")
                fn_name = msg.get("name", "")
                fn_args = msg.get("arguments", "{}")
                print(f"\n[Tool Call] {fn_name}({fn_args})")
                try:
                    output = execute_gp_tool(fn_name, fn_args)
                except Exception as exc:  # bad JSON from the model must not end the call
                    output = json.dumps({"error": f"Tool {fn_name} failed: {exc}"})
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
    parser.add_argument("--no-barge-in", action="store_true", help="Mute mic streaming while Emma is speaking")
    parser.add_argument("--no-apm", action="store_true", help="Disable WebRTC echo cancellation / noise suppression")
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

    apm = None
    if USE_WEBRTC_APM and not args.no_apm and not args.text_only:
        if WebRTCAudioProcessor is None:
            print("[Audio] WebRTC APM unavailable (pip install livekit); using fallback filters.")
        else:
            apm = WebRTCAudioProcessor(
                sample_rate=SAMPLE_RATE,
                out_chunk_samples=CHUNK_SAMPLES,
                echo_cancellation=player is not None,
                noise_suppression=APM_NOISE_SUPPRESSION,
                auto_gain_control=APM_AUTO_GAIN,
            )
            if player is not None:
                player.on_output = lambda block: apm.add_reference(block, player.sample_rate)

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
                            apm=apm,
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
