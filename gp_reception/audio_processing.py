"""WebRTC Audio Processing Module (echo cancellation + noise suppression) for the client.

Uses LiveKit's Python bindings to libwebrtc's APM:  pip install livekit
No WebRTC transport or LiveKit server is needed; only the local audio DSP is used.

Data flow:
    speaker callback --add_reference()--> reference buffer (what Emma is saying)
    mic chunk -------process()----------> AEC removes Emma's voice, NS removes noise
"""

import threading

import numpy as np
from livekit import rtc


class _LinearResampler:
    """Small stateful linear resampler (good enough for an echo-cancel reference)."""

    def __init__(self, src_rate: int, dst_rate: int) -> None:
        self.step = src_rate / dst_rate
        self.pos = 1.0   # position in the [prev, *block] buffer of the next output sample
        self.prev = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.step == 1.0 or x.size == 0:
            return x
        buf = np.concatenate(([self.prev], x))
        n_avail = len(buf) - 1
        idx = np.arange(self.pos, n_avail, self.step)
        out = np.interp(idx, np.arange(len(buf)), buf)
        next_pos = idx[-1] + self.step if len(idx) else self.pos
        self.pos = next_pos - n_avail
        self.prev = float(buf[-1])
        return out


class WebRTCAudioProcessor:
    def __init__(
        self,
        sample_rate: int = 16000,
        out_chunk_samples: int = 512,
        echo_cancellation: bool = True,
        noise_suppression: bool = True,
        auto_gain_control: bool = False,
        high_pass_filter: bool = True,
        max_ref_ms: int = 500,
    ) -> None:
        if sample_rate % 100:
            raise ValueError("APM needs a sample rate divisible by 100 (10 ms frames)")
        self.sample_rate = sample_rate
        self.echo_cancellation = echo_cancellation
        self._frame = sample_rate // 100          # 10 ms; APM only accepts exactly 10 ms frames
        self._frame_bytes = self._frame * 2
        self._silent_frame = bytes(self._frame_bytes)
        self._out_chunk_bytes = out_chunk_samples * 2

        self._apm = rtc.AudioProcessingModule(
            echo_cancellation=echo_cancellation,
            noise_suppression=noise_suppression,
            high_pass_filter=high_pass_filter,
            auto_gain_control=auto_gain_control,
        )

        self._near = bytearray()
        self._out = bytearray()
        self._ref = bytearray()
        self._ref_lock = threading.Lock()
        self._max_ref_bytes = int(sample_rate * max_ref_ms / 1000) * 2
        self._resampler: _LinearResampler | None = None
        self._ref_rate: int | None = None

    def set_delay_ms(self, delay_ms: float) -> None:
        """Rough speaker-to-mic delay (output latency + input latency).

        AEC3 also estimates the delay itself, so this only needs to be in the right range.
        """
        if self.echo_cancellation:
            self._apm.set_stream_delay_ms(int(delay_ms))

    def add_reference(self, pcm16: bytes, sample_rate: int) -> None:
        """Feed exactly what goes to the speaker, silence included. Safe to call from the audio thread."""
        if not self.echo_cancellation or not pcm16:
            return
        if self._resampler is None or self._ref_rate != sample_rate:
            self._resampler = _LinearResampler(sample_rate, self.sample_rate)
            self._ref_rate = sample_rate
        x = np.frombuffer(pcm16[: len(pcm16) // 2 * 2], dtype=np.int16).astype(np.float32)
        y = self._resampler.process(x)
        data = np.clip(np.round(y), -32768, 32767).astype(np.int16).tobytes()
        with self._ref_lock:
            self._ref.extend(data)
            excess = len(self._ref) - self._max_ref_bytes
            if excess > 0:  # don't let the reference drift far ahead of the mic
                del self._ref[: excess + (excess % 2)]

    def _next_ref_frame(self) -> bytes:
        with self._ref_lock:
            if len(self._ref) >= self._frame_bytes:
                frame = bytes(self._ref[: self._frame_bytes])
                del self._ref[: self._frame_bytes]
                return frame
        return self._silent_frame

    def process(self, mic_pcm16: bytes) -> list[bytes]:
        """Clean a mic chunk. Returns zero or more chunks of `out_chunk_samples` each."""
        self._near.extend(mic_pcm16)
        while len(self._near) >= self._frame_bytes:
            near = bytearray(self._near[: self._frame_bytes])
            del self._near[: self._frame_bytes]
            if self.echo_cancellation:
                ref = rtc.AudioFrame(bytearray(self._next_ref_frame()), self.sample_rate, 1, self._frame)
                self._apm.process_reverse_stream(ref)
            frame = rtc.AudioFrame(near, self.sample_rate, 1, self._frame)
            self._apm.process_stream(frame)  # modified in place
            self._out.extend(bytes(frame.data))

        chunks = []
        while len(self._out) >= self._out_chunk_bytes:
            chunks.append(bytes(self._out[: self._out_chunk_bytes]))
            del self._out[: self._out_chunk_bytes]
        return chunks
