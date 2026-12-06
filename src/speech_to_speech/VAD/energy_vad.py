from collections import deque
import numpy as np


class FrameVAD:
    """RMS energy VAD with pre-roll ring buffer for 16 kHz mono PCM16 chunks."""

    def __init__(
        self,
        sample_rate: int = 16000,
        rms_threshold: float = 450.0,
        speech_pad_chunks: int = 5,          # ~160 ms sustained speech to trigger
        silence_chunks_to_stop: int = 15,   # ~480 ms silence to stop
        max_speech_chunks: int = 180,       # ~5.7 s max utterance
        pre_roll_chunks: int = 10,          # ~320 ms audio kept before trigger
    ) -> None:
        self.sample_rate = sample_rate
        self.rms_threshold = rms_threshold
        self.speech_pad_chunks = speech_pad_chunks
        self.silence_chunks_to_stop = silence_chunks_to_stop
        self.max_speech_chunks = max_speech_chunks

        self._speaking = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._pre_roll: deque[bytes] = deque(maxlen=pre_roll_chunks)
        self._buffer: list[bytes] = []

    def process_chunk(self, pcm16_bytes: bytes) -> tuple[str | None, bytes | None]:
        samples = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return None, None

        rms = float(np.sqrt(np.mean(samples * samples)))
        is_speech = rms >= self.rms_threshold

        if not self._speaking:
            self._pre_roll.append(pcm16_bytes)
            if is_speech:
                self._speech_frames += 1
                if self._speech_frames >= self.speech_pad_chunks:
                    self._speaking = True
                    self._silence_frames = 0
                    # Include pre-roll so the first syllable isn't clipped
                    self._buffer = list(self._pre_roll)
                    self._pre_roll.clear()
                    return "speech_started", None
            else:
                self._speech_frames = 0
            return None, None

        self._buffer.append(pcm16_bytes)

        if len(self._buffer) >= self.max_speech_chunks:
            utterance = b"".join(self._buffer)
            self.reset()
            return "speech_stopped", utterance

        if is_speech:
            self._silence_frames = 0
        else:
            self._silence_frames += 1
            if self._silence_frames >= self.silence_chunks_to_stop:
                utterance = b"".join(self._buffer)
                self.reset()
                return "speech_stopped", utterance

        return None, None

    def reset(self) -> None:
        self._speaking = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._pre_roll.clear()
        self._buffer.clear()