from collections import deque
import numpy as np


class FrameVAD:
    """RMS energy VAD with pre-roll ring buffer for 16 kHz mono PCM16 chunks."""

    def __init__(
        self,
        sample_rate: int = 16000,
        rms_threshold: float = 300.0,
        speech_pad_chunks: int = 4,          # ~160 ms sustained speech to trigger
        silence_chunks_to_stop: int = 45,   # ~480 ms silence to stop
        max_speech_chunks: int = 300,       # ~5.7 s max utterance
        pre_roll_chunks: int = 12,          # ~320 ms audio kept before trigger
        barge_multiplier: float = 2.0,      # minimum threshold boost while bot talks
        echo_ratio: float = 1.6,            # user must be this much louder than the echo
        barge_window: int = 12,             # barge-in needs barge_hits loud chunks
        barge_hits: int = 9,                #   out of the last barge_window
        calibration_chunks: int = 15,       # ~480 ms to measure echo, no barge-in
        echo_tail_chunks: int = 10,         # ~320 ms guard after playback ends
    ) -> None:
        self.barge_multiplier = barge_multiplier
        self.echo_ratio = echo_ratio
        self.barge_hits = barge_hits
        self.calibration_chunks = calibration_chunks
        self.echo_tail_chunks = echo_tail_chunks
        self._bot_speaking = False
        self._tail = 0
        self._calibration_left = 0
        self._echo_level = 0.0
        self._recent: deque[bool] = deque(maxlen=barge_window)
        self.sample_rate = sample_rate
        self.rms_threshold = rms_threshold
        self.speech_pad_chunks = speech_pad_chunks
        self.silence_chunks_to_stop = silence_chunks_to_stop
        self.max_speech_chunks = max_speech_chunks

        self._speaking = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._pre_roll: deque[bytes] = deque(maxlen=max(pre_roll_chunks, barge_window + 4))
        self._buffer: list[bytes] = []

    def set_bot_speaking(self, speaking: bool) -> None:
        """Call when audio actually starts and stops playing on the speaker."""
        if speaking == self._bot_speaking:
            return
        self._bot_speaking = speaking
        if speaking:
            self._tail = 0
            self._echo_level = 0.0
            self._calibration_left = self.calibration_chunks
            if not self._speaking:  # don't cut off a user who is mid-sentence
                self.reset()
        else:
            self._tail = self.echo_tail_chunks

    def process_chunk(self, pcm16_bytes: bytes) -> tuple[str | None, bytes | None]:
        samples = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return None, None

        rms = float(np.sqrt(np.mean(samples * samples)))
        is_speech = rms >= self.rms_threshold

        guarded = self._bot_speaking or self._tail > 0
        if not self._bot_speaking and self._tail > 0:
            self._tail -= 1

        if not self._speaking:
            self._pre_roll.append(pcm16_bytes)
            if guarded:
                return self._check_barge_in(rms), None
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

    def _check_barge_in(self, rms: float) -> str | None:
        if self._calibration_left > 0:
            self._calibration_left -= 1
            self._echo_level = max(self._echo_level, rms)
            return None

        threshold = max(
            self.rms_threshold * self.barge_multiplier,
            self._echo_level * self.echo_ratio,
        )
        loud = rms >= threshold
        self._recent.append(loud)
        if not loud:
            self._echo_level = max(rms, self._echo_level * 0.995)

        if sum(self._recent) < self.barge_hits:
            return None

        self._speaking = True
        self._silence_frames = 0
        self._buffer = list(self._pre_roll)
        self._pre_roll.clear()
        self._recent.clear()
        return "speech_started"

    def reset(self) -> None:
        self._recent.clear()
        self._speaking = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._pre_roll.clear()
        self._buffer.clear()