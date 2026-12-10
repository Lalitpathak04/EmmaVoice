from collections import deque
import numpy as np
import torch
from silero_vad import load_silero_vad

SILERO_WINDOW_SAMPLES = 512  # Required at 16 kHz (32 ms per chunk)
SILERO_WINDOW_BYTES = SILERO_WINDOW_SAMPLES * 2  # int16 = 2 bytes/sample


class SileroFrameVAD:
    """Streaming Silero VAD wrapper operating on 16 kHz mono PCM16 audio."""

    def __init__(
        self,
        sample_rate: int = 16000,
        speech_threshold: float = 0.45,       # Lowered slightly from 0.5 for calm/natural speech
        silence_threshold: float = 0.25,      # Below this counts as silence during an utterance
        min_speech_chunks: int = 4,           # ~128 ms of speech before emitting speech_started
        silence_chunks_to_stop: int = 45,     # ~1440 ms (~1.44s) silence before ending turn
        max_speech_chunks: int = 300,         # ~9.6s max utterance cap
        pre_roll_chunks: int = 12,            # ~384 ms audio kept before speech_started
        use_onnx: bool = True,
    ) -> None:
        if sample_rate != 16000:
            raise ValueError("SileroFrameVAD currently expects sample_rate=16000")

        self.sample_rate = sample_rate
        self.speech_threshold = speech_threshold
        self.silence_threshold = silence_threshold
        self.min_speech_chunks = min_speech_chunks
        self.silence_chunks_to_stop = silence_chunks_to_stop
        self.max_speech_chunks = max_speech_chunks

        self._model = load_silero_vad(onnx=use_onnx)
        self._remainder = bytearray()
        self._speaking = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._pre_roll: deque[bytes] = deque(maxlen=pre_roll_chunks)
        self._buffer: list[bytes] = []

    def _speech_prob(self, window_pcm16: bytes) -> float:
        samples = np.frombuffer(window_pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        tensor = torch.from_numpy(samples)
        with torch.no_grad():
            prob = self._model(tensor, self.sample_rate)
        return float(prob.item() if hasattr(prob, "item") else prob)

    def process_chunk(self, pcm16_bytes: bytes) -> tuple[str | None, bytes | None]:
        """
        Feed PCM16 bytes (ideally 1024 bytes = 512 samples at 16 kHz).
        Returns:
          ("speech_started", None)
          ("speech_stopped", full_utterance_pcm16)
          (None, None)
        """
        if not pcm16_bytes:
            return None, None

        self._remainder.extend(pcm16_bytes)
        last_event: str | None = None
        finished_utterance: bytes | None = None

        while len(self._remainder) >= SILERO_WINDOW_BYTES:
            chunk = bytes(self._remainder[:SILERO_WINDOW_BYTES])
            del self._remainder[:SILERO_WINDOW_BYTES]

            prob = self._speech_prob(chunk)

            if not self._speaking:
                self._pre_roll.append(chunk)
                if prob >= self.speech_threshold:
                    self._speech_frames += 1
                    if self._speech_frames >= self.min_speech_chunks:
                        self._speaking = True
                        self._silence_frames = 0
                        self._buffer = list(self._pre_roll)
                        self._pre_roll.clear()
                        last_event = "speech_started"
                else:
                    self._speech_frames = 0
            else:
                self._buffer.append(chunk)

                if len(self._buffer) >= self.max_speech_chunks:
                    finished_utterance = b"".join(self._buffer)
                    self._reset_turn_state()
                    last_event = "speech_stopped"
                    break

                if prob < self.silence_threshold:
                    self._silence_frames += 1
                    if self._silence_frames >= self.silence_chunks_to_stop:
                        finished_utterance = b"".join(self._buffer)
                        self._reset_turn_state()
                        last_event = "speech_stopped"
                        break
                else:
                    self._silence_frames = 0

        return last_event, finished_utterance

    def _reset_turn_state(self) -> None:
        self._speaking = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._pre_roll.clear()
        self._buffer.clear()

    def reset(self) -> None:
        self._reset_turn_state()
        self._remainder.clear()
        if hasattr(self._model, "reset_states"):
            self._model.reset_states()