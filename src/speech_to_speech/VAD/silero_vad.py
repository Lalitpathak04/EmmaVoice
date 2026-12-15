from collections import deque

import numpy as np
import torch
from silero_vad import load_silero_vad

SILERO_WINDOW_SAMPLES = 512  # Required at 16 kHz (32 ms per chunk)
SILERO_WINDOW_BYTES = SILERO_WINDOW_SAMPLES * 2  # int16 = 2 bytes/sample


class SileroFrameVAD:
    """Streaming Silero VAD wrapper operating on 16 kHz mono PCM16 audio.

    Noise handling compared with the plain version:
      * Speech must also be louder than the tracked background noise (SNR gate),
        so fans, traffic and keyboard clatter that Silero half-believes are speech
        don't open a turn.
      * Start needs N voiced frames out of a short window rather than N in a row,
        so a single noisy dip doesn't reset progress on real speech.
      * Frames in the "unsure" band count half towards ending the turn, so steady
        background noise can no longer hold a turn open until the max cap.
      * Trailing silence is trimmed before the audio goes to Whisper (long noisy
        tails are a major cause of hallucinated text).
      * Utterances with almost no voiced frames (coughs, clicks, bumps) come back
        as empty bytes so the server can ignore them.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        speech_threshold: float = 0.5,
        silence_threshold: float = 0.3,
        min_speech_chunks: int = 5,        # voiced frames needed ...
        start_window_chunks: int = 8,      # ... within this many frames (~256 ms)
        silence_chunks_to_stop: int = 45,  # ~1.44 s of silence ends the turn
        max_speech_chunks: int = 600,      # ~19 s cap (addresses/symptoms can run long)
        pre_roll_chunks: int = 12,         # ~384 ms kept before speech_started
        trailing_keep_chunks: int = 8,     # keep ~256 ms after the last voiced frame
        min_voiced_chunks: int = 6,        # < ~190 ms of real speech -> discard
        min_snr_db: float = 6.0,           # speech must be this much above the noise floor
        abs_min_rms: float = 0.003,        # ~ -50 dBFS; quieter than this is never speech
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
        self.trailing_keep_chunks = trailing_keep_chunks
        self.min_voiced_chunks = min_voiced_chunks
        self.abs_min_rms = abs_min_rms
        self._snr_factor = 10 ** (min_snr_db / 20)

        self._model = load_silero_vad(onnx=use_onnx)
        self._remainder = bytearray()
        self._pre_roll: deque[bytes] = deque(maxlen=pre_roll_chunks)
        self._start_votes: deque[bool] = deque(maxlen=start_window_chunks)
        self._noise_rms: float | None = None
        self._buffer: list[bytes] = []
        self._speaking = False
        self._silence_frames = 0.0
        self._voiced = 0
        self._last_voiced_idx = -1

    def _speech_prob(self, samples: np.ndarray) -> float:
        tensor = torch.from_numpy(samples)
        with torch.no_grad():
            prob = self._model(tensor, self.sample_rate)
        return float(prob.item() if hasattr(prob, "item") else prob)

    def _update_noise(self, rms: float) -> None:
        if rms < 1e-5:
            # Digital silence (e.g. the client muting the mic while the assistant talks)
            # says nothing about the room; don't let it drag the noise floor to zero.
            return
        if self._noise_rms is None:
            self._noise_rms = rms
        else:
            self._noise_rms = 0.95 * self._noise_rms + 0.05 * rms

    def process_chunk(self, pcm16_bytes: bytes) -> tuple[str | None, bytes | None]:
        """
        Feed PCM16 bytes (ideally 1024 bytes = 512 samples at 16 kHz).
        Returns:
          ("speech_started", None)
          ("speech_stopped", utterance_pcm16)   # b"" if it was too short to be speech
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

            samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(samples * samples)))
            prob = self._speech_prob(samples)

            if not self._speaking:
                self._pre_roll.append(chunk)
                loud_enough = rms >= self.abs_min_rms and (
                    self._noise_rms is None or rms >= self._noise_rms * self._snr_factor
                )
                is_speech = prob >= self.speech_threshold and loud_enough
                self._start_votes.append(is_speech)
                if prob < self.silence_threshold:
                    self._update_noise(rms)

                if sum(self._start_votes) >= self.min_speech_chunks:
                    self._speaking = True
                    self._silence_frames = 0.0
                    self._voiced = self.min_speech_chunks
                    self._buffer = list(self._pre_roll)
                    self._last_voiced_idx = len(self._buffer) - 1
                    self._pre_roll.clear()
                    self._start_votes.clear()
                    last_event = "speech_started"
                continue

            self._buffer.append(chunk)

            if prob >= self.speech_threshold:
                self._silence_frames = 0.0
                self._voiced += 1
                self._last_voiced_idx = len(self._buffer) - 1
            elif prob < self.silence_threshold:
                self._silence_frames += 1
            else:
                # Unsure band: likely a word ending or background noise. Keep the audio,
                # but let it count partly towards ending the turn.
                self._silence_frames += 0.5
                self._last_voiced_idx = len(self._buffer) - 1

            if (
                len(self._buffer) >= self.max_speech_chunks
                or self._silence_frames >= self.silence_chunks_to_stop
            ):
                finished_utterance = self._finish()
                last_event = "speech_stopped"
                break

        return last_event, finished_utterance

    def _finish(self) -> bytes:
        end = min(len(self._buffer), self._last_voiced_idx + 1 + self.trailing_keep_chunks)
        audio = b"".join(self._buffer[:end])
        if self._voiced < self.min_voiced_chunks:
            audio = b""
        self._reset_turn_state()
        return audio

    def _reset_turn_state(self) -> None:
        self._speaking = False
        self._silence_frames = 0.0
        self._voiced = 0
        self._last_voiced_idx = -1
        self._pre_roll.clear()
        self._start_votes.clear()
        self._buffer = []

    def reset(self) -> None:
        self._reset_turn_state()
        self._remainder.clear()
        self._noise_rms = None
        if hasattr(self._model, "reset_states"):
            self._model.reset_states()
