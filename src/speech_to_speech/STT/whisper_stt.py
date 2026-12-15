import asyncio
import os
import re

import numpy as np
from faster_whisper import WhisperModel

# Keep the prompt generic. A specific value (like a real postcode) biases Whisper towards
# writing that exact value, and on noisy audio Whisper often "transcribes" the prompt itself.
DEFAULT_GP_PROMPT = (
    "Phone call to a GP surgery reception. Appointment, same-day urgent, nurse, "
    "blood test, prescription, date of birth, postcode."
)

MAX_GAIN = 4.0       # ~ +12 dB; more than this mostly amplifies room noise
TARGET_PEAK = 0.5
MIN_PEAK = 0.003     # below this the clip is effectively silence

# Classic Whisper outputs on noise/silence. Only dropped when the segment also looks unreliable,
# because a caller can genuinely say "thank you" or "bye".
_HALLUCINATIONS = {
    "thank you", "thanks", "thank you very much", "thanks for watching",
    "thank you for watching", "please subscribe", "you", "bye", "bye bye",
    "subtitles by the amara org community", "so", "okay", "oh",
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


class WhisperSTT:
    def __init__(
        self,
        model_size: str = os.getenv("WHISPER_MODEL", "tiny.en"),  # base.en is far more noise-robust
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        beam_size: int = 3,
        initial_prompt: str | None = DEFAULT_GP_PROMPT,
    ) -> None:
        self.initial_prompt = initial_prompt
        self.beam_size = beam_size
        print(f"[STT] Loading faster-whisper '{model_size}' on {device} ({compute_type})...")
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
        print("[STT] Model ready.")

    def _transcribe_sync(
        self,
        pcm16_bytes: bytes,
        language: str | None = "en",
        initial_prompt: str | None = None,
    ) -> str:
        if not pcm16_bytes:
            return ""
        audio = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size < 16000 * 0.2:  # under 200 ms: nothing useful to transcribe
            return ""

        audio = audio - float(np.mean(audio))  # remove DC offset
        peak = float(np.max(np.abs(audio)))
        if peak < MIN_PEAK:
            return ""
        if peak < TARGET_PEAK:
            audio = audio * min(TARGET_PEAK / peak, MAX_GAIN)

        duration = audio.size / 16000
        prompt = initial_prompt if initial_prompt is not None else self.initial_prompt
        prompt_norm = _norm(prompt or "")

        segments, _ = self.model.transcribe(
            audio,
            language=language,
            beam_size=self.beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )

        text_parts = []
        for seg in segments:
            text = seg.text.strip()
            norm = _norm(text)
            if not norm:
                continue
            # Whisper's own "no speech" rule: high no-speech prob AND low confidence.
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                continue
            if seg.compression_ratio > 2.4 or seg.avg_logprob < -1.2:
                continue  # repetition loops / very low confidence
            if len(norm) > 8 and norm in prompt_norm:
                continue  # parroting the prompt
            if norm in _HALLUCINATIONS and (
                seg.no_speech_prob > 0.2 or seg.avg_logprob < -0.6 or duration < 0.8
            ):
                continue
            text_parts.append(text)
        return " ".join(text_parts).strip()

    async def transcribe(
        self,
        pcm16_bytes: bytes,
        language: str | None = "en",
        initial_prompt: str | None = None,
    ) -> str:
        return await asyncio.to_thread(
            self._transcribe_sync,
            pcm16_bytes,
            language,
            initial_prompt,
        )
