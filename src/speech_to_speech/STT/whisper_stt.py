import asyncio
import numpy as np
from faster_whisper import WhisperModel

DEFAULT_GP_PROMPT = (
    "NHS GP surgery reception, routine GP appointment, same-day urgent, "
    "nurse, blood test, date of birth, UK postcode SW1A 1AA."
)


class WhisperSTT:
    def __init__(
        self,
        model_size: str = "tiny.en",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        initial_prompt: str | None = DEFAULT_GP_PROMPT,
    ) -> None:
        self.initial_prompt = initial_prompt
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
        audio = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size == 0:
            return ""

        # Normalize quiet laptop mic input gently so Whisper hears consonants clearly
        peak = float(np.max(np.abs(audio)))
        if 0.01 < peak < 0.5:
            audio = audio * (0.5 / peak)

        prompt = initial_prompt if initial_prompt is not None else self.initial_prompt

        segments, _ = self.model.transcribe(
            audio,
            language=language,
            beam_size=1,
            best_of=1,
            vad_filter=False,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
        )
        text_parts = []
        for seg in segments:
            if seg.no_speech_prob < 0.6:
                text_parts.append(seg.text.strip())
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