import asyncio
import os
import shutil


class PiperTTS:
    def __init__(self) -> None:
        self.voice_path = os.getenv("PIPER_VOICE_PATH", "")
        self.piper_bin = shutil.which("piper")

    def _synthesize_sync(self, text: str) -> bytes:
        if not text or not self.voice_path or not self.piper_bin:
            return b""
        import subprocess

        proc = subprocess.run(
            [self.piper_bin, "--model", self.voice_path, "--output_raw"],
            input=text.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return proc.stdout if proc.returncode == 0 else b""

    async def synthesize(self, text: str) -> bytes:
        return await asyncio.to_thread(self._synthesize_sync, text)