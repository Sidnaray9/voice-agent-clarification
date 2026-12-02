"""Text-to-speech with gTTS. Returns MP3 bytes."""

from __future__ import annotations

import re
from io import BytesIO


def synthesise(text: str, lang: str = "en", max_chars: int = 900) -> bytes:
    from gtts import gTTS

    text = re.sub(r"\s+", " ", str(text)).strip()
    if not text:
        raise ValueError("Nothing to say.")
    if len(text) > max_chars:  # spoken answers should be short anyway
        text = text[:max_chars].rsplit(" ", 1)[0] + "..."
    buf = BytesIO()
    gTTS(text=text, lang=lang).write_to_fp(buf)
    return buf.getvalue()
