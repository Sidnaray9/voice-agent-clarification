"""Speech recognition with OpenAI Whisper, plus word-level confidence.

`transcribe` returns the text and a {word: probability} map built from
Whisper's word timestamps. The map can be passed straight to
`DialogueManager.handle(text, word_confidence=...)`, so a slot value that
Whisper was unsure about is clarified instead of being used silently.
"""

from __future__ import annotations

import re
from typing import Dict, Tuple


def load_model(size: str = "small", device: str | None = None):
    import torch
    import whisper

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return whisper.load_model(size, device=device)


def transcribe(model, audio_path: str, language: str = "en") -> Tuple[str, Dict[str, float]]:
    import torch

    result = model.transcribe(audio_path, language=language, temperature=0,
                              word_timestamps=True, fp16=torch.cuda.is_available())
    word_conf: Dict[str, float] = {}
    for segment in result.get("segments", []):
        for w in segment.get("words", []):
            word = re.sub(r"[^a-z0-9']", "", w["word"].lower())
            if word:
                # Keep the lowest probability if a word appears more than once.
                word_conf[word] = min(word_conf.get(word, 1.0), float(w["probability"]))
    return result["text"].strip(), word_conf
