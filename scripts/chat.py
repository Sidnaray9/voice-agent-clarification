"""Talk to the restaurant agent in the terminal.

Text mode (needs Ollama running locally with the model from config.yaml):
    python scripts/chat.py

Voice mode: type a path to a .wav/.mp3/.webm recording instead of text and
the agent transcribes it with Whisper, passing word confidences to the
dialogue manager. Add --speak to hear replies (gTTS, needs internet).
    python scripts/chat.py --voice --speak
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_agent.agent import RestaurantAgent  # noqa: E402
from voice_agent.llm import OllamaChat  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--voice", action="store_true", help="accept audio file paths as input")
    ap.add_argument("--speak", action="store_true", help="read replies aloud with gTTS")
    ap.add_argument("--trace", action="store_true", help="print the dialogue-manager trace")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    llm = OllamaChat(cfg["llm"]["model"], cfg["llm"]["url"], cfg["llm"]["temperature"])
    agent = RestaurantAgent(llm=llm)
    whisper_model = None
    if args.voice:
        from voice_agent import asr
        whisper_model = asr.load_model(cfg["asr"]["whisper_size"])

    print("Ask for a restaurant (empty line to quit).")
    while True:
        text = input("you> ").strip()
        if not text:
            break
        word_conf = None
        if whisper_model is not None and os.path.isfile(text):
            text, word_conf = asr.transcribe(whisper_model, text)
            print(f"(heard) {text}")
        out = agent.turn(text, word_conf)
        print("agent>", out["reply"])
        if args.trace:
            print(out["trace"][0])
        if args.speak:
            from voice_agent.tts import synthesise
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                f.write(synthesise(out["reply"]))
            os.system(f"afplay '{f.name}' 2>/dev/null || mpg123 -q '{f.name}'")


if __name__ == "__main__":
    main()
