"""Minimal client for a local LLM served by Ollama (https://ollama.com)."""

from __future__ import annotations

import json
from typing import List

import requests


class OllamaChat:
    def __init__(self, model: str, url: str = "http://localhost:11434/api/chat",
                 temperature: float = 0.2, timeout: int = 180):
        self.model, self.url = model, url
        self.temperature, self.timeout = temperature, timeout

    def __call__(self, messages: List[dict], json_mode: bool = True) -> str:
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": self.temperature}}
        if json_mode:
            payload["format"] = "json"
        resp = requests.post(self.url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def parse_json_reply(raw: str) -> dict:
    """Parse the model's JSON reply, tolerating surrounding text."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            return json.loads(raw[start:end + 1])
        raise
