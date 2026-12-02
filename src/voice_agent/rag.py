"""Open-domain spoken QA: a TF-IDF passage retriever and a RAG prompt.

The TF-IDF retriever is deliberately light so it fits in Colab RAM with
50,000 Wikipedia intro passages. Its weakness is lexical matching ("capital
of France" can retrieve a venture-capital firm), which is why a dense
retriever is the first planned upgrade.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "been", "do", "does",
    "did", "to", "of", "in", "on", "for", "with", "and", "or", "but", "if", "that",
    "this", "what", "which", "who", "when", "where", "why", "how", "tell", "me",
    "about", "it", "you", "your", "my",
}


class TfidfRetriever:
    def __init__(self, max_passages: int = 50_000):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.max_passages = max_passages
        self.passages: List[dict] = []
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                          max_features=120_000)
        self.matrix = None

    def index_jsonl(self, path: str | Path) -> "TfidfRetriever":
        with open(path, encoding="utf-8") as f:
            for line in f:
                if len(self.passages) >= self.max_passages:
                    break
                row = json.loads(line)
                text = row.get("text") or row.get("contents") or ""
                if text:
                    self.passages.append({"title": row.get("title", ""), "text": text})
        return self.index(self.passages)

    def index(self, passages: Sequence[dict]) -> "TfidfRetriever":
        self.passages = list(passages)
        self.matrix = self.vectorizer.fit_transform(
            f"{p['title']}. {p['text']}" for p in self.passages)
        return self

    def search(self, query: str, k: int = 5) -> List[dict]:
        if self.matrix is None:
            raise RuntimeError("Call index() or index_jsonl() first.")
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        top = scores.argsort()[::-1][:k]
        return [dict(self.passages[i], score=float(scores[i])) for i in top]


def keywords(text: str, limit: int = 12) -> List[str]:
    out: List[str] = []
    for tok in re.findall(r"[a-z0-9][a-z0-9'\-]*", text.lower()):
        if tok not in STOP_WORDS and len(tok) > 2 and tok not in out:
            out.append(tok)
    return out[:limit]


def retrieval_query(history: Sequence[Tuple[str, str]], query: str, turns: int = 6) -> str:
    """Current query plus recent user turns and keywords, for multi-turn follow-ups."""
    recent_user = [u for role, u in history[-turns:] if role == "user"][-3:]
    parts = [query]
    if recent_user:
        parts.append(" ".join(recent_user))
    kws = keywords(query)
    if kws:
        parts.append(" ".join(kws))
    return " | ".join(parts)[:1200]


def rag_messages(history: Sequence[Tuple[str, str]], query: str,
                 passages: Optional[Sequence[dict]] = None, max_chars: int = 900) -> List[dict]:
    messages = [{"role": "system", "content": (
        "You are a spoken question-answering assistant. Answer from the CONTEXT when it is "
        "relevant. If the CONTEXT does not support an answer, say you don't know. Keep "
        "answers short because they are read aloud.")}]
    messages += [{"role": role, "content": text} for role, text in history]
    context = ""
    if passages:
        context = "CONTEXT:\n" + "\n\n".join(
            f"[{i}] {p['title']}: {re.sub(r'\s+', ' ', p['text'])[:max_chars]}"
            for i, p in enumerate(passages, 1)) + "\n\n"
    messages.append({"role": "user", "content": f"{context}Question: {query}"})
    return messages
