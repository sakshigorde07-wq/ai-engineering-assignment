"""Text embeddings for routing.

Two backends behind one interface:
  - OpenAI-compatible embeddings when an API key is set OR the base URL is a
    local server (Ollama etc.) — semantic matching
  - a pure-Python TF-IDF fallback (always available, zero deps)

Profile/post vectors are cached in the DB for the semantic backend (stable
across requests). TF-IDF vectors depend on the corpus IDF and are recomputed
per routing pass — see routing.py.

Determinism note: hashing uses blake2b, NOT Python's hash(), which is
salted per process and would make scores non-reproducible.
"""
from __future__ import annotations

import hashlib
import math
import threading
import unicodedata
from collections import Counter

import httpx

from .config import settings

_DIM = 512  # hashed bag-of-words dimension for the TF-IDF fallback

# Common English stopwords — without these, every pair of English texts
# shares enough tokens to produce a misleadingly high cosine similarity.
_STOPWORDS = frozenset("""
a an the and or but if then else when at by for with about against between
into through during before after above below to from up down in out on off
over under again further once here there all any both each few more most
other some such no nor not only own same so than too very can will just
don should now is are was were be been being have has had having do does did
doing would could ought i you he she it we they them his her its our their
this that these those am as of""".split())

# Token = run of letters (L*), marks (M* — combining vowel signs etc.), and
# numbers (N*). Anything else (punctuation, whitespace, symbols) splits.
# Unlike \w this keeps Devanagari/CJK/etc. words intact: "दिवाली" is one
# token, not five.
def _tokens(text: str) -> list[str]:
    toks: list[str] = []
    cur: list[str] = []
    for ch in text.lower():
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N"):
            cur.append(ch)
        else:
            if cur:
                toks.append("".join(cur))
                cur = []
    if cur:
        toks.append("".join(cur))
    return [t for t in toks if t not in _STOPWORDS]


def _stable_hash(token: str) -> int:
    """Process-independent hash → deterministic vectors across restarts."""
    return int.from_bytes(
        hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(),
        "little")


def _idf(vocab_docs: list[list[str]]) -> dict[str, float]:
    df: Counter = Counter()
    for doc in vocab_docs:
        df.update(set(doc))
    n = max(len(vocab_docs), 1)
    return {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}


class TfIdfEmbedder:
    """Corpus-dependent TF-IDF. `fit` must be called with the current
    corpus (agent profiles + the post) before embedding."""

    def __init__(self):
        self.idf: dict[str, float] = {}
        self.vocab_size = 1
        self._lock = threading.Lock()

    def fit(self, docs: list[str]) -> None:
        tokenized = [_tokens(d) for d in docs]
        self.idf = _idf(tokenized)
        self.vocab_size = max(len(self.idf), 1)

    def embed(self, text: str) -> list[float]:
        counts = Counter(_tokens(text))
        vec = [0.0] * _DIM
        for t, c in counts.items():
            idf = self.idf.get(t, math.log((self.vocab_size + 1) / 1) + 1.0)
            vec[_stable_hash(t) % _DIM] += (1 + math.log(c)) * idf
        n = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / n for x in vec]


class OpenAIEmbedder:
    def __init__(self):
        self.base = settings.openai_base_url.rstrip("/")
        self.key = settings.openai_api_key
        self.model = settings.embedding_model
        self._local = any(h in self.base for h in
                          ("localhost", "127.0.0.1", "0.0.0.0"))

    @property
    def available(self) -> bool:
        # A key OR a local endpoint (Ollama needs no key).
        return bool(self.key) or self._local

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        return h

    def embed(self, text: str) -> list[float]:
        r = httpx.post(f"{self.base}/embeddings",
                       json={"model": self.model, "input": text},
                       headers=self._headers(), timeout=30)
        r.raise_for_status()
        return r.json()["data"][0]["embedding"]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        r = httpx.post(f"{self.base}/embeddings",
                       json={"model": self.model, "input": texts},
                       headers=self._headers(), timeout=60)
        r.raise_for_status()
        return [d["embedding"] for d in r.json()["data"]]


_embedder = None


def get_embedder():
    """Returns (embedder, kind). kind is 'openai' or 'tfidf'."""
    global _embedder
    if _embedder is None:
        oe = OpenAIEmbedder()
        _embedder = oe if oe.available else TfIdfEmbedder()
    return _embedder, ("openai" if isinstance(_embedder, OpenAIEmbedder)
                       else "tfidf")


def embed_text(text: str) -> list[float]:
    emb, _ = get_embedder()
    if isinstance(emb, TfIdfEmbedder) and not emb.idf:
        emb.fit([text])  # cold start: IDF over the single doc
    return emb.embed(text)


def refit_tfidf(docs: list[str]) -> None:
    emb, kind = get_embedder()
    if kind == "tfidf" and docs:
        emb.fit(docs)


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0
