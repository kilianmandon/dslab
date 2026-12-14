"""Gated retrieval: embedding candidates, reranker relevance scores, threshold.

    candidates = top `n_candidates` entries by cosine similarity (Qwen3-Embedding-8B, query with
                 a retrieval instruction, entries as plain documents)
    scores     = Qwen3-Reranker-8B relevance of every candidate to the query
    result     = candidates with score >= threshold, best first, at most `per_query`

A subpart may get no entry at all: better nothing than an unrelated note.

Every embedding and reranker score is cached on disk (keyed by model and text hashes), so
re-running an evaluation costs no API calls. The SwissAI endpoint allows 15 requests/min per
model; calls are paced per model and 429 responses retried.
"""
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "out" / "cheatsheet_mining" / "cache"
BASE_URL = "https://api.swissai.svc.cscs.ch/v1"
EMBED_MODEL = "RCP-AIaaS/Qwen/Qwen3-Embedding-8B"
RERANK_MODEL = "RCP-AIaaS/Qwen/Qwen3-Reranker-8B"
QUERY_INSTRUCTION = ("Instruct: Given a question from a German university chemistry exam, retrieve reference notes "
                     "(facts, reactions, formulas, procedures) that help to solve it\nQuery: ")
DEFAULT_THRESHOLD = 0.3
EMBED_BATCH = 32
MIN_INTERVAL = 60 / 13          # seconds between calls to the same model (limit: 15/min)

# The API's 15 requests/min are shared by all models. When a solver runs, its StreamingClient's
# RateLimiter is registered here, so retrieval calls draw from the same budget instead of adding to it.
_SHARED_LIMITER = None


def use_rate_limiter(limiter):
    """Send all retrieval requests through this RateLimiter (acquire/release/block_for)."""
    global _SHARED_LIMITER
    _SHARED_LIMITER = limiter


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Cache:
    """Append-only JSONL cache: {"k": key, "v": value} per line."""

    def __init__(self, path, vectors=False):
        """vectors: values are embeddings, kept in memory as float32 arrays (a 4096-dim vector is
        16 KB instead of ~130 KB as a list of Python floats)."""
        self.path, self.lock, self.data, self.vectors = Path(path), threading.Lock(), {}, vectors
        if self.path.exists():
            for line in self.path.open(encoding="utf-8"):
                try:
                    row = json.loads(line)
                    self.data[row["k"]] = self._value(row["v"])
                except (json.JSONDecodeError, KeyError):
                    continue

    def _value(self, v):
        return np.asarray(v, dtype=np.float32) if self.vectors else v

    def get(self, key):
        return self.data.get(key)

    def put_many(self, items):
        import fcntl
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                fcntl.flock(f, fcntl.LOCK_EX)    # several solver processes may append at the same time
                try:
                    for key, value in items:
                        self.data[key] = self._value(value)
                        f.write(json.dumps({"k": key, "v": value.tolist() if isinstance(value, np.ndarray) else value}) + "\n")
                    f.flush()
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)


class Retriever:
    def __init__(self, cache_dir=CACHE_DIR, api_key=None):
        if api_key is None:
            from dotenv import load_dotenv
            load_dotenv(HERE / ".env")
            api_key = os.environ.get("SWISSAI_RESEARCH_API_KEY")
        if not api_key:
            raise ValueError("Set SWISSAI_RESEARCH_API_KEY in the environment or llm-exam-solving/.env")
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.emb_cache = _Cache(Path(cache_dir) / "embeddings.jsonl", vectors=True)
        self.rr_cache = _Cache(Path(cache_dir) / "rerank.jsonl")
        self.pace_lock, self.last_call = threading.Lock(), {}
        self.calls = {"embeddings": 0, "rerank": 0}

    # -- HTTP with pacing and retries
    def _post(self, path, body, model):
        # The rate limit is shared with the solver, so 429s can last minutes while a run is busy:
        # back off exponentially (20 s .. 240 s, about 40 min in total) before giving up.
        for attempt in range(16):
            with self.pace_lock:
                wait = self.last_call.get(model, 0) + MIN_INTERVAL - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self.last_call[model] = time.monotonic()
            limiter = _SHARED_LIMITER
            if limiter is not None:
                limiter.acquire()
            try:
                req = urllib.request.Request(BASE_URL + path, json.dumps(body).encode(), self.headers)
                with urllib.request.urlopen(req, timeout=180) as r:
                    self.calls[path.strip("/")] += 1
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504):
                    raise
                retry = e.headers.get("Retry-After")
                backoff = min(240, 20 * 2 ** min(attempt, 4))
                wait = max(float(retry) if retry and retry.isdigit() else 0, backoff)
                with self.pace_lock:
                    self.last_call[model] = time.monotonic() + wait
                if limiter is not None and e.code == 429:
                    limiter.block_for(min(wait, 60))     # the whole budget is exhausted, not only this model's
            except (urllib.error.URLError, TimeoutError):
                time.sleep(min(240, 20 * 2 ** min(attempt, 4)))
            finally:
                if limiter is not None:
                    limiter.release()
        raise RuntimeError(f"{path}: still failing after retries")

    # -- embeddings
    def embed(self, texts, query=False):
        texts = [(QUERY_INSTRUCTION + t) if query else t for t in texts]
        keys = [f"{EMBED_MODEL}:{_sha(t)}" for t in texts]
        missing = sorted({(k, t) for k, t in zip(keys, texts) if self.emb_cache.get(k) is None})
        for i in range(0, len(missing), EMBED_BATCH):
            batch = missing[i:i + EMBED_BATCH]
            data = self._post("/embeddings", {"model": EMBED_MODEL, "input": [t for _, t in batch]}, EMBED_MODEL)["data"]
            vectors = [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]
            self.emb_cache.put_many([(k, v) for (k, _), v in zip(batch, vectors)])
        m = np.array([self.emb_cache.get(k) for k in keys], dtype=np.float32)
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)

    # -- reranker
    def rerank(self, query, docs):
        keys = [f"{RERANK_MODEL}:{_sha(query)}:{_sha(d)}" for d in docs]
        todo = [i for i, k in enumerate(keys) if self.rr_cache.get(k) is None]
        if todo:
            res = self._post("/rerank", {"model": RERANK_MODEL, "query": query, "documents": [docs[i] for i in todo]},
                             RERANK_MODEL)["results"]
            self.rr_cache.put_many([(keys[todo[r["index"]]], r["relevance_score"]) for r in res])
        return [self.rr_cache.get(k) for k in keys]

    # -- retrieval
    def candidates(self, query, docs, n_candidates=6):
        """[(cosine, doc index)] best first."""
        if not docs:
            return []
        sims = self.embed(docs) @ self.embed([query], query=True)[0]
        order = np.argsort(-sims)[:n_candidates]
        return [(float(sims[i]), int(i)) for i in order]

    def retrieve(self, query, docs, n_candidates=6, threshold=DEFAULT_THRESHOLD, per_query=2):
        """[(rerank score, doc index)] of the gated top entries for one query."""
        cand = self.candidates(query, docs, n_candidates)
        if not cand:
            return []
        scores = self.rerank(query, [docs[i] for _, i in cand])
        kept = sorted(((s, i) for s, (_, i) in zip(scores, cand) if s >= threshold), reverse=True)
        return kept[:per_query]
