"""Small Groq client for evaluation tooling: throttled, retried, cached, never prints secrets.

- Throttle: at most one request every MIN_INTERVAL_S seconds (default 3 s).
- Retry: HTTP 429 and 5xx (and transport errors) are retried, honoring Retry-After when present.
  After MAX_ATTEMPTS failed attempts, GroqAbort is raised and the caller must stop the run.
  Other 4xx responses are not retried and also raise GroqAbort.
- Cache: on-disk JSON per request, keyed by sha256(model + messages + temperature).
  Only successful responses are cached. The cache directory is git-ignored.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://api.groq.com/openai/v1"
MIN_INTERVAL_S = 3.0
MAX_ATTEMPTS = 3
MAX_RETRY_AFTER_S = 120.0   # default cap: a Retry-After above this aborts unless --max-retry-wait allows it
MAX_LONG_WAITS = 3          # at most this many waits above the default cap in a whole run
CACHE_DIR = Path(__file__).resolve().parent / ".llm_cache"


class GroqAbort(RuntimeError):
    """Raised when a request cannot be completed; the evaluation run must stop."""


def _api_key():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise GroqAbort("GROQ_API_KEY is not set in the environment or backend/.env")
    return key


class GroqClient:
    def __init__(self, model, cache_dir=CACHE_DIR, min_interval_s=MIN_INTERVAL_S,
                 max_retry_wait_s=MAX_RETRY_AFTER_S):
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.min_interval_s = min_interval_s
        self.max_retry_wait_s = max_retry_wait_s
        self._last_request = 0.0
        self.http_calls = 0      # requests actually sent (including failed attempts)
        self.cache_hits = 0
        self.tokens_used = 0     # sum of usage.total_tokens over successful responses this run
        self.long_waits = []     # waits above MAX_RETRY_AFTER_S that were honored
        self._log_headers_next_success = False
        self._http = httpx.Client(
            base_url=BASE_URL,
            headers={"Authorization": f"Bearer {_api_key()}"},
            timeout=60.0,
        )

    @staticmethod
    def _log_rate_limit(resp, label):
        headers = {k: v for k, v in resp.headers.items() if k.lower().startswith("x-ratelimit-")}
        print(f"[groq] {label} HTTP {resp.status_code} rate-limit headers: {headers}",
              file=sys.stderr, flush=True)

    def _throttle(self):
        wait = self.min_interval_s - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def cache_key(self, messages, temperature):
        payload = json.dumps(
            {"model": self.model, "messages": messages, "temperature": temperature},
            sort_keys=True, ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def chat(self, messages, temperature=0.0):
        """Return (text, cache_key, from_cache). Raises GroqAbort on unrecoverable failure."""
        key = self.cache_key(messages, temperature)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["text"], key, True

        body = {"model": self.model, "messages": messages, "temperature": temperature}
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._throttle()
            self.http_calls += 1
            try:
                resp = self._http.post("/chat/completions", json=body)
            except httpx.TransportError as exc:
                if attempt == MAX_ATTEMPTS:
                    raise GroqAbort(f"transport error after {attempt} attempts: {type(exc).__name__}")
                time.sleep(2 ** attempt * 2)
                continue

            if resp.status_code == 200:
                payload = resp.json()
                text = payload["choices"][0]["message"]["content"]
                self.tokens_used += (payload.get("usage") or {}).get("total_tokens", 0)
                if self._log_headers_next_success:
                    self._log_rate_limit(resp, "after wait:")
                    print(f"[groq] cumulative total_tokens this run: {self.tokens_used}",
                          file=sys.stderr, flush=True)
                    self._log_headers_next_success = False
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps({"model": self.model, "key": key, "text": text}, ensure_ascii=False),
                    encoding="utf-8",
                )
                return text, key, False

            retryable = resp.status_code == 429 or resp.status_code >= 500
            if not retryable:
                raise GroqAbort(f"HTTP {resp.status_code} (not retryable): {resp.text[:200]}")
            if attempt == MAX_ATTEMPTS:
                raise GroqAbort(f"HTTP {resp.status_code} after {attempt} attempts; stopping run")
            retry_after = resp.headers.get("retry-after")
            try:
                delay = float(retry_after) if retry_after else 2 ** attempt * 3
            except ValueError:
                delay = 2 ** attempt * 3
            if delay > self.max_retry_wait_s:
                raise GroqAbort(f"HTTP {resp.status_code}, Retry-After {delay:.0f}s exceeds "
                                f"--max-retry-wait {self.max_retry_wait_s:.0f}s; stopping run")
            if delay > MAX_RETRY_AFTER_S:
                if len(self.long_waits) >= MAX_LONG_WAITS:
                    raise GroqAbort(f"a {MAX_LONG_WAITS + 1}th long wait ({delay:.0f}s) is needed; "
                                    f"stopping run (limit {MAX_LONG_WAITS} long waits)")
                self.long_waits.append(delay)
            self._log_rate_limit(resp, "before wait:")
            print(f"[groq] wait #{len(self.long_waits) if delay > MAX_RETRY_AFTER_S else '-'}: "
                  f"HTTP {resp.status_code} on attempt {attempt}; sleeping {delay:.0f}s",
                  file=sys.stderr, flush=True)
            time.sleep(delay)
            self._log_headers_next_success = True
        raise GroqAbort("unreachable")

    def list_models(self):
        """GET /models (read-only). Not an LLM call; still throttled."""
        self._throttle()
        self.http_calls += 1
        resp = self._http.get("/models")
        if resp.status_code != 200:
            raise GroqAbort(f"GET /models failed: HTTP {resp.status_code}")
        return resp.json()["data"]

    def close(self):
        self._http.close()
