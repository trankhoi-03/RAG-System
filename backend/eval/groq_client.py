"""Small Groq client for evaluation tooling: throttled, retried, cached, never prints secrets.

- Throttle: at most one request every MIN_INTERVAL_S seconds (default 3 s).
- Retry: HTTP 429 and 5xx (and transport errors) are retried, honoring Retry-After when present.
  If the rate-limit reset (x-ratelimit-reset-requests / -tokens) or Retry-After is longer than
  max_retry_wait_s, GroqAbort is raised immediately without sleeping. Waits above MAX_RETRY_AFTER_S
  count toward MAX_LONG_WAITS per run; a further one aborts. After MAX_ATTEMPTS failed attempts,
  GroqAbort is raised. Other 4xx responses are not retried and also raise GroqAbort.
- Cache: on-disk JSON per request, keyed by sha256(model + messages + temperature).
  Only successful responses are cached. The cache directory is git-ignored.
- Offline: with offline=True, a cache miss raises GroqAbort instead of calling the API.
- Rate-limit log: every response's x-ratelimit-* headers are appended to
  target/eval/ratelimit_log.jsonl (repo root, git-ignored).
"""
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://api.groq.com/openai/v1"
MIN_INTERVAL_S = 3.0
MAX_ATTEMPTS = 3
MAX_RETRY_AFTER_S = 120.0   # default cap: a wait above this counts as a "long wait"
MAX_LONG_WAITS = 3          # at most this many long waits (above MAX_RETRY_AFTER_S) in a whole run
CACHE_DIR = Path(__file__).resolve().parent / ".llm_cache"
RATELIMIT_LOG = Path(__file__).resolve().parents[2] / "target" / "eval" / "ratelimit_log.jsonl"

_DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_UNIT_S = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}


class GroqAbort(RuntimeError):
    """Raised when a request cannot be completed; the evaluation run must stop."""


def _api_key():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise GroqAbort("GROQ_API_KEY is not set in the environment or backend/.env")
    return key


def parse_duration_s(value):
    """Parse Groq duration headers such as '24h0m0s', '2m59.56s', '864ms'. Returns seconds or None."""
    if not value:
        return None
    parts = _DURATION_RE.findall(value)
    if not parts:
        return None
    return sum(float(num) * _UNIT_S[unit] for num, unit in parts)


class GroqClient:
    def __init__(self, model, cache_dir=CACHE_DIR, min_interval_s=MIN_INTERVAL_S,
                 max_retry_wait_s=MAX_RETRY_AFTER_S, offline=False):
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.min_interval_s = min_interval_s
        self.max_retry_wait_s = max_retry_wait_s
        self.offline = offline
        self._last_request = 0.0
        self.http_calls = 0      # requests actually sent (including failed attempts)
        self.cache_hits = 0
        self.tokens_used = 0     # sum of usage.total_tokens over successful responses this run
        self.long_waits = []     # waits above MAX_RETRY_AFTER_S that were honored
        self._http = None if offline else httpx.Client(
            base_url=BASE_URL,
            headers={"Authorization": f"Bearer {_api_key()}"},
            timeout=60.0,
        )

    def _log_ratelimit(self, resp, label, total_tokens=None):
        """Append every x-ratelimit-* header of a response to the JSONL log and print a short line."""
        headers = {k.lower(): v for k, v in resp.headers.items() if k.lower().startswith("x-ratelimit-")}
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": self.model,
            "status": resp.status_code,
            "label": label,
            "headers": headers,
        }
        if total_tokens is not None:
            record["total_tokens"] = total_tokens
        RATELIMIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with RATELIMIT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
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

    def is_cached(self, messages, temperature=0.0):
        return (self.cache_dir / f"{self.cache_key(messages, temperature)}.json").exists()

    def chat(self, messages, temperature=0.0):
        """Return (text, cache_key, from_cache). Raises GroqAbort on unrecoverable failure."""
        key = self.cache_key(messages, temperature)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["text"], key, True
        if self.offline:
            raise GroqAbort(f"offline mode: needed response is not cached (key {key[:12]}...)")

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
                used = (payload.get("usage") or {}).get("total_tokens", 0)
                self.tokens_used += used
                self._log_ratelimit(resp, "success:", total_tokens=self.tokens_used)
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps({"model": self.model, "key": key, "text": text}, ensure_ascii=False),
                    encoding="utf-8",
                )
                return text, key, False

            self._log_ratelimit(resp, "failure:")
            retryable = resp.status_code == 429 or resp.status_code >= 500
            if not retryable:
                raise GroqAbort(f"HTTP {resp.status_code} (not retryable): {resp.text[:200]}")
            if attempt == MAX_ATTEMPTS:
                raise GroqAbort(f"HTTP {resp.status_code} after {attempt} attempts; stopping run")

            # Rate-limit reset: if the window resets later than we are willing to wait, stop now.
            reset_s = max(
                (s for s in (parse_duration_s(resp.headers.get("x-ratelimit-reset-requests")),
                             parse_duration_s(resp.headers.get("x-ratelimit-reset-tokens")))
                 if s is not None),
                default=None,
            )
            if reset_s is not None and reset_s > self.max_retry_wait_s:
                reset_at = datetime.now().astimezone() + timedelta(seconds=reset_s)
                raise GroqAbort(
                    f"HTTP {resp.status_code}: rate limit resets in {reset_s:.0f}s "
                    f"(at {reset_at:%Y-%m-%d %H:%M:%S %Z}), above --max-retry-wait "
                    f"{self.max_retry_wait_s:.0f}s; stopping without sleeping")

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
                print(f"[groq] long wait #{len(self.long_waits)}: {delay:.0f}s", file=sys.stderr, flush=True)
            else:
                print(f"[groq] wait: HTTP {resp.status_code} on attempt {attempt}; sleeping {delay:.0f}s",
                      file=sys.stderr, flush=True)
            time.sleep(delay)
        raise GroqAbort("unreachable")

    def list_models(self):
        """GET /models (read-only). Not an LLM call; still throttled."""
        if self.offline:
            raise GroqAbort("offline mode: list_models needs the network")
        self._throttle()
        self.http_calls += 1
        resp = self._http.get("/models")
        self._log_ratelimit(resp, "models:")
        if resp.status_code != 200:
            raise GroqAbort(f"GET /models failed: HTTP {resp.status_code}")
        return resp.json()["data"]

    def close(self):
        if self._http is not None:
            self._http.close()
