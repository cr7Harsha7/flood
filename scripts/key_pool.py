"""
key_pool.py — multi-key rotation for the Gemini free tier.

Reads keys from a .env file (one GEMINI_API_KEY_n= per line, or a single
comma-separated GEMINI_API_KEYS= line — both supported). Tracks per-key
state so the pool:
  - round-robins across keys to spread load
  - marks a key "resting" when it hits a per-minute rate limit (429) and
    comes back to it after a short cooldown, WITHOUT losing the key
  - marks a key "exhausted for today" when it hits a daily quota error,
    and does not retry it until the pool is reset (next day)
  - raises a clear error only when every key is simultaneously resting or
    exhausted

This file has no dependency on google-genai — it only manages which key
string to hand to the caller. run_extraction_gemini.py uses it.
"""

import os
import re
import time
import threading
import pathlib
from datetime import datetime, timezone


class ExhaustedError(Exception):
    """Raised when every key in the pool is exhausted or resting with no
    key becoming available within the wait budget."""


class KeyPool:
    def __init__(self, env_path: str, cooldown_s: int = 65,
                 max_wait_s: int = 600):
        """
        env_path: path to the .env file containing keys.
        cooldown_s: how long to rest a key after a 429 (rate-limit) error.
                    Gemini free-tier per-minute limits reset in ~60s, so 65
                    gives margin.
        max_wait_s: if every key is resting/exhausted, how long to wait
                    (polling) before giving up and raising ExhaustedError.
        """
        self.keys = self._load_keys(env_path)
        if not self.keys:
            raise ValueError(f"No keys found in {env_path}. Expected lines "
                              f"like GEMINI_API_KEY_1=xxxx or "
                              f"GEMINI_API_KEYS=xxxx,yyyy,zzzz")
        self.cooldown_s = cooldown_s
        self.max_wait_s = max_wait_s
        self._lock = threading.Lock()
        self._idx = 0
        # per-key state: "available" | "resting" | "exhausted_today"
        self.state = {k: "available" for k in self.keys}
        self.resting_until = {k: 0.0 for k in self.keys}
        self.calls_made = {k: 0 for k in self.keys}
        self.errors_seen = {k: [] for k in self.keys}
        self._log_path = None

    @staticmethod
    def _load_keys(env_path: str) -> list:
        text = pathlib.Path(env_path).read_text(encoding="utf-8")
        keys = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            name, val = line.split("=", 1)
            val = val.strip().strip('"').strip("'")
            name = name.strip()
            if not val:
                continue
            if name.upper() == "GEMINI_API_KEYS":
                # comma-separated list on one line
                keys.extend([v.strip() for v in val.split(",") if v.strip()])
            elif re.match(r"GEMINI_API_KEY(_\d+)?$", name.upper()):
                keys.append(val)
        # de-dupe while preserving order
        seen = set()
        out = []
        for k in keys:
            if k not in seen:
                seen.add(k)
                out.append(k)
        return out

    def set_log(self, path: str):
        self._log_path = path

    def _log(self, msg: str):
        line = f"{datetime.now(timezone.utc).isoformat()} {msg}"
        print(f"  [keypool] {msg}")
        if self._log_path:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def _refresh_state(self):
        """Move any 'resting' key whose cooldown expired back to 'available'."""
        now = time.time()
        for k in self.keys:
            if self.state[k] == "resting" and now >= self.resting_until[k]:
                self.state[k] = "available"
                self._log(f"key ...{k[-6:]} cooldown expired, back to available")

    def acquire(self) -> str:
        """Return a usable API key, waiting/rotating as needed. Raises
        ExhaustedError if none become available within max_wait_s."""
        start = time.time()
        while True:
            with self._lock:
                self._refresh_state()
                n = len(self.keys)
                for _ in range(n):
                    k = self.keys[self._idx]
                    self._idx = (self._idx + 1) % n
                    if self.state[k] == "available":
                        return k
            # nothing available right now
            if time.time() - start > self.max_wait_s:
                summary = {k: self.state[k] for k in self.keys}
                raise ExhaustedError(
                    f"All {len(self.keys)} keys unavailable after "
                    f"{self.max_wait_s}s wait. States: {summary}")
            self._log("all keys busy/resting, waiting 5s...")
            time.sleep(5)

    def report_success(self, key: str):
        with self._lock:
            self.calls_made[key] += 1

    def report_error(self, key: str, error: Exception):
        """Classify the error and update key state accordingly."""
        msg = str(error)
        status = getattr(error, "code", None) or getattr(error, "status_code", None)
        is_rate_limit = (
            status == 429 or "429" in msg or "RESOURCE_EXHAUSTED" in msg
            or "rate limit" in msg.lower()
        )
        is_quota_day = (
            "quota" in msg.lower() and (
                "per day" in msg.lower() or "daily" in msg.lower()
                or "PerDay" in msg
            )
        )
        is_invalid_key = (
            status == 401 or status == 403 or "API_KEY_INVALID" in msg
            or "invalid api key" in msg.lower() or "permission" in msg.lower()
        )
        with self._lock:
            self.errors_seen[key].append(msg[:200])
            if is_invalid_key:
                self.state[key] = "exhausted_today"
                self._log(f"key ...{key[-6:]} INVALID/forbidden — disabling "
                           f"for this run: {msg[:150]}")
            elif is_quota_day:
                self.state[key] = "exhausted_today"
                self._log(f"key ...{key[-6:]} daily quota exhausted — "
                           f"disabling for this run")
            elif is_rate_limit:
                self.state[key] = "resting"
                self.resting_until[key] = time.time() + self.cooldown_s
                self._log(f"key ...{key[-6:]} rate-limited — resting "
                           f"{self.cooldown_s}s")
            else:
                # unknown error type: don't disable the key, but log it.
                # A single transient error (network blip, 500) shouldn't
                # cost you a key for the rest of the run.
                self._log(f"key ...{key[-6:]} transient error (not "
                           f"disabling): {msg[:150]}")

    def status_summary(self) -> str:
        avail = sum(1 for s in self.state.values() if s == "available")
        rest = sum(1 for s in self.state.values() if s == "resting")
        dead = sum(1 for s in self.state.values() if s == "exhausted_today")
        total_calls = sum(self.calls_made.values())
        return (f"{avail} available / {rest} resting / {dead} exhausted "
                f"(of {len(self.keys)} keys) | {total_calls} calls made")


if __name__ == "__main__":
    # quick self-test: point at a .env and print what it parsed (keys masked)
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else r"E:\Flood\data\.env"
    pool = KeyPool(p)
    print(f"Loaded {len(pool.keys)} keys from {p}")
    for k in pool.keys:
        print(f"  ...{k[-6:]}")