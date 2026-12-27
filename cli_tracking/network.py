"""Retry only transient transport failures and keep private command details local."""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Callable
from urllib.error import HTTPError, URLError

BACKOFF = (10, 30, 60, 120, 300)
_TRANSIENT = re.compile(
    r"\b(?:HTTP(?:/\S+)?(?: error| code)?\s*[:=]?\s*5\d\d|returned error: 5\d\d"
    r"|5\d\d server error|429|rate.limit(?:ed)?|too many requests|timed? ?out|connection"
    r"|could not resolve|couldn't resolve|failed to connect|network is unreachable"
    r"|temporary failure|EAI_AGAIN|ENOTFOUND|ECONN\w+|ETIMEDOUT|ENETUNREACH"
    r"|remote end hung up|TLS handshake timeout|no such host|dial tcp|unexpected EOF)\b",
    re.I,
)


def output(exc: BaseException) -> str:
    """Get bounded command diagnostics for the private failure log."""
    if not isinstance(exc, subprocess.CalledProcessError | subprocess.TimeoutExpired):
        return ""
    return "\n".join(
        (s.decode(errors="replace") if isinstance(s, bytes) else s)[-12000:]
        for s in (exc.stdout, exc.stderr)
        if s
    )


def transient(exc: Exception) -> bool:
    """Distinguish a network interruption from a permanent refusal."""
    if isinstance(exc, HTTPError):
        return exc.code == 429 or 500 <= exc.code < 600
    if isinstance(exc, TimeoutError | ConnectionError | subprocess.TimeoutExpired | URLError):
        return True
    return bool(_TRANSIENT.search(output(exc) + " " + str(exc)))


def release_request[T](attempt: Callable[[float], T]) -> T:
    """Bound retries and each request by the remaining half-hour window."""
    deadline = time.monotonic() + 1800
    count = 0
    while True:
        try:
            return attempt(max(0.1, deadline - time.monotonic()))
        except Exception as exc:
            delay = BACKOFF[min(count, len(BACKOFF) - 1)]
            if not transient(exc) or time.monotonic() + delay >= deadline:
                raise
            time.sleep(delay)
            count += 1
