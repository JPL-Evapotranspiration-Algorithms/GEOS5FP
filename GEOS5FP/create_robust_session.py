"""
Create a robust HTTP session with SSL error handling, Client-Id identification,
and jittered retry strategy.
"""

import random
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .constants import DEFAULT_CLIENT_ID


class _JitteredRetry(Retry):
    """urllib3 Retry subclass that adds random jitter to exponential backoff."""

    def get_backoff_time(self) -> float:
        base = super().get_backoff_time()
        if base <= 0:
            return 0.0
        return base + random.uniform(0.0, min(1.0, base * 0.5 + 0.25))


def create_robust_session(ssl_context=None, client_id: str = DEFAULT_CLIENT_ID, retries: int = 3):
    """
    Create robust session with SSL error handling, Client-Id headers, and retry strategy.

    Parameters
    ----------
    ssl_context : ssl.SSLContext, optional
        Custom SSL context to use for the session. If None, default SSL settings are used.
    client_id : str, optional
        Client identifier header value (default: 'JPL-ECOSTRESS-C3-PGE').
    retries : int, optional
        Total retry attempts for transient HTTP status codes (default: 3).

    Returns
    -------
    requests.Session
        Configured session with retry strategy and optional SSL context.
    """
    session = requests.Session()
    if client_id:
        session.headers.update({
            "Client-Id": client_id,
            "User-Agent": f"{client_id}/GEOS5FP",
        })

    retry_strategy = _JitteredRetry(
        total=retries,
        status_forcelist=[429, 500, 502, 503, 504],
        backoff_factor=1.0,
        allowed_methods=["HEAD", "GET", "OPTIONS"],
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)

    if ssl_context:
        adapter.init_poolmanager(
            ssl_context=ssl_context,
            socket_options=HTTPAdapter.DEFAULT_SOCKET_OPTIONS,
        )

    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session
