import threading
from bs4 import BeautifulSoup
from requests.auth import HTTPBasicAuth

from .constants import (
    DEFAULT_CLIENT_ID,
    DEFAULT_MAX_CONCURRENT_REQUESTS,
    DEFAULT_READ_TIMEOUT,
    DEFAULT_RETRIES,
)
from .create_robust_session import create_robust_session

_DEFAULT_LISTING_SEMAPHORE = threading.Semaphore(DEFAULT_MAX_CONCURRENT_REQUESTS)


def HTTP_listing(
        url: str,
        timeout: float = None,
        retries: int = None,
        username: str = None,
        password: str = None,
        client_id: str = DEFAULT_CLIENT_ID,
        semaphore: threading.Semaphore = None,
        **kwargs):
    """
    Get the directory listing from an HTTP data dissemination system.
    """
    if timeout is None:
        timeout = DEFAULT_READ_TIMEOUT

    if retries is None:
        retries = DEFAULT_RETRIES

    auth = HTTPBasicAuth(username, password) if (username is not None and password is not None) else None
    sem = semaphore if semaphore is not None else _DEFAULT_LISTING_SEMAPHORE

    with sem:
        with create_robust_session(client_id=client_id, retries=retries) as s:
            response = s.get(
                url,
                auth=auth,
                timeout=timeout,
            )
            response.raise_for_status()

    soup = BeautifulSoup(response.text, 'html.parser')
    links = list(soup.find_all('a', href=True))
    directories = [link['href'].replace('/', '') for link in links]

    return directories
