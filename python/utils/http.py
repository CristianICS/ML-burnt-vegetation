"""HTTP session shared by the web services."""
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def make_session(pool_size=4):
    """Create an HTTP session that retries transient server failures.

    A single failed request would otherwise abort the whole extraction,
    since all tiles are processed in the same call.

    Parameters
    ----------
    pool_size : int, default 4
        Maximum number of open connections. It should match the number of
        worker threads, or the threads would wait for a free connection.

    Returns
    -------
    requests.Session
        Session that retries connection errors and 429/5xx responses with
        exponential backoff (1, 2, 4, 8, 16 s).
    """
    retry = Retry(
        total=5,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        # Let the server decide how long to wait when it is overloaded.
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=pool_size,
        pool_maxsize=pool_size,
    )
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session
