"""Small HTTP GET with a timeout and a size limit."""
import gzip
import urllib.request

MAX_BYTES = 8_000_000


def get(url: str, timeout: float = 12) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "football-prediction", "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise OSError(f"{url} is larger than expected")
        return gzip.decompress(body) if response.headers.get("Content-Encoding") == "gzip" else body
