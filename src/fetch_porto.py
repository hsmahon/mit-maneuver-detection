"""Download the Porto aerobatics recordings (aircraft-state files only), resumable."""
import http.client
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

RECORD = "https://zenodo.org/api/records/6799260"
OUT = Path(__file__).parents[1] / "data/porto"


def get(url):
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except (OSError, http.client.HTTPException):
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"gave up on {url}")


def fetch(f):
    path = OUT / f["key"]
    if path.exists() and path.stat().st_size == f["size"]:
        return
    body = get(f"{RECORD}/files/{quote(f['key'])}/content")
    if len(body) != f["size"]:
        raise RuntimeError(f"size mismatch for {f['key']}")
    path.write_bytes(body)
    time.sleep(1)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f for f in json.loads(get(RECORD))["files"] if "_A_" in f["key"]]
    with ThreadPoolExecutor(3) as pool:
        for i, _ in enumerate(pool.map(fetch, files), 1):
            if i % 100 == 0:
                print(f"{i}/{len(files)}", flush=True)
    print("done", len(files))
