"""Retrieve Kaggle Video_Clips (v9) locally, checking against the V008 manifest."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://www.kaggle.com/api/v1/datasets/"
DATASET = "husseinshaban/offside-clips"
BLOCK = 1024 * 1024


def fetch(item, expected):
    filename = item["name"]
    destination = ROOT / ".local" / "kaggle" / filename
    name = destination.name
    if (
        name not in expected
        or destination.resolve().parent.parent != (ROOT / ".local/kaggle").resolve()
    ):
        raise ValueError("Unexpected dataset path")
    if destination.is_file():
        if sha256(destination.read_bytes()).hexdigest() == expected[name]:
            return
        raise ValueError(f"Existing file differs: {name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = BASE + "download/" + DATASET + "/" + quote(filename, safe="")
    size = item["totalBytes"]
    body = bytearray()
    for start in range(0, size, BLOCK):
        end = min(size, start + BLOCK) - 1
        request = Request(url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=45) as response:
                    data = response.read(size + 1)
                    if response.status == 200 and len(data) == size:
                        body = bytearray(data)
                        break
                    if (
                        response.headers.get("Content-Range")
                        != f"bytes {start}-{end}/{size}"
                        or len(data) != end - start + 1
                    ):
                        raise OSError(f"Unexpected response for {name} at {start}")
                    body.extend(data)
                    break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2)
        if len(body) == size:
            break
    if sha256(body).hexdigest() != expected[name]:
        raise ValueError(f"SHA-256 mismatch: {name}")
    with destination.open("xb") as output:
        output.write(body)
    print(name, flush=True)


def main():
    manifest = json.loads(
        (ROOT / "benchmarks/results_v008.json").read_text(encoding="utf8")
    )
    expected = {
        r["file"]: r["sha256"]
        for group in ("offside", "other")
        for r in manifest[group]["rows"]
    }
    with urlopen(BASE + "view/" + DATASET, timeout=25) as response:
        if json.load(response)["currentVersionNumber"] != 9:
            raise ValueError("This script requires Kaggle version 9")
    with urlopen(BASE + "list/" + DATASET + "?pageSize=200", timeout=25) as response:
        items = json.load(response)["datasetFiles"]
    if sorted(Path(item["name"]).name for item in items) != sorted(expected):
        raise ValueError("File list differs from V008")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: fetch(item, expected), items))
    print("Verified", len(items), "Kaggle files")


if __name__ == "__main__":
    main()
