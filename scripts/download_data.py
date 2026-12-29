"""Download the IPL match files from cricsheet.org (about 5 MB)."""

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import RAW  # noqa: E402

URL = "https://cricsheet.org/downloads/ipl_json.zip"


def main():
    with urllib.request.urlopen(URL, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    names = [name for name in archive.namelist() if name.endswith(".json") and "/" not in name]
    RAW.mkdir(parents=True, exist_ok=True)
    for name in names:
        (RAW / name).write_bytes(archive.read(name))
    print(f"Saved {len(names)} matches to {RAW}")


if __name__ == "__main__":
    main()
