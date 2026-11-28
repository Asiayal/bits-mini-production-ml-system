"""Download and verify the ULB credit-card fraud dataset.

Usage:
    python data/download_data.py

The script tries several public mirrors (no account or API key needed), unzips if
required, and verifies the MD5 checksum and row/fraud counts against the published
values before writing ``data/creditcard.csv``. If every mirror is unreachable, download
``creditcard.csv`` manually from Kaggle (mlg-ulb/creditcardfraud) into ``data/`` and rerun:
the script will just verify it.
"""
from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    DATASET_MD5,
    DATASET_MIRRORS,
    EXPECTED_FRAUD,
    EXPECTED_ROWS,
    RAW_DATA_PATH,
)


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path) -> None:
    digest = md5sum(path)
    if digest != DATASET_MD5:
        raise SystemExit(f"MD5 mismatch: got {digest}, expected {DATASET_MD5}")
    rows = fraud = 0
    with open(path, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            rows += 1
            fraud += line.rstrip().endswith('"1"') or line.rstrip().endswith(",1")
    if rows != EXPECTED_ROWS or fraud != EXPECTED_FRAUD:
        raise SystemExit(f"Unexpected counts: rows={rows}, fraud={fraud}")
    print(f"Verified {path}: md5={digest}, rows={rows:,}, fraud={fraud}")


def download() -> None:
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    for url in DATASET_MIRRORS:
        try:
            print(f"Trying {url} ...")
            with urllib.request.urlopen(url, timeout=120) as resp:
                payload = resp.read()
            if url.split("?")[0].endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(payload)) as zf:
                    payload = zf.read("creditcard.csv")
            if not payload.startswith(b'"Time"'):
                raise ValueError("response is not the expected CSV")
            RAW_DATA_PATH.write_bytes(payload)
            print(f"Downloaded {len(payload) / 1e6:.1f} MB from {url}")
            return
        except Exception as exc:  # try next mirror
            print(f"  failed: {exc}")
    raise SystemExit("All mirrors failed; download creditcard.csv from Kaggle into data/.")


if __name__ == "__main__":
    if RAW_DATA_PATH.exists():
        print(f"{RAW_DATA_PATH} already present; verifying.")
    else:
        download()
    verify(RAW_DATA_PATH)
