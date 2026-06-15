"""Download a small set of REAL product photos into the fixtures dirs.

Source: LoremFlickr (https://loremflickr.com) — real CC-licensed Flickr photos
selected by keyword. We pin each image with a `lock` value so the download is
deterministic (same photo every run) and the catalogue is reproducible.

This replaces the tiny generated placeholders so image search runs against real
imagery. Run:  python -m catalogue_intel.fixtures.download_real_images
"""
from __future__ import annotations

import ssl
import sys
import time
import urllib.request
from pathlib import Path

from .. import config


def _ssl_context() -> ssl.SSLContext:
    """Verified context via certifi if available; else unverified.

    The downloads are public images validated by JPEG magic bytes + size, so an
    unverified fallback is acceptable here (macOS Python often ships without a CA
    bundle for urllib).
    """
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        return ssl._create_unverified_context()


_SSL = _ssl_context()

SIZE = 640  # square photos keep the data: URLs small for the vision call

# (filename, keyword tags, lock)  — tags drive the photo, lock makes it stable.
CATALOGUE = [
    ("chair_blue.jpg",   "blue,office,chair",        11),
    ("chair_red.jpg",    "red,leather,armchair",     21),
    ("chair_brown.jpg",  "wooden,dining,chair",      32),
    ("chair_black.jpg",  "black,gaming,chair",       41),
    ("lamp_black.jpg",   "black,desk,lamp",          53),
    ("lamp_brass.jpg",   "brass,table,lamp",         61),
    ("sofa_grey.jpg",    "grey,fabric,sofa,couch",   72),
    ("sofa_brown.jpg",   "brown,leather,sofa,couch", 83),
    ("table_brown.jpg",  "wooden,coffee,table",      91),
    ("table_black.jpg",  "black,metal,side,table",  102),
]

# Held-out query images (NOT in the catalogue) — different colours on purpose.
QUERIES = [
    ("query_chair_green.jpg", "green,armchair",     115),
    ("query_lamp_yellow.jpg", "yellow,floor,lamp",  126),
    ("query_table_white.jpg", "white,dining,table", 137),
]

_UA = "Mozilla/5.0 (catalogue-intel fixtures downloader)"


def _fetch(tags: str, lock: int, dest: Path, retries: int = 4) -> None:
    url = f"https://loremflickr.com/{SIZE}/{SIZE}/{tags}?lock={lock}"
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _UA})
            with urllib.request.urlopen(req, timeout=30, context=_SSL) as resp:
                data = resp.read()
            if len(data) < 4000 or data[:2] != b"\xff\xd8":  # not a real JPEG
                raise ValueError(f"suspect image ({len(data)} bytes)")
            dest.write_bytes(data)
            print(f"  ✓ {dest.name:24s} {tags:28s} {len(data):>7,} bytes")
            return
        except Exception as exc:  # noqa: BLE001 - report and retry
            last = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"failed to download {dest.name} ({tags}): {last}")


def main() -> int:
    config.CATALOGUE_DIR.mkdir(parents=True, exist_ok=True)
    config.QUERIES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {len(CATALOGUE)} catalogue + {len(QUERIES)} query images "
          f"({SIZE}x{SIZE}) from LoremFlickr…")
    for name, tags, lock in CATALOGUE:
        _fetch(tags, lock, config.CATALOGUE_DIR / name)
    for name, tags, lock in QUERIES:
        _fetch(tags, lock, config.QUERIES_DIR / name)
    print("Done. Next: re-run ingest to enrich + embed the real images.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
