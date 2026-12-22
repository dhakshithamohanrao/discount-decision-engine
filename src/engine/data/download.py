"""Fetch the public datasets and check every file against a pinned SHA-256 hash.

The addresses are the ones scikit-uplift uses. The files are never committed: Criteo's
licence (CC BY-NC-SA 4.0) and the missing licence of MT-LIFT both rule out copies here.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from engine.paths import RAW

_BASE = "https://github.com/maks-sh/scikit-uplift-data/releases/download"
AGENT = {"User-Agent": "discount-decision-engine"}


class HashMismatchError(ValueError):
    """The file on disk is not the file this project was built with."""


@dataclass(frozen=True)
class Source:
    url: str
    filename: str
    sha256: str


SOURCES = {
    "criteo": Source(
        f"{_BASE}/criteo-v1/criteo.csv.gz",
        "criteo.csv.gz",
        "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc",
    ),
    "criteo10": Source(
        f"{_BASE}/criteo-v1/criteo10.csv.gz",
        "criteo10.csv.gz",
        "020cfae1dab2ab02fa3d0cea89eccbc6f1e8ad32de43afbe142fbce4aa8f8b44",
    ),
    "hillstrom": Source(
        f"{_BASE}/hillstrom-v1/hillstorm_no_indices.csv.gz",
        "hillstrom.csv.gz",
        "bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f",
    ),
}


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path: Path, sha256: str) -> None:
    found = file_hash(path)
    if found != sha256:
        raise HashMismatchError(f"{path.name}: expected {sha256}, found {found}")


def _fetch_range(url: str, start: int, end: int) -> bytes:
    request = urllib.request.Request(url, headers={**AGENT, "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status != 206:
            raise OSError("server ignored the range request")
        return response.read()


def fetch_file(url: str, target: Path, sha256: str, *, workers: int = 8) -> Path:
    """Download in parallel parts to a temporary name, check the hash, then move into place."""
    if target.exists():
        verify(target, sha256)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(target.name + ".part")
    head = urllib.request.Request(url, headers=AGENT, method="HEAD")
    with urllib.request.urlopen(head, timeout=60) as response:
        size, final_url = int(response.headers["Content-Length"]), response.url
    step = 8 * 1024 * 1024
    ranges = [(s, min(s + step, size) - 1) for s in range(0, size, step)]
    with ThreadPoolExecutor(workers) as pool, pending.open("wb") as out:
        for block in pool.map(lambda r: _fetch_range(final_url, *r), ranges):
            out.write(block)
    try:
        verify(pending, sha256)
    except HashMismatchError:
        pending.unlink()
        raise
    os.replace(pending, target)
    return target


def download(name: str, folder: Path = RAW) -> Path:
    source = SOURCES[name]
    return fetch_file(source.url, folder / source.filename, source.sha256)
