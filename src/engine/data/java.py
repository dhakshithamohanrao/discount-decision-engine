"""Find Java 17 for Spark, or fetch Eclipse Temurin 17 into the project's cache.

An installed Java 17 or 21 is used when JAVA_HOME points to one.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from engine.data.download import AGENT, fetch_file
from engine.paths import CACHE

_API = (
    "https://api.adoptium.net/v3/assets/latest/17/hotspot"
    "?architecture={arch}&image_type=jdk&os={system}&vendor=eclipse"
)


def _version(home: Path) -> int | None:
    release = home / "release"
    if not release.exists():
        return None
    match = re.search(r'JAVA_VERSION="(\d+)', release.read_text(encoding="utf-8"))
    return int(match.group(1)) if match else None


def _local() -> Path | None:
    for release in sorted((CACHE / "jdk").glob("**/release")):
        if (release.parent / "bin").is_dir():
            return release.parent
    return None


def java_home() -> Path:
    configured = os.environ.get("JAVA_HOME")
    if configured and _version(Path(configured)) in (17, 21):
        return Path(configured)
    if local := _local():
        return local
    system = {"Windows": "windows", "Darwin": "mac"}.get(platform.system(), "linux")
    arch = "aarch64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    request = urllib.request.Request(_API.format(arch=arch, system=system), headers=AGENT)
    with urllib.request.urlopen(request, timeout=60) as response:
        package = json.load(response)[0]["binary"]["package"]
    archive = fetch_file(package["link"], CACHE / package["name"], package["checksum"])
    target = CACHE / "jdk"
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(target)
    else:
        with tarfile.open(archive) as tar:
            tar.extractall(target, filter="data")
    archive.unlink()
    found = _local()
    if found is None:
        shutil.rmtree(target)
        raise RuntimeError("the Java archive did not contain a JDK")
    return found
