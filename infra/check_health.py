"""Wait until a new version answers correctly. Exit code 1 stops the release.

    python infra/check_health.py https://new-version.example/health --minutes 5

Only the Python standard library is used, so the deployment job needs no installation.
"""

import argparse
import json
import sys
import time
import urllib.request


def healthy(url: str, wanted: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            body = response.read().decode()
            if response.status != 200:
                return False
    except (OSError, ValueError):
        return False
    if not wanted:
        return True
    try:
        return json.loads(body).get("status") == wanted
    except (ValueError, AttributeError):
        return body.strip() == wanted


def wait(url: str, minutes: float, wanted: str = "ok", pause: float = 5) -> bool:
    end = time.monotonic() + 60 * minutes
    while True:
        if healthy(url, wanted):
            return True
        if time.monotonic() + pause > end:
            return False
        time.sleep(pause)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--minutes", type=float, default=5)
    parser.add_argument("--status", default="ok", help='status to expect, "" for any answer')
    args = parser.parse_args()
    if not wait(args.url, args.minutes, args.status):
        sys.exit(f"{args.url} did not become healthy in {args.minutes:g} minutes")
    print(f"{args.url} is healthy")
