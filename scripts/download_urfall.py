#!/usr/bin/env python
"""Download the UR Fall Detection RGB sequences and annotation CSVs.

Source
------
University of Rzeszów, ``https://fenix.ur.edu.pl/~mkepski/ds/uf.html``.

The release is a flat set of files:

* ``fall-01-cam0.mp4`` … ``fall-30-cam0.mp4`` — 30 fall sequences, RGB camera 0
* ``adl-01-cam0.mp4`` … ``adl-40-cam0.mp4`` — 40 activities of daily living
* ``urfall-cam0-falls.csv`` / ``urfall-cam0-adls.csv`` — per-frame annotations

Only camera 0 RGB is needed for this benchmark (the depth/accelerometer streams are not
used). Downloads are resumable with HTTP ``Range``, retried with backoff, and verified
against the server's reported size.

If the university server is unreachable, the script exits non-zero with a clear message;
place the files manually in ``data/raw/ur_fall/`` and run ``scripts/prepare_urfall.py``.

Examples
--------
    ./run.sh urfall-download
    python scripts/download_urfall.py --limit 2          # smoke test
    python scripts/download_urfall.py --check-only       # verify sizes only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ai.logging_config import configure_logging, get_logger  # noqa: E402

logger = get_logger(__name__)

BASE_URL = "https://fenix.ur.edu.pl/~mkepski/ds/data"
CSV_FILES = ("urfall-cam0-falls.csv", "urfall-cam0-adls.csv")
FALL_COUNT = 30
ADL_COUNT = 40


def sequence_names(kind: str = "all") -> list[str]:
    """Return the sequence ids for ``falls``, ``adls`` or ``all``."""
    kind = kind.lower()
    falls = [f"fall-{index:02d}" for index in range(1, FALL_COUNT + 1)]
    adls = [f"adl-{index:02d}" for index in range(1, ADL_COUNT + 1)]
    if kind == "falls":
        return falls
    if kind == "adls":
        return adls
    if kind == "all":
        return falls + adls
    raise ValueError(f"unknown sequence kind {kind!r}; use falls, adls or all")


def video_name(sequence: str) -> str:
    return f"{sequence}-cam0.mp4"


def url_for(name: str) -> str:
    return f"{BASE_URL}/{name}"


def _client(timeout: float):
    import httpx

    return httpx.Client(timeout=timeout, follow_redirects=True)


def remote_size(url: str, *, timeout: float = 30.0, retries: int = 3) -> int | None:
    """Return the server-reported content length, or ``None`` if unknown."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with _client(timeout) as client:
                response = client.head(url)
                response.raise_for_status()
                value = response.headers.get("content-length")
                return int(value) if value is not None else None
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = exc
            time.sleep(min(2 ** (attempt - 1), 8))
    logger.warning("HEAD failed for %s: %s", url, last_error)
    return None


def download_file(
    url: str,
    destination: Path,
    *,
    timeout: float = 60.0,
    retries: int = 4,
    overwrite: bool = False,
    expected_size: int | None = None,
) -> dict[str, object]:
    """Resumable download with retries. Returns a manifest record."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and destination.exists():
        destination.unlink()
    have = destination.stat().st_size if destination.exists() else 0
    if expected_size is not None and have == expected_size:
        logger.info("%s already complete (%d bytes)", destination.name, have)
        return {"file": destination.name, "bytes": have, "status": "cached"}

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with _client(timeout) as client:
                with client.stream("GET", url, headers=headers) as response:
                    if response.status_code == 416:
                        return {"file": destination.name, "bytes": have, "status": "cached"}
                    response.raise_for_status()
                    append = have > 0 and response.status_code == 206
                    mode = "ab" if append else "wb"
                    written = have if append else 0
                    with destination.open(mode) as handle:
                        for chunk in response.iter_bytes(chunk_size=1 << 20):
                            handle.write(chunk)
                            written += len(chunk)
            if expected_size is not None and written != expected_size:
                raise IOError(
                    f"size mismatch for {destination.name}: got {written}, expected {expected_size}"
                )
            return {"file": destination.name, "bytes": written, "status": "downloaded"}
        except Exception as exc:
            last_error = exc
            have = destination.stat().st_size if destination.exists() else 0
            logger.warning(
                "%s attempt %d/%d failed (%s); resuming from %d bytes",
                destination.name, attempt, retries, exc, have,
            )
            time.sleep(min(2 ** (attempt - 1), 8))
    raise RuntimeError(f"could not download {url}: {last_error}")


def build_plan(kind: str, limit: int | None) -> list[str]:
    names = [video_name(sequence) for sequence in sequence_names(kind)] + list(CSV_FILES)
    if limit is not None:
        # Keep the CSVs: they are needed even for a two-video smoke test.
        names = names[: int(limit)] + list(CSV_FILES)
    return names


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dest", default="data/raw/ur_fall")
    parser.add_argument("--sequences", choices=("all", "falls", "adls"), default="all")
    parser.add_argument("--limit", type=int, default=None, help="smoke-test: first N videos")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args(argv)
    configure_logging()

    destination = Path(args.dest).expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    plan = build_plan(args.sequences, args.limit)

    if args.check_only:
        missing = []
        for name in plan:
            path = destination / name
            expected = remote_size(url_for(name), timeout=args.timeout)
            actual = path.stat().st_size if path.is_file() else 0
            state = "ok" if expected is not None and actual == expected else "MISMATCH"
            print(f"{state:8s} {name:28s} local={actual:>10d} remote={expected}")
            if state != "ok":
                missing.append(name)
        return 0 if not missing else 1

    manifest_path = destination / "download_manifest.json"
    records: list[dict[str, object]] = []
    failures: list[str] = []
    started = time.time()
    for index, name in enumerate(plan, start=1):
        url = url_for(name)
        path = destination / name
        expected = remote_size(url, timeout=args.timeout)
        print(f"[{index:2d}/{len(plan)}] {name} ({expected or '?'} bytes)")
        try:
            record = download_file(
                url, path, timeout=args.timeout, overwrite=args.overwrite,
                expected_size=expected,
            )
        except Exception as exc:
            logger.error("%s failed: %s", name, exc)
            failures.append(name)
            continue
        record["url"] = url
        records.append(record)

    payload = {
        "dataset": "UR Fall Detection",
        "source": "https://fenix.ur.edu.pl/~mkepski/ds/uf.html",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - started, 2),
        "files": records,
        "failures": failures,
        "notes": [
            "Only camera-0 RGB sequences and the annotation CSVs are downloaded.",
            "The dataset is used as an untouched external test set: never trained on and "
            "never used to tune a threshold.",
        ],
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("-" * 78)
    print(f"files: {len(records)} downloaded, {len(failures)} failed")
    print(f"manifest: {manifest_path}")
    if failures:
        print("If the university server is unreachable, download these manually and place")
        print("them in", destination)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
