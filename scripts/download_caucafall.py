#!/usr/bin/env python
"""Download the CAUCAFall v5 dataset (CC BY 4.0) from Mendeley Data.

Why this script exists
----------------------
CAUCAFall v5 (DOI ``10.17632/7w7fccy7ky.5``) is published on Mendeley Data as **40 209
individual files**, not as archives. A browser "download all" is not scriptable, and the
total payload is ~8.3 GB, of which ~8.2 GB is pre-extracted ``.png`` frames that this
project does not need: the pose pipeline reads the ``.avi`` clips directly.

This script therefore:

1. Reads the public Mendeley API metadata (no scraping, no Cloudflare bypass).
2. Reconstructs the documented ``Subject N/<Activity>/`` folder tree from the
   per-folder ``.avi`` filename (the API returns a flat file list keyed by ``folder_id``).
3. Downloads only the file classes you ask for — by default ``.avi`` + ``.txt``
   (≈136 MB instead of 8.3 GB), optionally ``.png`` frames with ``--include-frames``.
4. Resumes interrupted files with HTTP ``Range``, retries transient failures with
   exponential backoff, and verifies the size the API reported.
5. Writes ``download_manifest.json`` recording every file, its size, and its state.

Nothing is written outside ``--dest``. No environment variables are read.

Examples
--------
    # Default: clips + per-frame labels (~136 MB)
    python scripts/download_caucafall.py

    # Smoke test: two clips only
    python scripts/download_caucafall.py --limit-clips 2

    # Everything, including the 8.2 GB of extracted PNG frames
    python scripts/download_caucafall.py --include-frames

    # Verify an existing download without touching the network for present files
    python scripts/download_caucafall.py --check-only

Licence
-------
CAUCAFall is CC BY 4.0. Attribution: Ramón A. A. et al., "CAUCAFall: A dataset for human
fall detection", Mendeley Data, v5, doi:10.17632/7w7fccy7ky.5
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Sequence

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ai.logging_config import configure_logging, get_logger  # noqa: E402

logger = get_logger(__name__)

DATASET_ID = "7w7fccy7ky"
DATASET_VERSION = 5
METADATA_URL = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
DOI = "10.17632/7w7fccy7ky.5"
LICENCE = "CC BY 4.0"

#: Activity token found in the ``.avi`` filename -> folder name used by the dataset authors.
ACTIVITY_FOLDERS: dict[str, str] = {
    "FallBackwards": "Fall backwards",
    "FallForward": "Fall forward",
    "FallLeft": "Fall left",
    "FallRight": "Fall Right",
    "FallSitting": "Fall sitting",
    "Hop": "Hop",
    "Kneel": "Kneel",
    "Pickupobject": "Pick up object",
    "SitDown": "Sit down",
    "Walk": "Walk",
}

#: Activities that contain a fall. Everything else is an activity of daily living (ADL).
FALL_ACTIVITIES = frozenset(
    {"FallBackwards", "FallForward", "FallLeft", "FallRight", "FallSitting"}
)

USER_AGENT = "FallGuard-AI/0.1 (CAUCAFall ingestion; +https://data.mendeley.com/datasets/7w7fccy7ky/5)"


# --------------------------------------------------------------------------- #
# metadata
# --------------------------------------------------------------------------- #
def fetch_metadata(*, timeout: float = 180.0) -> dict[str, Any]:
    """Fetch the public dataset metadata JSON (contains the flat file list)."""
    request = urllib.request.Request(METADATA_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    version = payload.get("version")
    if version != DATASET_VERSION:
        raise RuntimeError(
            f"Expected CAUCAFall v{DATASET_VERSION} at {METADATA_URL}, got version {version!r}. "
            "Pin the version explicitly before downloading so the ingestion stays reproducible."
        )
    return payload


def parse_clip_name(avi_name: str) -> tuple[str, int]:
    """Split ``FallForwardS3.avi`` into ``("FallForward", 3)``."""
    stem = Path(avi_name).stem
    if not stem.endswith(".avi") and Path(avi_name).suffix.lower() != ".avi":
        raise ValueError(f"not an .avi filename: {avi_name!r}")
    if "S" not in stem:
        raise ValueError(f"cannot find a subject token in {avi_name!r}")
    activity, _, subject = stem.rpartition("S")
    if not activity or not subject.isdigit():
        raise ValueError(f"cannot parse activity/subject from {avi_name!r}")
    if activity not in ACTIVITY_FOLDERS:
        raise ValueError(
            f"unknown activity {activity!r} in {avi_name!r}; "
            f"known activities: {sorted(ACTIVITY_FOLDERS)}"
        )
    return activity, int(subject)


def folder_layout(avi_name: str) -> Path:
    """Return the on-disk relative path for a clip folder, e.g. ``Subject 3/Fall left``."""
    activity, subject = parse_clip_name(avi_name)
    return Path(f"Subject {subject}") / ACTIVITY_FOLDERS[activity]


def build_plan(
    metadata: dict[str, Any],
    *,
    include_frames: bool = False,
    limit_clips: int | None = None,
    only_subjects: Iterable[int] | None = None,
    only_activities: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Turn the flat Mendeley file list into a plan of (remote file, local path)."""
    files = [f for f in metadata.get("files", []) if f.get("folder_id")]
    by_folder: dict[str, list[dict[str, Any]]] = {}
    for item in files:
        by_folder.setdefault(item["folder_id"], []).append(item)

    wanted_subjects = set(only_subjects) if only_subjects else None
    wanted_activities = set(only_activities) if only_activities else None

    extensions = {".avi", ".txt"}
    if include_frames:
        extensions.add(".png")

    plan: list[dict[str, Any]] = []
    clip_count = 0
    for folder_id, items in sorted(by_folder.items()):
        avis = [i["filename"] for i in items if i["filename"].lower().endswith(".avi")]
        if len(avis) != 1:
            logger.warning(
                "Folder %s has %d .avi files (%s); skipping it",
                folder_id, len(avis), avis,
            )
            continue
        activity, subject = parse_clip_name(avis[0])
        if wanted_subjects is not None and subject not in wanted_subjects:
            continue
        if wanted_activities is not None and activity not in wanted_activities:
            continue
        if limit_clips is not None and clip_count >= limit_clips:
            break
        clip_count += 1

        relative_dir = folder_layout(avis[0])
        for item in sorted(items, key=lambda i: i["filename"]):
            suffix = Path(item["filename"]).suffix.lower()
            if suffix not in extensions:
                continue
            plan.append(
                {
                    "filename": item["filename"],
                    "folder_id": folder_id,
                    "relative_path": str(relative_dir / item["filename"]),
                    "size": int(item.get("size") or 0),
                    "sha256": (item.get("content_details") or {}).get("sha256_hash"),
                    "download_url": (item.get("content_details") or {}).get("download_url"),
                    "activity": activity,
                    "subject": subject,
                    "is_fall_activity": activity in FALL_ACTIVITIES,
                }
            )
    if not plan:
        raise RuntimeError("The download plan is empty; check the filters and the API response.")
    return plan


# --------------------------------------------------------------------------- #
# transfer
# --------------------------------------------------------------------------- #
def _remote_size(url: str, *, timeout: float = 60.0) -> int | None:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            length = response.headers.get("Content-Length")
            return int(length) if length else None
    except Exception:  # pragma: no cover - best effort only
        return None


def download_one(
    item: dict[str, Any],
    *,
    dest_root: Path,
    retries: int = 5,
    timeout: float = 300.0,
    check_only: bool = False,
) -> dict[str, Any]:
    """Download a single file, resuming a partial ``.part`` file when present."""
    target = dest_root / item["relative_path"]
    expected = int(item["size"] or 0)
    result = {
        "relative_path": item["relative_path"],
        "expected_size": expected,
        "downloaded_bytes": 0,
        "attempts": 0,
        "status": "pending",
        "error": None,
    }

    if target.is_file() and expected and target.stat().st_size == expected:
        result["status"] = "present"
        result["downloaded_bytes"] = expected
        return result
    if check_only:
        result["status"] = "missing"
        result["error"] = "check-only mode: file absent or size mismatch"
        return result

    url = item.get("download_url")
    if not url:
        result["status"] = "failed"
        result["error"] = "no download_url in metadata"
        return result

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")

    for attempt in range(1, retries + 1):
        result["attempts"] = attempt
        offset = part.stat().st_size if part.is_file() else 0
        if expected and offset > expected:
            part.unlink(missing_ok=True)
            offset = 0
        if expected and offset == expected:
            part.replace(target)
            result["status"] = "downloaded"
            result["downloaded_bytes"] = expected
            return result

        headers = {"User-Agent": USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", 200)
                # A server that ignores Range answers 200 and restarts from byte 0.
                mode = "ab" if offset and status == 206 else "wb"
                if mode == "wb":
                    offset = 0
                with part.open(mode) as handle:
                    while True:
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        handle.write(chunk)
                        result["downloaded_bytes"] += len(chunk)
            actual = part.stat().st_size
            if expected and actual != expected:
                raise IOError(f"size mismatch: expected {expected}, got {actual}")
            part.replace(target)
            result["status"] = "downloaded"
            result["downloaded_bytes"] = actual
            return result
        except (urllib.error.URLError, urllib.error.HTTPError, IOError, OSError) as exc:
            code = getattr(exc, "code", None)
            result["error"] = f"{type(exc).__name__}: {exc}"
            # 403/404 will not fix themselves; everything else gets a backoff retry.
            if code in (403, 404):
                result["status"] = "failed"
                return result
            if attempt >= retries:
                result["status"] = "failed"
                return result
            delay = min(30.0, 1.5 ** attempt) + random.uniform(0, 0.5)
            logger.debug("Retrying %s in %.1fs (attempt %d/%d)", target.name, delay, attempt, retries)
            time.sleep(delay)

    result["status"] = "failed"
    return result


def download_all(
    plan: Sequence[dict[str, Any]],
    *,
    dest_root: Path,
    workers: int = 8,
    retries: int = 5,
    check_only: bool = False,
) -> dict[str, Any]:
    dest_root.mkdir(parents=True, exist_ok=True)
    total_bytes = sum(int(i["size"] or 0) for i in plan)
    results: list[dict[str, Any]] = []
    done = 0
    transferred = 0
    started = time.time()

    logger.info(
        "Downloading %d file(s), %.1f MB total, into %s (workers=%d)",
        len(plan), total_bytes / 1e6, dest_root, workers,
    )
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(
                download_one,
                item,
                dest_root=dest_root,
                retries=retries,
                check_only=check_only,
            ): item
            for item in plan
        }
        for future in as_completed(futures):
            item = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # pragma: no cover - defensive
                result = {
                    "relative_path": item["relative_path"],
                    "expected_size": int(item["size"] or 0),
                    "downloaded_bytes": 0,
                    "attempts": 0,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            result["activity"] = item.get("activity")
            result["subject"] = item.get("subject")
            result["is_fall_activity"] = item.get("is_fall_activity")
            results.append(result)
            done += 1
            if result["status"] == "downloaded":
                transferred += result["downloaded_bytes"]
            if done % 200 == 0 or done == len(plan):
                elapsed = max(1e-6, time.time() - started)
                logger.info(
                    "progress %d/%d files (%.1f MB transferred, %.2f MB/s)",
                    done, len(plan), transferred / 1e6, transferred / 1e6 / elapsed,
                )

    counts: dict[str, int] = {}
    for result in results:
        counts[result["status"]] = counts.get(result["status"], 0) + 1
    failures = [r for r in results if r["status"] == "failed"]
    if failures:
        logger.error("%d file(s) failed to download", len(failures))
        for failure in failures[:10]:
            logger.error("  %s: %s", failure["relative_path"], failure["error"])

    return {
        "dataset": "CAUCAFall",
        "doi": DOI,
        "version": DATASET_VERSION,
        "licence": LICENCE,
        "destination": str(dest_root),
        "planned_files": len(plan),
        "planned_bytes": total_bytes,
        "transferred_bytes": transferred,
        "elapsed_seconds": round(time.time() - started, 2),
        "status_counts": counts,
        "failures": failures,
        "files": results,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dest", default="data/raw/caucafall/extracted",
        help="Destination root for the reconstructed Subject N/<Activity>/ tree",
    )
    parser.add_argument(
        "--include-frames", action="store_true",
        help="Also download the pre-extracted .png frames (~8.2 GB). Not needed for pose extraction.",
    )
    parser.add_argument("--limit-clips", type=int, default=None,
                        help="Download at most N clips (smoke testing)")
    parser.add_argument("--subjects", default=None,
                        help="Comma-separated subject numbers, e.g. '1,2' (default: all)")
    parser.add_argument("--activities", default=None,
                        help="Comma-separated activity tokens, e.g. 'FallForward,Walk' (default: all)")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent downloads (default: 8)")
    parser.add_argument("--retries", type=int, default=5, help="Retries per file (default: 5)")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify what is already present; download nothing")
    parser.add_argument("--manifest", default=None,
                        help="Where to write download_manifest.json (default: <dest>/download_manifest.json)")
    parser.add_argument("--quiet", action="store_true", help="Reduce log noise")
    return parser


def _split_csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging()
    if args.quiet:
        import logging

        logging.getLogger("fallguard").setLevel(logging.WARNING)

    dest_root = Path(args.dest).expanduser().resolve()
    manifest_path = (
        Path(args.manifest).expanduser().resolve() if args.manifest
        else dest_root / "download_manifest.json"
    )

    try:
        metadata = fetch_metadata()
    except Exception as exc:
        logger.error("Could not read the Mendeley metadata: %s", exc)
        logger.error("Dataset page: https://data.mendeley.com/datasets/%s/%d", DATASET_ID, DATASET_VERSION)
        return 2

    subjects_raw = _split_csv(args.subjects)
    try:
        subjects = [int(s) for s in subjects_raw] if subjects_raw else None
    except ValueError:
        logger.error("--subjects must be comma-separated integers, got %r", args.subjects)
        return 2
    activities = _split_csv(args.activities)
    if activities:
        unknown = sorted(set(activities) - set(ACTIVITY_FOLDERS))
        if unknown:
            logger.error(
                "Unknown --activities %s. Known: %s", unknown, sorted(ACTIVITY_FOLDERS)
            )
            return 2

    try:
        plan = build_plan(
            metadata,
            include_frames=args.include_frames,
            limit_clips=args.limit_clips,
            only_subjects=subjects,
            only_activities=activities,
        )
    except Exception as exc:
        logger.error("Could not build a download plan: %s", exc)
        return 2

    print(f"dataset         : CAUCAFall v{DATASET_VERSION} ({DOI}, {LICENCE})")
    print(f"destination     : {dest_root}")
    print(f"files planned   : {len(plan)}  ({sum(int(i['size'] or 0) for i in plan)/1e6:.1f} MB)")
    print(f"clips           : {len({i['folder_id'] for i in plan})}")
    print(f"frames included : {args.include_frames}")
    if args.check_only:
        print("mode            : check-only (no network writes)")

    report = download_all(
        plan,
        dest_root=dest_root,
        workers=args.workers,
        retries=args.retries,
        check_only=args.check_only,
    )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("-" * 78)
    print(f"status          : {report['status_counts']}")
    print(f"transferred     : {report['transferred_bytes']/1e6:.1f} MB in {report['elapsed_seconds']}s")
    print(f"manifest        : {manifest_path}")
    if report["failures"]:
        print(f"FAILED          : {len(report['failures'])} file(s) — rerun to resume")
        return 1
    if args.check_only:
        missing = report["status_counts"].get("missing", 0)
        return 1 if missing else 0
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
