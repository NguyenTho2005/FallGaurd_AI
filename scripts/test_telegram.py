#!/usr/bin/env python
"""Send (or dry-run) a clearly labelled [TEST] Telegram fall alert.

This script exists to verify the live Telegram path without waiting for a real fall. It
uses the production ``TelegramAlertSender`` and formatter, so the message shape and secret
redaction are the same as in the running service.

Safety defaults
---------------
- Without ``--send``, the script forces dry-run mode and never contacts Telegram.
- With ``--send``, live credentials must be present in the environment/.env, and
  ``FALLGUARD_TELEGRAM_DRY_RUN`` must be false (or explicitly overridden by the service
  config) for a real HTTP call to happen.
- Tokens and chat IDs are never printed.

Examples
--------
    python scripts/test_telegram.py                      # dry-run, no network
    python scripts/test_telegram.py --send               # real send (requires .env creds)
    FALLGUARD_TELEGRAM_DRY_RUN=false python scripts/test_telegram.py --send
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ai.config import Settings, get_settings  # noqa: E402
from ai.inference.fall_detector import EventStatus, FallEvent  # noqa: E402
from ai.logging_config import configure_logging, get_logger, mask_secrets  # noqa: E402
from backend.alerts.formatter import format_fall_alert  # noqa: E402
from backend.alerts.telegram import TelegramAlertSender  # noqa: E402

logger = get_logger(__name__)


def build_test_event(*, camera_id: str = "camera_test") -> FallEvent:
    return FallEvent(
        event_id="test-" + "0" * 28,
        timestamp="2026-01-01T00:00:00Z",
        camera_id=camera_id,
        prediction="FALL",
        confidence=0.99,
        peak_confidence=0.99,
        window_frames=8,
        status=EventStatus.DETECTED,
        source="scripts/test_telegram.py",
        note="[TEST] manual verification alert",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--send", action="store_true",
                        help="Allow a real Telegram API call when live credentials are configured")
    parser.add_argument("--camera-id", default="camera_test")
    args = parser.parse_args(argv)
    configure_logging()

    settings: Settings = get_settings()
    event = build_test_event(camera_id=args.camera_id)
    message = "[TEST] " + format_fall_alert(event)

    # Never print secrets; show config state only.
    configured = settings.telegram_configured
    print(f"telegram configured : {configured}")
    print(f"telegram dry_run    : {settings.telegram_dry_run}")
    print(f"send flag           : {args.send}")
    print(f"api base            : {settings.telegram_api_base}")

    if not args.send:
        # Force dry-run regardless of env, as the script contract promises.
        settings = Settings(**{**settings.model_dump(), "telegram_dry_run": True})
        sender = TelegramAlertSender(settings)
        result = sender.send_fall_alert(event, extra={"mode": "[TEST] dry-run"})
        print("result              : dry-run (no network call made)")
        print("message preview     :")
        # Mask just in case, though message should contain no secrets.
        print(mask_secrets("[TEST] " + result.message.splitlines()[0]))
        return 0

    if not configured:
        logger.error("Cannot --send: FALLGUARD_TELEGRAM_BOT_TOKEN / CHAT_ID are not configured.")
        return 2

    sender = TelegramAlertSender(settings)
    result = sender.send_fall_alert(event, extra={"mode": "[TEST] live verification"})
    if result.sent:
        print(f"result              : SENT (attempts={result.attempts})")
        return 0

    # Diagnostic without secrets.
    err = mask_secrets(result.error or "unknown error")
    print(f"result              : NOT SENT (dry_run={result.dry_run}, attempts={result.attempts})")
    print(f"error               : {err}")
    logger.error("Telegram test alert was not sent: %s", err)
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
