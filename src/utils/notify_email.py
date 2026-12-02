"""Send a Gmail SMTP alert if this run hit any failure condition. Never fails the job.

Reads output/run_status.json (written via run_status.record) plus workflow-level
signals passed as environment variables:
  GMAIL_USER            Gmail address used to authenticate and send (required to send)
  GMAIL_APP_PASSWORD    Gmail App Password (required to send; never logged)
  ALERT_EMAIL           Recipient address (falls back to GMAIL_USER if unset/empty)
  RUN_URL               Link to the GitHub Actions run
  INGEST_OUTCOME / UNDERSTAT_OUTCOME / BUILD_OUTCOME   'success' | 'failure' | 'skipped' | ''
  PREDICT_LIVE_EXIT     Exit code of the live-mode predict command
  DEMO_FALLBACK         'true' if the workflow fell back to the demo page

Clean runs (no failure conditions) exit 0 silently.

Usage: python -m src.utils.notify_email [--dry-run]
"""

import os
import smtplib
import sys
from datetime import datetime, timezone
from email.message import EmailMessage

from src.utils import run_status

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465

LABELS = {
    "tsdb_rate_limited": "TheSportsDB rate-limited (HTTP 429)",
    "tsdb_request_failed": "TheSportsDB queries failed after retries",
    "football_data_fetch_error": "football-data.co.uk fetch errors",
    "ingest_circuit_breaker": "Ingest circuit breaker tripped",
    "no_live_fixtures": "Live mode found 0 fixtures across all leagues (demo fallback)",
    "ingest_failed": "Ingest step failed",
    "build_failed": "Dataset build failed (predicted from last-known-good parquet)",
    "predict_crashed": "Live predict command crashed",
    "demo_fallback": "Workflow fell back to the demo page",
}


def collect_conditions() -> dict:
    """Merge the status file with workflow-level outcomes into {key: {count, details}}."""
    conds = dict(run_status.load())

    def add(key, detail):
        entry = conds.setdefault(key, {"count": 0, "details": []})
        entry["count"] += 1
        entry["details"].append(detail)

    if os.environ.get("INGEST_OUTCOME") == "failure" and "ingest_circuit_breaker" not in conds:
        add("ingest_failed", "ingest_match_history exited non-zero")
    if os.environ.get("BUILD_OUTCOME") in ("failure", "skipped") and os.environ.get("INGEST_OUTCOME"):
        add("build_failed", f"ingest={os.environ.get('INGEST_OUTCOME')} "
                            f"understat={os.environ.get('UNDERSTAT_OUTCOME')} "
                            f"build={os.environ.get('BUILD_OUTCOME')}")
    live_exit = os.environ.get("PREDICT_LIVE_EXIT", "")
    if live_exit not in ("", "0"):
        add("predict_crashed", f"exit code {live_exit}")
    if os.environ.get("DEMO_FALLBACK", "").lower() == "true" and "no_live_fixtures" not in conds:
        add("demo_fallback", "no predictions_*.html produced by live mode")
    return conds


def build_email(conds: dict) -> tuple[str, str]:
    """Return (subject, plain-text body) summarizing the recorded failure conditions."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    n = len(conds)
    subject = f"[Football Predictions] Run hit {n} issue{'s' if n != 1 else ''} ({now})"
    lines = [f"Football predictions run hit {n} issue{'s' if n != 1 else ''} at {now}:", ""]
    for key, entry in conds.items():
        label = LABELS.get(key, key)
        count = entry.get("count", 0)
        details = entry.get("details") or []
        line = f"- {label} (x{count})"
        if details:
            line += f" — e.g. {details[0][:200]}"
        lines.append(line)
    run_url = os.environ.get("RUN_URL", "").strip()
    if run_url:
        lines.extend(["", f"Run: {run_url}"])
    return subject, "\n".join(lines) + "\n"


def send_email(subject: str, body: str, gmail_user: str, gmail_app_password: str, recipient: str) -> None:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = gmail_user
    msg["To"] = recipient
    msg.set_content(body)

    with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=20) as smtp:
        smtp.login(gmail_user, gmail_app_password)
        smtp.send_message(msg)


def main() -> int:
    dry_run = "--dry-run" in sys.argv
    conds = collect_conditions()
    if not conds:
        return 0

    subject, body = build_email(conds)
    print("Failure conditions:", ", ".join(conds))
    print(f"Subject: {subject}")
    print(body, end="")

    if dry_run:
        print("(dry run - not sending email)")
        return 0

    gmail_user = os.environ.get("GMAIL_USER", "").strip()
    gmail_app_password = os.environ.get("GMAIL_APP_PASSWORD", "").strip()
    recipient = os.environ.get("ALERT_EMAIL", "").strip() or gmail_user

    if not gmail_user or not gmail_app_password:
        print(
            "::warning::GMAIL_USER or GMAIL_APP_PASSWORD not set - "
            "failure conditions were hit but email alert was not sent: "
            + ", ".join(conds)
        )
        return 0

    try:
        send_email(subject, body, gmail_user, gmail_app_password, recipient)
        print("Email alert sent via Gmail SMTP.")
    except Exception as exc:
        print(f"::warning::Gmail SMTP notification failed: {type(exc).__name__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
