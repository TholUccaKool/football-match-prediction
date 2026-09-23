"""Post a Discord message if this run hit any failure condition. Never fails the job.

Reads output/run_status.json (written via run_status.record) plus a few
workflow-level signals passed as environment variables:
  DISCORD_WEBHOOK_URL   webhook to post to (skip with a warning if unset)
  RUN_URL               link to the Actions run
  INGEST_OUTCOME / UNDERSTAT_OUTCOME / BUILD_OUTCOME   'success' | 'failure' | 'skipped' | ''
  PREDICT_LIVE_EXIT     exit code of the live-mode predict command
  DEMO_FALLBACK         'true' if the workflow fell back to the demo page

Usage: python -m src.utils.notify_discord [--dry-run]
"""

import os
import sys
from datetime import datetime, timezone

import requests

from src.utils import run_status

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


def build_message(conds: dict) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    n = len(conds)
    lines = [f":warning: **Football predictions run hit {n} issue{'s' if n != 1 else ''}** - {now}"]
    for key, entry in conds.items():
        label = LABELS.get(key, key)
        count = entry.get("count", 0)
        details = entry.get("details") or []
        line = f"- **{label}** x{count}"
        if details:
            line += f" - e.g. `{details[0][:160]}`"
        lines.append(line)
    run_url = os.environ.get("RUN_URL")
    if run_url:
        lines.append(f"Run: {run_url}")
    msg = "\n".join(lines)
    return msg[:1990]  # Discord content limit is 2000 chars


def main() -> int:
    dry_run = "--dry-run" in sys.argv
    conds = collect_conditions()
    if not conds:
        print("No failure conditions recorded this run - no Discord notification.")
        return 0

    msg = build_message(conds)
    print("Failure conditions:", ", ".join(conds))
    print("Message:\n" + msg)

    webhook = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if dry_run:
        print("(dry run - not posting)")
        return 0
    if not webhook:
        print("::warning::DISCORD_WEBHOOK_URL not set - failure conditions were hit but not sent: "
              + ", ".join(conds))
        return 0
    try:
        resp = requests.post(webhook, json={"content": msg}, timeout=15)
        resp.raise_for_status()
        print(f"Discord notification sent (HTTP {resp.status_code}).")
    except Exception as exc:
        print(f"::warning::Discord notification failed: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
