"""Machine-readable record of failure conditions hit during a pipeline run.

Each script appends conditions to output/run_status.json (output/ is gitignored).
The workflow's "Notify Discord" step reads the file after the predict step and
posts a message only if at least one condition was recorded.

Condition keys used across the pipeline:
  tsdb_rate_limited          any HTTP 429 from TheSportsDB (even if the retry succeeded)
  tsdb_request_failed        a TheSportsDB query gave up after retries (any cause)
  football_data_fetch_error  any failed request to football-data.co.uk (fixtures.csv or history)
  ingest_circuit_breaker     ingest aborted after consecutive fetch failures
  no_live_fixtures           live mode found zero upcoming fixtures across all leagues
"""

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
STATUS_PATH = ROOT_DIR / "output" / "run_status.json"
MAX_DETAILS_PER_CONDITION = 10


def load() -> dict:
    if not STATUS_PATH.exists():
        return {}
    try:
        return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def reset() -> None:
    if STATUS_PATH.exists():
        STATUS_PATH.unlink()


def record(condition: str, detail: str = "") -> None:
    """Increment the counter for `condition` and keep the first few details."""
    status = load()
    entry = status.setdefault(condition, {"count": 0, "details": []})
    entry["count"] += 1
    if detail and len(entry["details"]) < MAX_DETAILS_PER_CONDITION:
        entry["details"].append(str(detail)[:300])
    entry["last_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
