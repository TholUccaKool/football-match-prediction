"""Fetch upcoming fixtures with odds, run trained models, and display probabilities side-by-side.

Data source (live mode): football-data.co.uk/fixtures.csv (free, updated weekly).
Demo mode (--as-of):     uses a past date from matches.parquet as a stand-in.
Models are fit on all available historical data up to the target date.
"""

import argparse
import hashlib
import html as html_mod
import io
import json
import logging
import os
import re
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)
from src.features.elo import EloRatingSystem
from src.features.engineer import _rolling_team_stats
from src.models.elo_baseline import fit_elo_calibrator
from src.models.dixon_coles import DixonColesModel
from src.models.gbm_classifier import GBMClassifier, FEATURES_MARKET_BLEND
from src.models.market_derivations import over_under, btts, correct_score_top_n, asian_handicap
from src.predict.team_mapping import TSDB_LEAGUE_IDS, _TSDB_TO_FD, _map_tsdb_team
from src.utils.io import load_config, get_processed_dir, get_raw_dir
from src.utils import run_status

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
DIV_TO_LEAGUE = {
    # Core 5
    "E0": "EPL", "SP1": "La Liga", "I1": "Serie A",
    "D1": "Bundesliga", "F1": "Ligue 1",
    # Secondary 4
    "E1": "Championship", "SP2": "Segunda Division",
    "N1": "Eredivisie", "P1": "Primeira Liga",
}
TARGET_DIVS = set(DIV_TO_LEAGUE.keys())
LEAGUE_NAMES = set(DIV_TO_LEAGUE.values())

ROOT_DIR = Path(__file__).resolve().parents[2]
SOURCE_LABELS = ["Market", "Elo", "Dixon-Coles", "XGBoost"]
OUTCOME_MAP = {0: "H", 1: "D", 2: "A"}
OUTCOME_WORDS = {"H": "Home win", "D": "Draw", "A": "Away win"}

# ── TheSportsDB fallback (league IDs & team mappings imported from src.predict.team_mapping) ──


# ── Data loading ─────────────────────────────────────────────────────────

def fetch_fixtures() -> pd.DataFrame:
    """Download the current fixtures CSV from football-data.co.uk."""
    resp = requests.get(FIXTURES_URL, headers={"User-Agent": _BROWSER_UA}, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(io.BytesIO(resp.content), encoding="utf-8-sig")
    if df.empty:
        return df
    df = df[df["Div"].isin(TARGET_DIVS)].copy()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")

    # Merge kickoff time into date so cards show real times
    if "Time" in df.columns:
        kick = df["date"] + pd.to_timedelta(
            df["Time"].fillna("23:59").astype(str).str.strip() + ":00"
        )
    else:
        kick = df["date"] + pd.Timedelta(hours=23, minutes=59)
    df["date"] = kick  # replace midnight-only with full datetime

    # Drop matches that have already kicked off (date+time < now)
    now = datetime.now()
    n_before = len(df)
    df = df[df["date"] >= now].copy()
    n_dropped = n_before - len(df)
    if n_dropped:
        logger.info("  Dropped %d already-kicked-off fixture(s)", n_dropped)
    if df.empty:
        return df

    df["league"] = df["Div"].map(DIV_TO_LEAGUE)
    df = df.rename(columns={"HomeTeam": "home_team", "AwayTeam": "away_team"})
    for src, tgt in [("AvgH", "home_odds"), ("AvgD", "draw_odds"), ("AvgA", "away_odds")]:
        fallback = src.replace("Avg", "B365")
        if src in df.columns:
            df[tgt] = pd.to_numeric(df[src], errors="coerce")
            if fallback in df.columns:
                df[tgt] = df[tgt].fillna(pd.to_numeric(df[fallback], errors="coerce"))
        elif fallback in df.columns:
            df[tgt] = pd.to_numeric(df[fallback], errors="coerce")
        else:
            df[tgt] = np.nan

    # Over/Under 2.5 odds (prefer Avg, fallback B365)
    for src, tgt in [("Avg>2.5", "over25_odds"), ("Avg<2.5", "under25_odds")]:
        fallback = src.replace("Avg", "B365")
        if src in df.columns:
            df[tgt] = pd.to_numeric(df[src], errors="coerce")
        elif fallback in df.columns:
            df[tgt] = pd.to_numeric(df[fallback], errors="coerce")
        else:
            df[tgt] = np.nan

    # Asian handicap line + odds
    if "AHh" in df.columns:
        df["ah_line"] = pd.to_numeric(df["AHh"], errors="coerce")
    else:
        df["ah_line"] = np.nan
    for src, tgt in [("AvgAHH", "ah_home_odds"), ("AvgAHA", "ah_away_odds")]:
        fallback = src.replace("Avg", "B365")
        if src in df.columns:
            df[tgt] = pd.to_numeric(df[src], errors="coerce")
        elif fallback in df.columns:
            df[tgt] = pd.to_numeric(df[fallback], errors="coerce")
        else:
            df[tgt] = np.nan

    keep = ["date", "league", "home_team", "away_team",
            "home_odds", "draw_odds", "away_odds",
            "over25_odds", "under25_odds",
            "ah_line", "ah_home_odds", "ah_away_odds"]
    return df[[c for c in keep if c in df.columns]].reset_index(drop=True)


TSDB_API_KEY = os.getenv("TSDB_API_KEY", "").strip() or "123"
TSDB_REQUEST_DELAY = 4.2 if TSDB_API_KEY == "123" else 1.0  # seconds between requests
TSDB_RETRY_WAITS = (15, 30, 60)   # backoff on HTTP 429 / 5xx, seconds


def _tsdb_get(url: str) -> dict | None:
    """GET a TheSportsDB URL with fixed pacing and backoff on 429/5xx.

    Every request (success or failure) is followed by TSDB_REQUEST_DELAY so the
    loop never bursts past the free-tier rate limit. On 429 or 5xx the request
    is retried up to len(TSDB_RETRY_WAITS) times with increasing waits.
    Returns the parsed JSON dict, or None if the request ultimately failed.
    """
    n_retries = len(TSDB_RETRY_WAITS)
    for attempt in range(n_retries + 1):
        try:
            resp = requests.get(url, headers={"User-Agent": _BROWSER_UA}, timeout=15)
        except Exception as exc:
            logger.warning("  TheSportsDB request error for %s: %s", url, exc)
            run_status.record("tsdb_request_failed", f"{url}: {exc}")
            time.sleep(TSDB_REQUEST_DELAY)
            return None

        if resp.status_code == 429 or resp.status_code >= 500:
            if resp.status_code == 429:
                run_status.record("tsdb_rate_limited", f"{url} (attempt {attempt + 1})")
            if attempt < n_retries:
                wait = TSDB_RETRY_WAITS[attempt]
                logger.warning("  TheSportsDB HTTP %d for %s - backing off %ds (retry %d/%d)",
                               resp.status_code, url, wait, attempt + 1, n_retries)
                time.sleep(wait)
                continue
            logger.warning("  TheSportsDB HTTP %d for %s - giving up after %d retries",
                           resp.status_code, url, n_retries)
            run_status.record("tsdb_request_failed", f"HTTP {resp.status_code} {url}")
            time.sleep(TSDB_REQUEST_DELAY)
            return None

        time.sleep(TSDB_REQUEST_DELAY)
        try:
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            logger.warning("  TheSportsDB bad response for %s: %s", url, exc)
            run_status.record("tsdb_request_failed", f"{url}: {exc}")
            return None
    return None


def compute_tsdb_missing_league_dates(
    fd_fixtures: pd.DataFrame,
    leagues=None,
    today=None,
    window_days: int = 7,
) -> dict:
    """Return {league: [date, ...]} for dates in the 7-day window not covered by fixtures.csv.

    - If a league has NO rows in fixtures.csv, all ``window_days`` dates are queried.
    - If a league has near-term/midweek rows in fixtures.csv (up to ``max_fd_date``),
      all later dates in the 7-day window strictly after ``max_fd_date`` are queried
      so weekend slates are never hidden by an earlier midweek match.
    """
    target_leagues = sorted(leagues if leagues is not None else LEAGUE_NAMES)
    ref_today = today or datetime.now().date()
    window_dates = [ref_today + timedelta(days=offset) for offset in range(window_days)]

    missing: dict = {}
    has_fd = fd_fixtures is not None and not fd_fixtures.empty
    for league in target_leagues:
        if league not in TSDB_LEAGUE_IDS:
            continue
        if has_fd:
            sub = fd_fixtures[fd_fixtures["league"] == league]
        else:
            sub = pd.DataFrame()

        if sub.empty:
            dates_to_query = list(window_dates)
        else:
            max_fd_date = pd.to_datetime(sub["date"]).dt.date.max()
            dates_to_query = [d for d in window_dates if d > max_fd_date]

        if dates_to_query:
            missing[league] = dates_to_query
    return missing


def merge_fixtures_prefer_fd(
    fd_fixtures: pd.DataFrame,
    tsdb_fixtures: pd.DataFrame,
) -> pd.DataFrame:
    """Concatenate football-data.co.uk and TheSportsDB fixtures, deduplicating by
    normalized ``(date, home_team, away_team)`` so ``fixtures.csv`` rows with
    bookmaker odds always take priority over ``NO ODDS`` TSDB rows.
    """
    from src.predict.backfill_archive import normalize_team_key

    frames = []
    if fd_fixtures is not None and not fd_fixtures.empty:
        f = fd_fixtures.copy()
        if "_from_tsdb" not in f.columns:
            f["_from_tsdb"] = False
        frames.append(f)
    if tsdb_fixtures is not None and not tsdb_fixtures.empty:
        t = tsdb_fixtures.copy()
        t["_from_tsdb"] = True
        frames.append(t)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined["_from_tsdb"] = combined["_from_tsdb"].fillna(False).astype(bool)
    combined["_dedup_date"] = pd.to_datetime(combined["date"]).dt.date
    combined["_dedup_home"] = combined["home_team"].map(normalize_team_key)
    combined["_dedup_away"] = combined["away_team"].map(normalize_team_key)

    # Sort False (fixtures.csv with odds) before True (TSDB no odds) so keep="first"
    # always retains bookmaker-odds rows over NO ODDS TSDB duplicates.
    combined = combined.sort_values(
        by=["_from_tsdb", "date"], ascending=[True, True], kind="mergesort"
    )
    combined = combined.drop_duplicates(
        subset=["_dedup_date", "_dedup_home", "_dedup_away"], keep="first"
    )
    combined = combined.drop(columns=["_dedup_date", "_dedup_home", "_dedup_away"])
    return combined.sort_values("date").reset_index(drop=True)


def fetch_tsdb_fixtures(
    leagues: list[str] | None = None,
    league_dates: dict | None = None,
) -> pd.DataFrame:
    """Fetch upcoming fixtures from TheSportsDB for the given leagues or (league -> dates) map.

    Uses the eventsday endpoint across the next 7 days (the free key caps
    eventsnextleague at a single event per league, so per-day queries are the
    only way to get a full matchweek). Requests are paced and retried with
    backoff via _tsdb_get so the free-tier rate limit is never exceeded.
    Returns a DataFrame with the same columns as fetch_fixtures but odds set to NaN.
    """
    today = datetime.now().date()
    if league_dates is None:
        if not leagues:
            return pd.DataFrame()
        league_dates = {
            lg: [today + timedelta(days=d) for d in range(7)]
            for lg in leagues
            if lg in TSDB_LEAGUE_IDS
        }
    if not league_dates:
        return pd.DataFrame()

    rows = []
    n_failed = 0
    total_queries = 0
    for league, days in sorted(league_dates.items()):
        tsdb_id = TSDB_LEAGUE_IDS.get(league)
        if tsdb_id is None:
            continue
        for day in days:
            total_queries += 1
            url = (f"https://www.thesportsdb.com/api/v1/json/{TSDB_API_KEY}/"
                   f"eventsday.php?d={day.isoformat()}&l={tsdb_id}")
            data = _tsdb_get(url)
            if data is None:
                n_failed += 1
                continue
            events = data.get("events") or []
            for ev in events:
                if ev.get("strStatus") != "NS":
                    continue  # skip already-played or postponed
                kick_str = ev.get("strTimestamp", "")
                try:
                    kick_dt = pd.Timestamp(kick_str)
                except Exception:
                    kick_dt = pd.Timestamp(day)
                if kick_dt < pd.Timestamp.now():
                    continue  # already kicked off
                rows.append({
                    "date": kick_dt,
                    "league": league,
                    "home_team": _map_tsdb_team(ev["strHomeTeam"]),
                    "away_team": _map_tsdb_team(ev["strAwayTeam"]),
                    "home_odds": np.nan,
                    "draw_odds": np.nan,
                    "away_odds": np.nan,
                    "_from_tsdb": True,
                })
    if n_failed:
        logger.warning("  TheSportsDB: %d of %d day-queries failed after retries",
                       n_failed, total_queries)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["_from_tsdb"] = True
    return df.drop_duplicates(subset=["date", "home_team", "away_team"]).reset_index(drop=True)


def _load_extra_odds_from_raw(target_date: pd.Timestamp) -> pd.DataFrame:
    """Load O/U 2.5 and AH odds from raw match_history parquets for a specific date."""
    raw_dir = get_raw_dir() / "match_history"
    if not raw_dir.exists():
        return pd.DataFrame()
    frames = []
    for f in sorted(raw_dir.glob("*.parquet")):
        df = pd.read_parquet(f)
        df["date"] = pd.to_datetime(df["date"])
        day_df = df[df["date"].dt.normalize() == target_date.normalize()]
        if day_df.empty:
            continue
        keep = {"date": "date", "home_team": "home_team", "away_team": "away_team"}
        # O/U 2.5 — prefer Avg, fallback B365
        for raw_col, fallback, tgt in [
            ("Avg>2.5", "B365>2.5", "over25_odds"),
            ("Avg<2.5", "B365<2.5", "under25_odds"),
        ]:
            col = raw_col if raw_col in day_df.columns else (fallback if fallback in day_df.columns else None)
            if col:
                keep[col] = tgt
        # AH
        if "AHh" in day_df.columns:
            keep["AHh"] = "ah_line"
        for raw_col, fallback, tgt in [
            ("AvgAHH", "B365AHH", "ah_home_odds"),
            ("AvgAHA", "B365AHA", "ah_away_odds"),
        ]:
            col = raw_col if raw_col in day_df.columns else (fallback if fallback in day_df.columns else None)
            if col:
                keep[col] = tgt

        sub = day_df[[c for c in keep if c in day_df.columns]].copy()
        sub = sub.rename(columns=keep)
        for c in ["over25_odds", "under25_odds", "ah_line", "ah_home_odds", "ah_away_odds"]:
            if c in sub.columns:
                sub[c] = pd.to_numeric(sub[c], errors="coerce")
        frames.append(sub)

    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, ignore_index=True)
    return result.drop_duplicates(subset=["date", "home_team", "away_team"], keep="last")


def fetch_demo_fixtures(as_of: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pull matches on a past date from matches.parquet as stand-in fixtures."""
    hist = load_historical_data()
    target = pd.Timestamp(as_of)
    day = hist[hist["date"].dt.normalize() == target].copy()
    day = day[day["league"].isin(LEAGUE_NAMES)]
    if day.empty:
        return pd.DataFrame(), pd.DataFrame()
    fx_cols = ["date", "league", "home_team", "away_team",
               "home_odds", "draw_odds", "away_odds"]
    act_cols = ["home_team", "away_team", "home_goals", "away_goals", "result"]
    fixtures = day[fx_cols].reset_index(drop=True)
    actuals = day[act_cols].reset_index(drop=True)

    # Merge extra odds from raw data
    extra = _load_extra_odds_from_raw(target)
    if not extra.empty:
        fixtures["_date_key"] = fixtures["date"].dt.normalize()
        extra["_date_key"] = pd.to_datetime(extra["date"]).dt.normalize()
        n_before = len(fixtures)
        fixtures = fixtures.merge(
            extra.drop(columns=["date"]),
            on=["_date_key", "home_team", "away_team"],
            how="left",
        )
        fixtures.drop(columns=["_date_key"], inplace=True)
        if len(fixtures) > n_before:
            fixtures = fixtures.drop_duplicates(
                subset=["date", "home_team", "away_team"], keep="first")

    return fixtures.reset_index(drop=True), actuals


def load_historical_data() -> pd.DataFrame:
    path = get_processed_dir() / "matches.parquet"
    if not path.exists():
        logger.error(f"No historical data at {path}. Run the data pipeline first.")
        sys.exit(1)
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ── Feature / model fitting ─────────────────────────────────────────────

def build_elo_and_features(matches: pd.DataFrame, cfg: dict):
    matches = matches.sort_values("date").reset_index(drop=True)
    elo_cfg = cfg.get("elo", {})
    elo = EloRatingSystem(
        k_factor=elo_cfg.get("k_factor", 20),
        home_advantage=elo_cfg.get("home_advantage", 100),
        initial_rating=elo_cfg.get("initial_rating", 1500),
    )
    home_elos, away_elos = [], []
    for _, row in matches.iterrows():
        h, a = elo.get_pre_match_ratings(row["home_team"], row["away_team"])
        home_elos.append(h)
        away_elos.append(a)
        elo.update(row["home_team"], row["away_team"],
                   int(row["home_goals"]), int(row["away_goals"]))
    matches["home_elo"] = home_elos
    matches["away_elo"] = away_elos
    matches["elo_diff"] = matches["home_elo"] - matches["away_elo"]
    team_stats = _rolling_team_stats(matches)
    home_rolling, away_rolling = [], []
    for _, row in matches.iterrows():
        ht, at, d = row["home_team"], row["away_team"], row["date"]
        for team, is_home, coll in [(ht, True, home_rolling), (at, False, away_rolling)]:
            if team in team_stats:
                td = team_stats[team]
                tm = td[(td["date"] == d) & (td["is_home"] == is_home)]
                coll.append(tm.iloc[0] if not tm.empty else pd.Series(dtype=float))
            else:
                coll.append(pd.Series(dtype=float))
    hdf = pd.DataFrame(home_rolling).reset_index(drop=True)
    adf = pd.DataFrame(away_rolling).reset_index(drop=True)
    matches["home_form_ppg"] = hdf.get("rolling_ppg", np.nan)
    matches["away_form_ppg"] = adf.get("rolling_ppg", np.nan)
    matches["home_rolling_xg_for"] = hdf.get("rolling_xg_for", np.nan)
    matches["home_rolling_xg_against"] = hdf.get("rolling_xg_against", np.nan)
    matches["away_rolling_xg_for"] = adf.get("rolling_xg_for", np.nan)
    matches["away_rolling_xg_against"] = adf.get("rolling_xg_against", np.nan)
    matches["home_rest_days"] = hdf.get("rest_days", np.nan)
    matches["away_rest_days"] = adf.get("rest_days", np.nan)
    matches["is_home"] = 1
    matches["target"] = matches["result"].map({"H": 0, "D": 1, "A": 2})
    return elo, matches, team_stats


def fit_models(train_clean: pd.DataFrame, reference_date):
    logger.info("  Fitting Elo calibrator...")
    elo_model = fit_elo_calibrator(train_clean)
    logger.info("  Fitting Dixon-Coles model...")
    dc_cutoff = train_clean["date"].max() - pd.DateOffset(months=24)
    dc_train = train_clean[train_clean["date"] >= dc_cutoff]
    dc = DixonColesModel()
    dc.fit(dc_train["home_team"].values, dc_train["away_team"].values,
           dc_train["home_goals"].values.astype(int),
           dc_train["away_goals"].values.astype(int),
           match_dates=dc_train["date"].values, reference_date=reference_date)
    logger.info("  Fitting XGBoost (market-blend)...")
    xgb_train = train_clean.dropna(subset=FEATURES_MARKET_BLEND + ["target"])
    xgb_model = GBMClassifier(feature_cols=FEATURES_MARKET_BLEND)
    xgb_model.train(xgb_train)
    return elo_model, dc, xgb_model


def compute_fixture_features(fixtures: pd.DataFrame, elo: EloRatingSystem,
                             team_stats: dict) -> pd.DataFrame:
    rows = []
    for _, fx in fixtures.iterrows():
        ht, at = fx["home_team"], fx["away_team"]
        h_elo, a_elo = elo.get_rating(ht), elo.get_rating(at)
        feat = {"home_elo": h_elo, "away_elo": a_elo, "elo_diff": h_elo - a_elo,
                "is_home": 1, "home_odds": fx["home_odds"],
                "draw_odds": fx["draw_odds"], "away_odds": fx["away_odds"]}
        for team, pfx in [(ht, "home"), (at, "away")]:
            if team in team_stats:
                ts = team_stats[team].iloc[-1]
                feat[f"{pfx}_form_ppg"] = ts.get("rolling_ppg", np.nan)
                feat[f"{pfx}_rolling_xg_for"] = ts.get("rolling_xg_for", np.nan)
                feat[f"{pfx}_rolling_xg_against"] = ts.get("rolling_xg_against", np.nan)
                ld = ts.get("date")
                feat[f"{pfx}_rest_days"] = (
                    (fx["date"] - pd.Timestamp(ld)).days if pd.notna(ld) else np.nan)
            else:
                for s in ("form_ppg", "rolling_xg_for", "rolling_xg_against", "rest_days"):
                    feat[f"{pfx}_{s}"] = np.nan
        rows.append(feat)
    return pd.DataFrame(rows)


# ── Compute predictions + consensus ──────────────────────────────────────

def _consensus_pick(m):
    """Return the consensus outcome name for a match using team names."""
    code = m["consensus"]["pick"]
    if code == "H":
        return f"{m['home_team']} to win"
    elif code == "A":
        return f"{m['away_team']} to win"
    return "Draw"


def _agreement_text(m):
    """Return a short string describing source agreement."""
    con = m["consensus"]
    n = con.get("n_sources", 4)
    no_mkt = con.get("no_market", False)
    suffix = f" — {n} sources, no market" if no_mkt else ""
    if con["unanimous"]:
        return f"all sources agree{suffix}"
    # Count per-source top picks
    counts = {"H": 0, "D": 0, "A": 0}
    for src in SOURCE_LABELS:
        p = m["probs"][src]
        if not np.any(np.isnan(p)):
            counts[OUTCOME_MAP[int(np.argmax(p))]] += 1
    parts = []
    for code, label in [("H", "Home"), ("D", "Draw"), ("A", "Away")]:
        if counts[code] > 0:
            parts.append(f"{counts[code]} {label}")
    return "sources split: " + ", ".join(parts) + suffix


def _best_secondary_pick(m):
    """Return the best secondary-market pick for a match, or None.

    Returns dict with keys: market, pick_text, prob, tag.
    """
    candidates = _secondary_candidates(m)
    if not candidates:
        return None
    best = max(candidates, key=lambda x: x[2])
    return {"market": best[0], "pick_text": best[1], "prob": best[2], "tag": best[3]}


def _secondary_candidates(m):
    """Return list of (market, pick_text, prob, tag) for all secondary markets."""
    candidates = []

    if "over_under" in m:
        ou = m["over_under"]
        p_over, p_under = ou["model_over"], ou["model_under"]
        if p_over >= p_under:
            candidates.append(("O/U", "Over 2.5 goals", p_over, ""))
        else:
            candidates.append(("O/U", "Under 2.5 goals", p_under, ""))

    if "btts" in m:
        b = m["btts"]
        if b["yes"] >= b["no"]:
            candidates.append(("BTTS", "Both teams to score", b["yes"], "(unvalidated)"))
        else:
            candidates.append(("BTTS", "One or both teams kept clean", b["no"], "(unvalidated)"))

    if "asian_handicap" in m:
        ah = m["asian_handicap"]
        line = ah["line"]
        line_str = f"{line:+.2g}" if line != 0 else "0"
        if ah["home_cover"] >= ah["home_lose"]:
            candidates.append(("AH", f"{m['home_team']} covers AH {line_str}", ah["home_cover"], ""))
        else:
            candidates.append(("AH", f"{m['away_team']} covers AH {line_str}", ah["home_lose"], ""))

    return candidates


def _best_overall_pick(m):
    """Return the single highest-confidence pick across ALL markets (H/D/A + O/U + BTTS + AH).

    Returns dict with keys: market, pick_text, prob, tag.
    """
    # H/D/A consensus pick
    candidates = []
    con = m["consensus"]
    pct = con["avg_pct"]
    candidates.append(("1X2", _consensus_pick(m), pct, ""))

    # Secondary markets
    candidates.extend(_secondary_candidates(m))

    best = max(candidates, key=lambda x: x[2])
    return {"market": best[0], "pick_text": best[1], "prob": best[2], "tag": best[3]}


def compute_all_predictions(fixtures, fx_features, elo_model, dc, xgb_model, actuals=None):
    """Return list of dicts, one per match, with all probabilities and consensus."""
    show_actuals = actuals is not None and not actuals.empty
    results = []
    for i in range(len(fixtures)):
        fx = fixtures.iloc[i]
        feat = fx_features.iloc[i:i + 1]
        is_tsdb = bool(fx.get("_from_tsdb", False))

        odds_ok = all(pd.notna(fx[c]) for c in ["home_odds", "draw_odds", "away_odds"])
        if odds_ok:
            raw = np.array([1 / fx["home_odds"], 1 / fx["draw_odds"], 1 / fx["away_odds"]])
            mkt = raw / raw.sum()
        else:
            mkt = np.array([np.nan, np.nan, np.nan])

        try:
            elo_p = elo_model.predict_proba(feat[["elo_diff"]].values)[0]
        except Exception:
            elo_p = np.array([np.nan, np.nan, np.nan])

        try:
            dc_p = np.array(dc.predict_proba(fx["home_team"], fx["away_team"]))
        except KeyError:
            dc_p = np.array([np.nan, np.nan, np.nan])

        # Skip XGBoost market-blend for TSDB fixtures (no odds to blend with)
        if is_tsdb:
            xgb_p = np.array([np.nan, np.nan, np.nan])
        else:
            try:
                xgb_p = xgb_model.predict_proba(feat)[0]
            except Exception:
                xgb_p = np.array([np.nan, np.nan, np.nan])

        all_probs = [mkt, elo_p, dc_p, xgb_p]

        # Consensus: average across sources that have valid values
        valid = [p for p in all_probs if not np.any(np.isnan(p))]
        n_sources = len(valid)
        if valid:
            avg = np.mean(valid, axis=0)
            pick_idx = int(np.argmax(avg))
            pick_code = OUTCOME_MAP[pick_idx]
            avg_pct = avg[pick_idx]
            individual_picks = [OUTCOME_MAP[int(np.argmax(p))] for p in valid]
            unanimous = len(set(individual_picks)) == 1
        else:
            pick_code = "H"
            avg_pct = 0.0
            unanimous = False

        entry = {
            "home_team": fx["home_team"], "away_team": fx["away_team"],
            "date": fx["date"], "league": fx["league"],
            "probs": {"Market": mkt, "Elo": elo_p, "Dixon-Coles": dc_p, "XGBoost": xgb_p},
            "consensus": {"pick": pick_code, "avg_pct": avg_pct, "unanimous": unanimous,
                          "n_sources": n_sources, "no_market": is_tsdb},
        }

        # ── Secondary markets from Dixon-Coles scoreline grid ──
        try:
            grid = dc.predict_scoreline_matrix(fx["home_team"], fx["away_team"])

            # Over/Under 2.5
            p_over, p_under = over_under(grid, 2.5)
            ou_mkt = {}
            if "over25_odds" in fx.index and pd.notna(fx.get("over25_odds")) and pd.notna(fx.get("under25_odds")):
                raw_ou = np.array([1 / fx["over25_odds"], 1 / fx["under25_odds"]])
                norm_ou = raw_ou / raw_ou.sum()
                ou_mkt = {"over": float(norm_ou[0]), "under": float(norm_ou[1])}
            entry["over_under"] = {
                "model_over": p_over, "model_under": p_under,
                "market": ou_mkt,
            }

            # BTTS (no market odds available — football-data.co.uk doesn't track BTTS)
            p_btts_yes, p_btts_no = btts(grid)
            entry["btts"] = {"yes": p_btts_yes, "no": p_btts_no}

            # Correct score top 5
            entry["correct_score"] = correct_score_top_n(grid, n=5)

            # Asian handicap — only if a line is present in the data
            ah_line_val = fx.get("ah_line") if "ah_line" in fx.index else None
            if pd.notna(ah_line_val):
                ah_line_val = float(ah_line_val)
                p_cover, p_push, p_lose = asian_handicap(grid, ah_line_val, side="home")
                ah_mkt = {}
                if pd.notna(fx.get("ah_home_odds")) and pd.notna(fx.get("ah_away_odds")):
                    # AH odds are 2-way (push returns stake), devig by normalising
                    raw_ah = np.array([1 / fx["ah_home_odds"], 1 / fx["ah_away_odds"]])
                    norm_ah = raw_ah / raw_ah.sum()
                    ah_mkt = {"home_cover": float(norm_ah[0]), "away_cover": float(norm_ah[1])}
                entry["asian_handicap"] = {
                    "line": ah_line_val,
                    "home_cover": p_cover, "push": p_push, "home_lose": p_lose,
                    "market": ah_mkt,
                }
        except KeyError:
            pass  # DC doesn't know one of the teams

        if show_actuals:
            act = actuals.iloc[i]
            entry["actual"] = {
                "home_goals": int(act["home_goals"]),
                "away_goals": int(act["away_goals"]),
                "result": act["result"],
            }
        results.append(entry)
    return results


# ── Terminal output ──────────────────────────────────────────────────────

def _fmt_pct(v):
    return f"{v * 100:.1f}%" if pd.notna(v) else "  -  "


def render_terminal(predictions, demo_mode):
    """Print top picks summary + stacked per-match blocks grouped by league."""
    # Top picks section
    ranked = sorted(predictions, key=lambda m: m["consensus"]["avg_pct"], reverse=True)
    print(f"\n{'━' * 64}")
    print("  TOP PICKS THIS ROUND (by consensus probability)")
    print(f"{'━' * 64}")
    for i, m in enumerate(ranked, 1):
        pick_text = _consensus_pick(m)
        pct = m["consensus"]["avg_pct"] * 100
        matchup = f"{m['home_team']} v {m['away_team']}"
        tag = "unanimous" if m["consensus"]["unanimous"] else "split"
        print(f"  {i:>2}. {pick_text:<28} ({matchup}) — {pct:.1f}% [{tag}]")

    # Other Markets section
    secondary_picks = []
    for m in predictions:
        pick = _best_secondary_pick(m)
        if pick:
            secondary_picks.append((m, pick))
    if secondary_picks:
        secondary_picks.sort(key=lambda x: x[1]["prob"], reverse=True)
        print(f"\n{'━' * 64}")
        print("  OTHER MARKETS THIS ROUND (O/U, BTTS, Asian Handicap)")
        print(f"{'━' * 64}")
        print("  Note: these run ~7pp overconfident on average (stated ~65%,")
        print("  actual ~58% in 8-season backtest). Directionally useful,")
        print("  not literally accurate. BTTS is unvalidated against odds.")
        for i, (m, pick) in enumerate(secondary_picks, 1):
            matchup = f"{m['home_team']} v {m['away_team']}"
            tag = f" {pick['tag']}" if pick["tag"] else ""
            print(f"  {i:>2}. [{pick['market']}] {pick['pick_text']:<30}"
                  f" ({matchup}) — {pick['prob']*100:.1f}%{tag}")

    # Per-league blocks
    by_league = {}
    for m in predictions:
        by_league.setdefault(m["league"], []).append(m)

    for league in sorted(by_league):
        print(f"\n{'━' * 64}")
        print(f"  {league}")
        print(f"{'━' * 64}")

        for m in by_league[league]:
            title = f"{m['home_team']} vs {m['away_team']}"
            date_str = m["date"].strftime("%Y-%m-%d")
            print(f"\n  {title:<48} {date_str}")

            no_mkt = m["consensus"].get("no_market", False)
            if no_mkt:
                print("    [Schedule from backup source — no market odds available]")

            # Consensus headline
            pick_text = _consensus_pick(m)
            pct = m["consensus"]["avg_pct"] * 100
            agree = _agreement_text(m)
            print(f"    >>> Model favors: {pick_text} — {pct:.1f}% avg ({agree})")

            active_sources = [s for s in SOURCE_LABELS
                              if not (no_mkt and s in ("Market", "XGBoost"))]
            for src in active_sources:
                p = m["probs"][src]
                h, d, a = _fmt_pct(p[0]), _fmt_pct(p[1]), _fmt_pct(p[2])
                print(f"    {src:<14} Home {h:>6}   Draw {d:>6}   Away {a:>6}")

            # ── Secondary markets ──
            if "over_under" in m:
                ou = m["over_under"]
                model_str = f"Over {ou['model_over']*100:.1f}%  Under {ou['model_under']*100:.1f}%"
                if ou["market"]:
                    mkt_str = (f"  (Market: Over {ou['market']['over']*100:.1f}%"
                               f"  Under {ou['market']['under']*100:.1f}%)")
                else:
                    mkt_str = ""
                print(f"    {'O/U 2.5':<14} {model_str}{mkt_str}")

            if "btts" in m:
                b = m["btts"]
                print(f"    {'BTTS':<14} Yes {b['yes']*100:.1f}%  No {b['no']*100:.1f}%"
                      f"  (model only — no market odds available)")

            if "correct_score" in m:
                scores = m["correct_score"]
                parts = [f"{s}: {p*100:.1f}%" for s, p in scores]
                print(f"    {'Top scores':<14} {', '.join(parts)}")

            if "asian_handicap" in m:
                ah = m["asian_handicap"]
                line = ah["line"]
                line_str = f"{line:+.2g}" if line != 0 else "0"
                model_str = (f"Home covers {ah['home_cover']*100:.1f}%"
                             f"  Push {ah['push']*100:.1f}%"
                             f"  Loses {ah['home_lose']*100:.1f}%")
                if ah["market"]:
                    mkt_str = (f"  (Market: Home {ah['market']['home_cover']*100:.1f}%"
                               f"  Away {ah['market']['away_cover']*100:.1f}%)")
                else:
                    mkt_str = ""
                print(f"    {'AH ' + line_str:<14} {model_str}{mkt_str}")

            if "actual" in m:
                act = m["actual"]
                print(f"    {'Result':<14} {act['home_goals']}-{act['away_goals']}"
                      f" ({OUTCOME_WORDS[act['result']]})")


# ── HTML output ("The Second Opinion" — FotMob-style dark UI) ────────────

_LEAGUE_DISPLAY = {
    "EPL": "England - Premier League",
    "La Liga": "Spain - La Liga",
    "Serie A": "Italy - Serie A",
    "Bundesliga": "Germany - Bundesliga",
    "Ligue 1": "France - Ligue 1",
    "Championship": "England - Championship",
    "Segunda Division": "Spain - Segunda División",
    "Eredivisie": "Netherlands - Eredivisie",
    "Primeira Liga": "Portugal - Primeira Liga",
}

_SHIELD_PALETTE = [
    ("#1e3a5f", "#60a5fa"),
    ("#3b1d5a", "#c084fc"),
    ("#164e3b", "#34d399"),
    ("#5c2415", "#fb923c"),
    ("#4c1d24", "#f87171"),
    ("#1e3a4c", "#38bdf8"),
    ("#3f3a14", "#facc15"),
    ("#2d2a55", "#818cf8"),
    ("#14453d", "#2dd4bf"),
    ("#4a1d3f", "#f472b6"),
]


def _team_monogram(name: str) -> str:
    """Derive a crisp 3-letter uppercase monogram from a team name."""
    cleaned = re.sub(r"[^A-Za-z0-9\s']", "", name).strip()
    tokens = [t for t in cleaned.split() if t.upper() not in {"FC", "SC", "SV", "AS", "RC", "CF", "CD", "UD", "AC", "SS", "US", "AFC", "VFB", "VFL", "TSG", "OGC", "PEC", "ADO", "NEC", "RKC"}]
    if not tokens:
        tokens = cleaned.split() or [name]
    if len(tokens) == 1:
        code = re.sub(r"[^A-Za-z0-9]", "", tokens[0])[:3]
    elif len(tokens) == 2:
        a = re.sub(r"[^A-Za-z0-9]", "", tokens[0])
        b = re.sub(r"[^A-Za-z0-9]", "", tokens[1])
        code = (a[:1] + b[:2]) if len(b) >= 2 else (a[:2] + b[:1])
    else:
        code = "".join(re.sub(r"[^A-Za-z0-9]", "", t)[:1] for t in tokens[:3])
    return (code or "TM").upper()[:3]


def _team_shield_svg(name: str) -> str:
    """Generate a self-contained geometric 3-letter SVG monogram shield."""
    digest = int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8], 16)
    fill, stroke = _SHIELD_PALETTE[digest % len(_SHIELD_PALETTE)]
    mono = html_mod.escape(_team_monogram(name))
    return (
        f'<svg class="team-shield" viewBox="0 0 28 30" width="24" height="26" '
        f'aria-hidden="true" focusable="false">'
        f'<path d="M14 1.5L25.5 5.5V15.2C25.5 21.8 20.6 26.4 14 28.5C7.4 26.4 2.5 21.8 2.5 15.2V5.5L14 1.5Z" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.35" stroke-linejoin="round"/>'
        f'<text x="14" y="17.5" text-anchor="middle" fill="#F4F4F5" '
        f'font-size="8.2" font-weight="700" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif" '
        f'letter-spacing="0.4">{mono}</text>'
        f'</svg>'
    )


_HTML_CSS = """\
:root {
  --bg: #09090B;
  --card: #161618;
  --surface: #1C1C20;
  --surface-hover: #222227;
  --border: #262629;
  --border-strong: #323238;
  --text: #F4F4F5;
  --text-sec: #A1A1AA;
  --text-muted: #71717A;
  --accent: #22C55E;
  --accent-soft: rgba(34, 197, 94, 0.14);
  --blue: #3B82F6;
  --slate: #64748B;
  --rose: #EF4444;
  --amber: #F59E0B;
  --amber-soft: rgba(245, 158, 11, 0.14);
  --indigo: #818CF8;
}
* { margin: 0; padding: 0; box-sizing: border-box; }
html, body { background: var(--bg); color: var(--text); }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Helvetica, Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
  line-height: 1.45;
  min-height: 100vh;
}
.tnum { font-variant-numeric: tabular-nums; }
.container { max-width: 860px; margin: 0 auto; padding: 0 14px 96px 14px; }

/* ── Sticky Header ── */
.site-header {
  position: sticky;
  top: 0;
  z-index: 40;
  background: rgba(9, 9, 11, 0.92);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border);
  margin-bottom: 16px;
}
.header-inner { max-width: 860px; margin: 0 auto; padding: 12px 14px 8px 14px; }
.header-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.brand-block { display: flex; flex-direction: column; gap: 2px; }
.brand-title {
  font-size: 1.15rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--text);
  display: flex;
  align-items: center;
  gap: 8px;
}
.brand-dot {
  width: 8px; height: 8px; border-radius: 999px;
  background: var(--accent);
  box-shadow: 0 0 8px rgba(34, 197, 94, 0.6);
  display: inline-block;
}
.brand-meta { font-size: 0.74rem; color: var(--text-muted); }

/* ── Archive Nav ── */
.archive-nav {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 0.78rem;
}
.archive-nav-link {
  color: var(--text-sec);
  text-decoration: none;
  padding: 4px 9px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--card);
  font-weight: 500;
  transition: border-color 0.15s, color 0.15s, background 0.15s;
  white-space: nowrap;
}
.archive-nav-link:hover { border-color: var(--border-strong); color: var(--text); background: var(--surface); }
.archive-nav-link.disabled { opacity: 0.35; pointer-events: none; }
.archive-nav-current {
  color: var(--text);
  font-weight: 600;
  padding: 4px 8px;
  font-size: 0.78rem;
  white-space: nowrap;
}
.archive-banner {
  background: var(--amber-soft);
  border: 1px solid rgba(245, 158, 11, 0.38);
  color: #FDE68A;
  border-radius: 10px;
  padding: 9px 14px;
  margin: 0 0 14px 0;
  font-size: 0.82rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}
.archive-banner a { color: #FBBF24; font-weight: 600; text-decoration: none; }
.archive-banner a:hover { text-decoration: underline; }

/* ── Date Tabs ── */
.date-tabs {
  display: flex;
  gap: 6px;
  overflow-x: auto;
  padding: 10px 0 4px 0;
  -webkit-overflow-scrolling: touch;
  scrollbar-width: none;
}
.date-tabs::-webkit-scrollbar { display: none; }
.date-tab {
  flex-shrink: 0;
  padding: 6px 13px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--text-sec);
  font-size: 0.8rem;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.15s;
  white-space: nowrap;
}
.date-tab:hover { border-color: var(--border-strong); color: var(--text); }
.date-tab.active {
  background: var(--text);
  color: var(--bg);
  border-color: var(--text);
  font-weight: 600;
}
.date-tab .tab-cnt { opacity: 0.65; margin-left: 3px; font-size: 0.74rem; }

/* ── Demo Banner ── */
.demo-banner {
  background: var(--amber-soft);
  border: 1px solid rgba(245, 158, 11, 0.45);
  color: #FDE68A;
  border-radius: 10px;
  padding: 10px 14px;
  margin-bottom: 14px;
  font-size: 0.83rem;
  display: flex;
  align-items: center;
  gap: 8px;
}
.demo-pill {
  background: var(--amber);
  color: #09090B;
  font-weight: 700;
  font-size: 0.68rem;
  padding: 2px 6px;
  border-radius: 4px;
  letter-spacing: 0.04em;
  flex-shrink: 0;
}

/* ── Filter Bar ── */
.filter-bar { display: flex; flex-direction: column; gap: 8px; margin-bottom: 16px; }
.pill-row {
  display: flex;
  gap: 6px;
  overflow-x: auto;
  scrollbar-width: none;
  align-items: center;
  padding-bottom: 2px;
}
.pill-row::-webkit-scrollbar { display: none; }
.filter-pill {
  flex-shrink: 0;
  padding: 5px 12px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--text-sec);
  font-size: 0.77rem;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.15s;
  white-space: nowrap;
}
.filter-pill:hover { border-color: var(--border-strong); color: var(--text); }
.filter-pill.active {
  background: var(--surface);
  color: var(--text);
  border-color: var(--accent);
}
.mode-pill.active {
  background: var(--accent-soft);
  color: #86EFAC;
  border-color: rgba(34, 197, 94, 0.45);
}
.overconf-badge {
  display: none;
  align-items: center;
  gap: 5px;
  font-size: 0.72rem;
  font-weight: 600;
  color: #FCD34D;
  background: var(--amber-soft);
  border: 1px solid rgba(245, 158, 11, 0.4);
  padding: 3px 9px;
  border-radius: 999px;
  white-space: nowrap;
}
.overconf-badge.visible { display: inline-flex; }

/* ── Mode Summary Strip (shown for 1X2 / All Markets mode) ── */
.mode-panel {
  display: none;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 14px;
  margin-bottom: 16px;
}
.mode-panel.visible { display: block; }
.mode-panel-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
  flex-wrap: wrap;
}
.mode-panel-title { font-size: 0.85rem; font-weight: 600; color: var(--text); }
.mode-panel-note { font-size: 0.75rem; color: var(--text-sec); margin-bottom: 10px; line-height: 1.45; }
.pick-strip-list { list-style: none; display: flex; flex-direction: column; gap: 6px; }
.pick-strip-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 7px 10px;
  border-radius: 8px;
  background: var(--surface);
  border: 1px solid var(--border);
  font-size: 0.8rem;
  cursor: pointer;
  transition: border-color 0.15s;
}
.pick-strip-item:hover { border-color: var(--border-strong); }
.pick-strip-left { display: flex; align-items: center; gap: 8px; min-width: 0; }
.pick-strip-match { color: var(--text-muted); font-size: 0.74rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pick-strip-right { display: flex; align-items: center; gap: 6px; flex-shrink: 0; font-weight: 600; }
.mkt-chip {
  font-size: 0.65rem; font-weight: 700; padding: 2px 6px; border-radius: 4px;
  letter-spacing: 0.03em; flex-shrink: 0;
}
.mkt-1x2 { background: rgba(59, 130, 246, 0.2); color: #93C5FD; }
.mkt-ou { background: rgba(245, 158, 11, 0.2); color: #FCD34D; }
.mkt-btts { background: rgba(34, 197, 94, 0.2); color: #86EFAC; }
.mkt-ah { background: rgba(129, 140, 248, 0.2); color: #C7D2FE; }

/* ── Date Groups & League Cards ── */
.date-group { display: none; }
.date-group.active { display: block; }
.league-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  overflow: hidden;
  margin-bottom: 14px;
}
.league-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 10px 14px;
  background: #121214;
  border-bottom: 1px solid var(--border);
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--text-sec);
  letter-spacing: 0.01em;
}
.league-cnt { font-size: 0.72rem; color: var(--text-muted); font-weight: 500; }

/* ── Zero-Clutter Match Row ── */
.match-row-wrap { border-bottom: 1px solid var(--border); }
.match-row-wrap:last-child { border-bottom: none; }
.match-row {
  display: grid;
  grid-template-columns: 1fr auto 1fr 20px;
  align-items: center;
  gap: 10px;
  padding: 13px 14px;
  cursor: pointer;
  user-select: none;
  transition: background 0.14s;
}
.match-row:hover { background: var(--surface-hover); }
.match-row-wrap.open .match-row { background: var(--surface); }
.team-side {
  display: flex;
  align-items: center;
  gap: 9px;
  min-width: 0;
}
.team-side.home { justify-content: flex-end; text-align: right; }
.team-side.away { justify-content: flex-start; text-align: left; }
.team-name {
  font-size: 0.88rem;
  font-weight: 500;
  color: var(--text);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.team-shield { flex-shrink: 0; display: block; }
.kickoff-cell {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  min-width: 56px;
}
.kickoff-time {
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--text-sec);
}
.day-offset-badge {
  font-size: 0.62rem;
  font-weight: 600;
  color: var(--text-muted);
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 0 4px;
  margin-top: 2px;
}
.chevron {
  width: 16px; height: 16px;
  color: var(--text-muted);
  transition: transform 0.2s ease, color 0.15s;
  justify-self: end;
}
.match-row-wrap.open .chevron { transform: rotate(180deg); color: var(--text); }

/* ── Click-to-Reveal Probability Drawer ── */
.match-drawer {
  display: none;
  background: #111113;
  border-top: 1px solid var(--border);
  padding: 16px 14px 18px 14px;
}
.match-row-wrap.open .match-drawer { display: block; }
.drawer-grid { display: flex; flex-direction: column; gap: 14px; }
.drawer-block {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 13px;
}
.block-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 10px;
  flex-wrap: wrap;
}
.block-title {
  font-size: 0.74rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text-sec);
}
.no-odds-pill {
  font-size: 0.68rem;
  font-weight: 600;
  color: #FCD34D;
  background: var(--amber-soft);
  border: 1px solid rgba(245, 158, 11, 0.35);
  padding: 2px 8px;
  border-radius: 999px;
}
.agree-pill {
  font-size: 0.7rem;
  color: var(--text-sec);
  background: var(--surface);
  border: 1px solid var(--border);
  padding: 2px 8px;
  border-radius: 999px;
}

/* Block 1: 1X2 Bar + Table */
.prob-bar-3 {
  display: flex;
  height: 26px;
  border-radius: 6px;
  overflow: hidden;
  gap: 2px;
  margin-bottom: 10px;
}
.pseg {
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 0.72rem;
  font-weight: 600;
  color: #fff;
  min-width: 34px;
  white-space: nowrap;
  padding: 0 4px;
}
.pseg-h { background: #2563EB; }
.pseg-d { background: #52525B; }
.pseg-a { background: #DC2626; }
.prob-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.78rem;
}
.prob-table th {
  text-align: right;
  font-weight: 600;
  color: var(--text-muted);
  font-size: 0.7rem;
  padding: 4px 6px 6px 6px;
  border-bottom: 1px solid var(--border);
}
.prob-table th:first-child, .prob-table td:first-child { text-align: left; padding-left: 2px; }
.prob-table td {
  text-align: right;
  padding: 5px 6px;
  color: var(--text-sec);
  border-bottom: 1px solid rgba(38, 38, 41, 0.6);
}
.prob-table tr:last-child td { border-bottom: none; }
.prob-table tr.row-consensus td { color: var(--text); font-weight: 600; background: rgba(255,255,255,0.03); }
.prob-table tr.row-edge td { font-weight: 600; }
.edge-pos { color: #4ADE80 !important; }
.edge-neg { color: #F87171 !important; }
.edge-flat { color: var(--text-muted) !important; }

/* Block 2: Derived Markets */
.derived-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 10px;
}
.derived-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 9px 10px;
}
.derived-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  margin-bottom: 6px;
}
.derived-name { font-size: 0.75rem; font-weight: 600; color: var(--text); }
.unval-tag {
  font-size: 0.64rem;
  font-weight: 600;
  color: #FCD34D;
  background: var(--amber-soft);
  border: 1px solid rgba(245, 158, 11, 0.35);
  padding: 1px 6px;
  border-radius: 4px;
  white-space: nowrap;
}
.two-bar {
  display: flex;
  height: 20px;
  border-radius: 5px;
  overflow: hidden;
  gap: 2px;
  margin-bottom: 5px;
}
.two-bar .pseg { font-size: 0.68rem; min-width: 28px; }
.seg-over { background: #D97706; }
.seg-under { background: #4F46E5; }
.seg-yes { background: #16A34A; }
.seg-no { background: #DC2626; }
.seg-cover { background: #2563EB; }
.seg-push { background: #52525B; }
.seg-lose { background: #DC2626; }
.derived-sub { font-size: 0.71rem; color: var(--text-muted); }

/* Block 3: Top 5 Correct Scorelines */
.score-pills { display: flex; flex-wrap: wrap; gap: 7px; }
.score-pill {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 5px 10px;
  font-size: 0.78rem;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.score-pill strong { color: var(--text); font-weight: 700; }
.score-pill span { color: var(--text-sec); font-size: 0.74rem; }

/* Block 4: Second-Opinion Pick Comparison */
.compare-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px;
}
.compare-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
}
.compare-label {
  font-size: 0.68rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-muted);
  margin-bottom: 4px;
}
.compare-pick { font-size: 0.88rem; font-weight: 700; color: var(--text); margin-bottom: 3px; }
.compare-meta { font-size: 0.73rem; color: var(--text-sec); display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.actual-strip {
  margin-top: 10px;
  padding: 7px 10px;
  border-radius: 7px;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid var(--border);
  font-size: 0.78rem;
  color: var(--text-sec);
}
.actual-strip strong { color: var(--text); }

/* ── Archive Backfill & Forward-Test Tracker ── */
.ft-score {
  display: inline-block;
  font-size: 0.78rem;
  font-weight: 700;
  color: #86EFAC;
  background: var(--accent-soft);
  border: 1px solid rgba(34, 197, 94, 0.35);
  border-radius: 6px;
  padding: 2px 7px;
  white-space: nowrap;
  letter-spacing: 0.01em;
}
.outcome-badge {
  display: inline-flex;
  align-items: center;
  font-size: 0.64rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  padding: 1px 6px;
  border-radius: 4px;
  text-transform: uppercase;
  vertical-align: middle;
}
.outcome-hit {
  background: rgba(34, 197, 94, 0.18);
  color: #4ADE80;
  border: 1px solid rgba(34, 197, 94, 0.4);
}
.outcome-miss {
  background: rgba(239, 68, 68, 0.18);
  color: #F87171;
  border: 1px solid rgba(239, 68, 68, 0.4);
}
.outcome-push {
  background: rgba(148, 163, 184, 0.18);
  color: #CBD5E1;
  border: 1px solid rgba(148, 163, 184, 0.4);
}
.forward-test-banner {
  background: var(--card);
  border: 1px solid var(--border-strong);
  border-left: 3px solid var(--accent);
  color: var(--text);
  border-radius: 10px;
  padding: 11px 14px;
  margin: 0 0 14px 0;
  font-size: 0.8rem;
  line-height: 1.45;
}
.ft-banner-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 6px;
}
.ft-banner-title { font-weight: 700; font-size: 0.84rem; color: var(--text); }
.ft-banner-count { font-size: 0.74rem; color: var(--text-sec); }
.ft-banner-stats {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 18px;
  font-size: 0.79rem;
  color: #E4E4E7;
  margin-bottom: 5px;
}
.ft-banner-caveat { font-size: 0.72rem; color: var(--text-sec); }

/* ── Full-Weight Calibration & Market Reality Card ── */
.calibration-card {
  margin-top: 24px;
  background: var(--card);
  border: 1px solid var(--border-strong);
  border-left: 3px solid var(--amber);
  border-radius: 12px;
  padding: 16px 18px;
}
.calibration-title {
  font-size: 0.92rem;
  font-weight: 700;
  color: var(--text);
  margin-bottom: 8px;
  display: flex;
  align-items: center;
  gap: 8px;
}
.calibration-list {
  list-style: none;
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
  gap: 10px;
  margin-top: 10px;
}
.cal-item {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
  font-size: 0.79rem;
  color: var(--text-sec);
  line-height: 1.45;
}
.cal-item strong { color: var(--text); display: block; margin-bottom: 2px; font-size: 0.8rem; }

/* ── Commercial-Ready 18+ Footer ── */
.site-footer {
  margin-top: 22px;
  padding-top: 16px;
  border-top: 1px solid var(--border);
  font-size: 0.75rem;
  color: var(--text-muted);
  display: flex;
  flex-direction: column;
  gap: 8px;
  line-height: 1.5;
}
.footer-top { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.age-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 0.7rem;
  font-weight: 800;
  color: var(--text);
  border: 1.5px solid var(--text-sec);
  border-radius: 999px;
  padding: 1px 7px;
}
.footer-heading { font-weight: 600; color: var(--text-sec); }

.empty-state {
  text-align: center;
  padding: 32px 16px;
  color: var(--text-muted);
  font-size: 0.85rem;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
}

/* ── Second-Opinion Slip Generator (Auto-Slips) ── */
.slip-gen-card {
  background: var(--card);
  border: 1px solid var(--border-strong);
  border-radius: 12px;
  padding: 13px 14px;
  margin-bottom: 16px;
}
.slip-gen-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 9px;
}
.slip-gen-title {
  font-size: 0.88rem;
  font-weight: 700;
  color: var(--text);
  display: flex;
  align-items: center;
  gap: 7px;
}
.slip-gen-sub {
  font-size: 0.72rem;
  color: var(--text-muted);
  font-weight: 500;
}
.slip-gen-controls {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  margin-bottom: 11px;
}
.slip-mode-btn {
  padding: 5px 10px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text-sec);
  font-size: 0.74rem;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.15s;
}
.slip-mode-btn:hover { border-color: var(--border-strong); color: var(--text); }
.slip-mode-btn.active {
  background: var(--accent-soft);
  color: #86EFAC;
  border-color: rgba(34, 197, 94, 0.45);
}
.slip-mode-btn.active.warn-mode {
  background: var(--amber-soft);
  color: #FCD34D;
  border-color: rgba(245, 158, 11, 0.45);
}
.slip-btts-toggle {
  display: none;
  align-items: center;
  gap: 5px;
  font-size: 0.72rem;
  color: var(--text-sec);
  cursor: pointer;
  margin-left: 4px;
  user-select: none;
}
.slip-btts-toggle.visible { display: inline-flex; }
.slip-btts-toggle input { accent-color: var(--amber); cursor: pointer; }
.slip-presets-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(235px, 1fr));
  gap: 10px;
}
.slip-preset {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 11px 12px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 8px;
}
.slip-preset-top { display: flex; flex-direction: column; gap: 3px; }
.slip-preset-badge {
  font-size: 0.65rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #86EFAC;
}
.slip-preset-badge.warn { color: #FCD34D; }
.slip-preset-badge.fun { color: #C7D2FE; }
.slip-preset-name { font-size: 0.84rem; font-weight: 700; color: var(--text); }
.slip-preset-legs {
  list-style: none;
  display: flex;
  flex-direction: column;
  gap: 5px;
  margin: 2px 0;
}
.slip-preset-leg {
  font-size: 0.75rem;
  color: var(--text);
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 6px;
  padding-bottom: 4px;
  border-bottom: 1px solid rgba(38, 38, 41, 0.7);
}
.slip-preset-leg:last-child { border-bottom: none; padding-bottom: 0; }
.slip-preset-leg-meta { color: var(--text-muted); font-size: 0.7rem; display: block; }
.slip-preset-metrics {
  background: rgba(9, 9, 11, 0.55);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 7px 9px;
  font-size: 0.74rem;
  color: var(--text-sec);
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.slip-preset-metrics strong { color: var(--text); }
.slip-preset-warn {
  font-size: 0.69rem;
  color: #FCD34D;
  line-height: 1.38;
}
.slip-preset-empty {
  font-size: 0.76rem;
  color: var(--text-muted);
  padding: 8px 0;
}
.slip-load-btn {
  width: 100%;
  padding: 7px 10px;
  border-radius: 7px;
  border: 1px solid rgba(34, 197, 94, 0.4);
  background: var(--accent-soft);
  color: #86EFAC;
  font-size: 0.76rem;
  font-weight: 700;
  cursor: pointer;
  transition: all 0.15s;
}
.slip-load-btn:hover { background: rgba(34, 197, 94, 0.24); color: #DCFCE7; }

/* ── + Slip Tap Buttons inside Match Drawers ── */
.slip-pick-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 9px;
  padding-top: 8px;
  border-top: 1px solid rgba(38, 38, 41, 0.7);
}
.slip-add-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 9px;
  border-radius: 6px;
  border: 1px solid var(--border-strong);
  background: var(--surface);
  color: var(--text-sec);
  font-size: 0.72rem;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.14s;
}
.slip-add-btn:hover { border-color: var(--accent); color: var(--text); }
.slip-add-btn.in-slip {
  background: var(--accent-soft);
  border-color: rgba(34, 197, 94, 0.55);
  color: #86EFAC;
}
.derived-slip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin-top: 7px;
}

/* ── Calibration Tags ── */
.cal-tag {
  display: inline-flex;
  align-items: center;
  font-size: 0.64rem;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 4px;
  white-space: nowrap;
}
.cal-good { background: rgba(34, 197, 94, 0.16); color: #86EFAC; border: 1px solid rgba(34, 197, 94, 0.35); }
.cal-warn { background: var(--amber-soft); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.35); }
.cal-unval { background: rgba(239, 68, 68, 0.16); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.35); }

/* ── Sticky Bottom My Slip Bar & Drawer ── */
.my-slip-shell {
  position: fixed;
  left: 0;
  right: 0;
  bottom: 0;
  z-index: 60;
  pointer-events: none;
}
.my-slip-inner {
  max-width: 860px;
  margin: 0 auto;
  padding: 0 14px 10px 14px;
  pointer-events: auto;
}
.my-slip-panel {
  background: rgba(22, 22, 24, 0.97);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid var(--border-strong);
  border-radius: 12px;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.65);
  overflow: hidden;
}
.my-slip-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 14px;
  cursor: pointer;
  user-select: none;
}
.my-slip-bar:hover { background: rgba(34, 34, 39, 0.7); }
.my-slip-bar-left {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
  flex-wrap: wrap;
}
.my-slip-title { font-size: 0.84rem; font-weight: 700; color: var(--text); }
.my-slip-count {
  font-size: 0.7rem;
  font-weight: 700;
  background: var(--accent-soft);
  color: #86EFAC;
  border: 1px solid rgba(34, 197, 94, 0.4);
  border-radius: 999px;
  padding: 1px 8px;
}
.my-slip-count.empty {
  background: var(--surface);
  color: var(--text-muted);
  border-color: var(--border);
}
.my-slip-summary {
  font-size: 0.76rem;
  color: var(--text-sec);
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.my-slip-summary strong { color: var(--text); }
.my-slip-drawer {
  display: none;
  border-top: 1px solid var(--border);
  padding: 11px 14px 13px 14px;
  max-height: 55vh;
  overflow-y: auto;
}
.my-slip-panel.open .my-slip-drawer { display: block; }
.my-slip-panel.open .my-slip-chev { transform: rotate(180deg); color: var(--text); }
.my-slip-chev {
  width: 16px;
  height: 16px;
  color: var(--text-muted);
  transition: transform 0.2s ease;
  flex-shrink: 0;
}
.my-slip-legs {
  list-style: none;
  display: flex;
  flex-direction: column;
  gap: 7px;
  margin-bottom: 10px;
}
.my-slip-leg {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 0.78rem;
}
.my-slip-leg-info { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
.my-slip-leg-top { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.my-slip-leg-match { font-size: 0.72rem; color: var(--text-muted); }
.my-slip-leg-right { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
.my-slip-remove {
  width: 24px;
  height: 24px;
  border-radius: 6px;
  border: 1px solid var(--border-strong);
  background: var(--card);
  color: var(--text-sec);
  font-size: 0.9rem;
  line-height: 1;
  cursor: pointer;
}
.my-slip-remove:hover { border-color: var(--rose); color: #FCA5A5; }
.my-slip-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  padding-top: 8px;
  border-top: 1px solid var(--border);
}
.my-slip-caveat { font-size: 0.71rem; color: var(--text-sec); max-width: 620px; line-height: 1.4; }
.my-slip-clear {
  padding: 5px 10px;
  border-radius: 6px;
  border: 1px solid rgba(239, 68, 68, 0.4);
  background: rgba(239, 68, 68, 0.14);
  color: #FCA5A5;
  font-size: 0.73rem;
  font-weight: 600;
  cursor: pointer;
}
.my-slip-clear:hover { background: rgba(239, 68, 68, 0.25); }

@media (max-width: 540px) {
  .match-row { padding: 12px 10px; gap: 7px; grid-template-columns: 1fr auto 1fr 16px; }
  .team-name { font-size: 0.82rem; }
  .team-shield { width: 21px; height: 23px; }
  .kickoff-cell { min-width: 46px; }
  .slip-presets-grid { grid-template-columns: 1fr; }
}
"""

_HTML_JS = """\
(function() {
  var state = { date: null, league: 'ALL', mode: 'all', slipMode: '1x2', includeBtts: false, slipOpen: false };
  var matchData = {};
  var mySlip = {}; // { matchId: pickKey } — enforces max 1 leg per match
  var lastAutoPresets = {};

  function loadMatchData() {
    var el = document.getElementById('match-picks-data');
    if (!el) return;
    try {
      matchData = JSON.parse(el.textContent || '{}');
    } catch (e) {
      matchData = {};
    }
  }

  function escHtml(s) {
    return String(s || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function fmtFairOdds(prob) {
    if (!prob || prob <= 0) return '&mdash;';
    return (1 / prob).toFixed(2) + 'x';
  }

  function mktChipClass(mkt) {
    if (mkt === 'O/U') return 'mkt-ou';
    if (mkt === 'BTTS') return 'mkt-btts';
    if (mkt === 'AH') return 'mkt-ah';
    return 'mkt-1x2';
  }

  function closeAllDrawers(exceptEl) {
    document.querySelectorAll('.match-row-wrap.open').forEach(function(el) {
      if (el !== exceptEl) {
        el.classList.remove('open');
        var btn = el.querySelector('.match-row');
        if (btn) btn.setAttribute('aria-expanded', 'false');
      }
    });
  }

  window.toggleMatch = function(rowEl) {
    var wrap = rowEl.closest('.match-row-wrap');
    if (!wrap) return;
    var willOpen = !wrap.classList.contains('open');
    closeAllDrawers(wrap);
    wrap.classList.toggle('open', willOpen);
    rowEl.setAttribute('aria-expanded', willOpen ? 'true' : 'false');
  };

  window.jumpToMatch = function(matchId) {
    var wrap = document.getElementById(matchId);
    if (!wrap) return;
    var row = wrap.querySelector('.match-row');
    closeAllDrawers(wrap);
    wrap.classList.add('open');
    if (row) row.setAttribute('aria-expanded', 'true');
    wrap.scrollIntoView({ behavior: 'smooth', block: 'center' });
  };

  function rebuildLeaguePills() {
    var container = document.getElementById('league-pills');
    if (!container || !state.date) return;
    var group = document.getElementById('day-' + state.date);
    var leagues = [];
    if (group) {
      group.querySelectorAll('.league-card').forEach(function(card) {
        leagues.push({ key: card.dataset.league, label: card.dataset.leagueShort || card.dataset.league });
      });
    }
    var validKeys = leagues.map(function(l) { return l.key; });
    if (state.league !== 'ALL' && validKeys.indexOf(state.league) === -1) {
      state.league = 'ALL';
    }
    var html = '<button type="button" class="filter-pill' + (state.league === 'ALL' ? ' active' : '') +
      '" data-league="ALL" onclick="setLeague(\\'ALL\\')">All Leagues</button>';
    leagues.forEach(function(l) {
      var active = state.league === l.key ? ' active' : '';
      html += '<button type="button" class="filter-pill' + active +
        '" data-league="' + l.key.replace(/"/g, '&quot;') +
        '" onclick="setLeague(this.dataset.league)">' + l.label + '</button>';
    });
    container.innerHTML = html;
  }

  function getEligibleAutoPicks() {
    var list = [];
    Object.keys(matchData).forEach(function(id) {
      var m = matchData[id];
      if (!m) return;
      if (state.date && m.date !== state.date) return;
      if (state.league !== 'ALL' && m.league !== state.league) return;
      var key = null;
      if (state.slipMode === '1x2') {
        key = m.best_1x2_key;
      } else {
        key = state.includeBtts ? m.best_all_key : m.best_all_no_btts_key;
      }
      if (!key || !m.picks || !m.picks[key]) return;
      var p = m.picks[key];
      if (!p.prob || p.prob <= 0) return;
      list.push({ matchId: id, pickKey: key, match: m, pick: p });
    });
    list.sort(function(a, b) { return b.pick.prob - a.pick.prob; });
    return list;
  }

  function renderAutoSlips() {
    var grid = document.getElementById('slip-presets-grid');
    if (!grid) return;

    document.querySelectorAll('.slip-mode-btn').forEach(function(btn) {
      btn.classList.toggle('active', btn.dataset.slipMode === state.slipMode);
    });
    var bttsToggle = document.getElementById('slip-btts-toggle');
    if (bttsToggle) bttsToggle.classList.toggle('visible', state.slipMode === 'all_markets');

    var subEl = document.getElementById('slip-gen-sub');
    var picks = getEligibleAutoPicks();
    if (subEl) {
      var scope = state.league === 'ALL' ? 'All Leagues' : state.league;
      subEl.textContent = (state.date ? fmtShortDate(state.date) : '') + ' · ' + scope + ' · ' + picks.length + ' match(es)';
    }

    var accCount = picks.length >= 4 ? 4 : 3;
    var presets = [
      {
        key: 'single',
        badge: 'Highest Win Rate',
        badgeCls: '',
        title: 'Recommended Single',
        need: 1,
        legs: picks.slice(0, 1),
        warn: state.slipMode === 'all_markets'
          ? 'Secondary markets run ~7pp overconfident on average vs 8-season backtests.'
          : 'Single picks avoid compounding bookmaker vig across multiple legs.'
      },
      {
        key: 'double',
        badge: 'Balanced Combo',
        badgeCls: 'warn',
        title: '2-Leg Double',
        need: 2,
        legs: picks.slice(0, 2),
        warn: 'Combined hit rate multiplies across legs (p1 × p2); bookmaker margin also compounds.'
      },
      {
        key: 'acca',
        badge: 'High Variance / For Fun',
        badgeCls: 'fun',
        title: accCount + '-Leg Accumulator',
        need: 3,
        legs: picks.slice(0, accCount),
        warn: 'Bookmaker vig compounds across every leg — 8-season backtests show parlays lose money long-term.'
      }
    ];

    lastAutoPresets = {};
    var html = '';
    presets.forEach(function(pr) {
      html += '<div class="slip-preset">';
      html += '<div class="slip-preset-top">';
      html += '<span class="slip-preset-badge ' + pr.badgeCls + '">' + escHtml(pr.badge) + '</span>';
      html += '<span class="slip-preset-name">' + escHtml(pr.title) + '</span>';
      html += '</div>';

      if (pr.legs.length < pr.need) {
        html += '<div class="slip-preset-empty">Not enough matches in the current date/league filter (need at least ' + pr.need + ', found ' + picks.length + ').</div>';
      } else {
        lastAutoPresets[pr.key] = pr.legs.map(function(x) { return { matchId: x.matchId, pickKey: x.pickKey }; });
        var joint = 1.0;
        var sumP = 0.0;
        html += '<ul class="slip-preset-legs">';
        pr.legs.forEach(function(leg) {
          joint *= leg.pick.prob;
          sumP += leg.pick.prob;
          html += '<li class="slip-preset-leg">' +
            '<div><span class="mkt-chip ' + mktChipClass(leg.pick.market) + '">' + escHtml(leg.pick.market) + '</span> ' +
            '<span>' + escHtml(leg.pick.selection) + '</span>' +
            '<span class="slip-preset-leg-meta">' + escHtml(leg.match.home + ' vs ' + leg.match.away) + '</span></div>' +
            '<strong class="tnum">' + (leg.pick.prob * 100).toFixed(1) + '%</strong>' +
            '</li>';
        });
        html += '</ul>';
        var avgP = (sumP / pr.legs.length) * 100;
        var jointPct = (joint * 100).toFixed(1);
        html += '<div class="slip-preset-metrics tnum">';
        if (pr.legs.length > 1) {
          html += '<div>' + pr.legs.length + ' legs @ ~' + avgP.toFixed(1) + '% avg = <strong>' + jointPct + '% combined hit rate</strong></div>';
        } else {
          html += '<div>Model win prob: <strong>' + jointPct + '%</strong></div>';
        }
        html += '<div>Fair decimal odds: <strong>' + fmtFairOdds(joint) + '</strong></div>';
        html += '</div>';
        html += '<div class="slip-preset-warn">' + escHtml(pr.warn) + '</div>';
        html += '<button type="button" class="slip-load-btn" onclick="loadAutoSlip(\\'' + pr.key + '\\')">Load into My Slip</button>';
      }
      html += '</div>';
    });

    grid.innerHTML = html;
  }

  function syncSlipButtons() {
    document.querySelectorAll('.slip-add-btn').forEach(function(btn) {
      var mid = btn.dataset.slipMatch;
      var pkey = btn.dataset.slipKey;
      var active = Boolean(mySlip[mid] && mySlip[mid] === pkey);
      btn.classList.toggle('in-slip', active);
    });
  }

  function renderMySlip() {
    var panel = document.getElementById('my-slip-panel');
    var countEl = document.getElementById('my-slip-count');
    var summaryEl = document.getElementById('my-slip-summary');
    var legsEl = document.getElementById('my-slip-legs');
    var caveatEl = document.getElementById('my-slip-caveat');
    if (!panel || !countEl || !summaryEl || !legsEl) return;

    var ids = Object.keys(mySlip);
    var count = ids.length;
    countEl.textContent = count + (count === 1 ? ' leg' : ' legs');
    countEl.classList.toggle('empty', count === 0);
    panel.classList.toggle('open', state.slipOpen);

    if (count === 0) {
      summaryEl.innerHTML = '<span>Tap <strong>+ Slip</strong> inside any match or load an Auto-Slip</span>';
      legsEl.innerHTML = '<li class="slip-preset-empty">Your slip is empty. Expand any match row and tap a pick (+ Slip), or click "Load into My Slip" above.</li>';
      if (caveatEl) caveatEl.textContent = 'Max 1 leg per match. Probabilities are independent statistical estimates, not betting advice.';
      syncSlipButtons();
      return;
    }

    var joint = 1.0;
    var hasOverconf = false;
    var hasUnval = false;
    var hasNoOdds = false;
    var html = '';

    ids.forEach(function(mid) {
      var m = matchData[mid];
      var pkey = mySlip[mid];
      if (!m || !m.picks || !m.picks[pkey]) return;
      var p = m.picks[pkey];
      joint *= p.prob;
      if (p.cal_tag === '~7pp Overconfident') hasOverconf = true;
      if (p.unvalidated) hasUnval = true;
      if (!m.has_odds) hasNoOdds = true;

      var bookTxt = p.book_odds ? (' · Book ~' + p.book_odds.toFixed(2) + 'x') : '';
      html += '<li class="my-slip-leg">' +
        '<div class="my-slip-leg-info">' +
        '<div class="my-slip-leg-top">' +
        '<span class="mkt-chip ' + mktChipClass(p.market) + '">' + escHtml(p.market) + '</span>' +
        '<strong>' + escHtml(p.selection) + '</strong>' +
        '<span class="cal-tag ' + escHtml(p.cal_cls) + '">' + escHtml(p.cal_tag) + '</span>' +
        '</div>' +
        '<div class="my-slip-leg-match tnum">' + escHtml(m.home + ' vs ' + m.away) + ' · ' + escHtml(m.league) + ' · ' + escHtml(m.date) + bookTxt + '</div>' +
        '</div>' +
        '<div class="my-slip-leg-right tnum">' +
        '<strong>' + (p.prob * 100).toFixed(1) + '%</strong>' +
        '<button type="button" class="my-slip-remove" aria-label="Remove leg" onclick="removeSlipLeg(\\'' + mid + '\\')">&times;</button>' +
        '</div>' +
        '</li>';
    });

    legsEl.innerHTML = html;
    summaryEl.innerHTML =
      '<span>Win prob: <strong>' + (joint * 100).toFixed(1) + '%</strong></span>' +
      '<span>Fair odds: <strong>' + fmtFairOdds(joint) + '</strong></span>';

    if (caveatEl) {
      var notes = [];
      if (count >= 2) notes.push('Multi-leg combos compound bookmaker vig and lose long-term in 8-season backtests.');
      if (hasOverconf) notes.push('Contains secondary markets (~7pp overconfident).');
      if (hasUnval) notes.push('Contains unvalidated BTTS.');
      if (hasNoOdds) notes.push('Some legs have no bookmaker odds (2-source model only).');
      if (!notes.length) notes.push('All legs are calibrated 1X2 picks (still trails Pinnacle CLV by -2.4% to -3.5% in backtests).');
      caveatEl.textContent = notes.join(' ');
    }
    syncSlipButtons();
  }

  window.setSlipMode = function(modeKey) {
    state.slipMode = modeKey;
    renderAutoSlips();
  };

  window.toggleSlipBtts = function(checked) {
    state.includeBtts = Boolean(checked);
    renderAutoSlips();
  };

  window.loadAutoSlip = function(presetKey) {
    var legs = lastAutoPresets[presetKey];
    if (!legs || !legs.length) return;
    mySlip = {};
    legs.forEach(function(item) { mySlip[item.matchId] = item.pickKey; });
    state.slipOpen = true;
    renderMySlip();
  };

  window.toggleSlipLeg = function(matchId, pickKey, ev) {
    if (ev && ev.stopPropagation) ev.stopPropagation();
    if (mySlip[matchId] === pickKey) {
      delete mySlip[matchId];
    } else {
      mySlip[matchId] = pickKey;
    }
    renderMySlip();
  };

  window.removeSlipLeg = function(matchId) {
    delete mySlip[matchId];
    renderMySlip();
  };

  window.clearSlip = function() {
    mySlip = {};
    renderMySlip();
  };

  window.toggleSlipDrawer = function() {
    state.slipOpen = !state.slipOpen;
    renderMySlip();
  };

  function applyFilters() {
    document.querySelectorAll('.date-tab').forEach(function(t) {
      t.classList.toggle('active', t.dataset.date === state.date);
    });
    document.querySelectorAll('.date-group').forEach(function(g) {
      g.classList.toggle('active', g.id === 'day-' + state.date);
    });
    var activeGroup = document.getElementById('day-' + state.date);
    if (activeGroup) {
      activeGroup.querySelectorAll('.league-card').forEach(function(card) {
        var show = (state.league === 'ALL' || card.dataset.league === state.league);
        card.style.display = show ? '' : 'none';
      });
    }
    document.querySelectorAll('.mode-pill').forEach(function(p) {
      p.classList.toggle('active', p.dataset.mode === state.mode);
    });
    var badge = document.getElementById('overconf-badge');
    if (badge) badge.classList.toggle('visible', state.mode === 'all_markets');

    var p1x2 = document.getElementById('mode-panel-1x2');
    var pAll = document.getElementById('mode-panel-all');
    if (p1x2) p1x2.classList.toggle('visible', state.mode === '1x2');
    if (pAll) pAll.classList.toggle('visible', state.mode === 'all_markets');

    ['mode-panel-1x2', 'mode-panel-all'].forEach(function(pid) {
      var panel = document.getElementById(pid);
      if (!panel) return;
      panel.querySelectorAll('.pick-strip-item').forEach(function(item) {
        var matchDate = item.dataset.date === state.date;
        var matchLeague = (state.league === 'ALL' || item.dataset.league === state.league);
        item.style.display = (matchDate && matchLeague) ? '' : 'none';
      });
    });

    renderAutoSlips();
  }

  window.switchDate = function(dateKey) {
    state.date = dateKey;
    closeAllDrawers(null);
    rebuildLeaguePills();
    applyFilters();
  };

  window.setLeague = function(leagueKey) {
    state.league = leagueKey;
    closeAllDrawers(null);
    rebuildLeaguePills();
    applyFilters();
  };

  window.setMode = function(modeKey) {
    state.mode = modeKey;
    applyFilters();
  };

  function fmtShortDate(iso) {
    var parts = iso.split('-');
    if (parts.length !== 3) return iso;
    var months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
    var m = parseInt(parts[1], 10) - 1;
    var d = parseInt(parts[2], 10);
    return (months[m] || parts[1]) + ' ' + (d < 10 ? '0' + d : d);
  }

  function hydrateArchiveNav() {
    var navEl = document.getElementById('archive-nav');
    if (!navEl) return;
    var isArchive = window.location.pathname.indexOf('/archive/') !== -1 || navEl.dataset.isArchive === 'true';
    var indexUrl = isArchive ? 'index.json' : 'archive/index.json';
    var curDate = navEl.dataset.currentDate || '';
    fetch(indexUrl).then(function(r) {
      if (!r.ok) return null;
      return r.json();
    }).then(function(dates) {
      if (!Array.isArray(dates) || !dates.length) return;
      var idx = dates.indexOf(curDate);
      if (idx === -1) idx = dates.length - 1;
      var prevDate = idx > 0 ? dates[idx - 1] : null;
      var nextDate = idx < dates.length - 1 ? dates[idx + 1] : null;
      var prefix = isArchive ? '' : 'archive/';
      var latestHref = isArchive ? '../index.html' : 'index.html';
      var html = '';
      if (prevDate) {
        html += '<a class="archive-nav-link tnum" href="' + prefix + 'predictions-' + prevDate + '.html">&larr; ' + fmtShortDate(prevDate) + '</a>';
      } else {
        html += '<span class="archive-nav-link disabled">&larr; Prev</span>';
      }
      if (isArchive) {
        html += '<a class="archive-nav-link" href="' + latestHref + '">Latest</a>';
      } else {
        html += '<span class="archive-nav-current tnum">' + fmtShortDate(dates[idx]) + ' (Latest)</span>';
      }
      if (nextDate) {
        html += '<a class="archive-nav-link tnum" href="' + prefix + 'predictions-' + nextDate + '.html">' + fmtShortDate(nextDate) + ' &rarr;</a>';
      } else {
        html += '<span class="archive-nav-link disabled">Next &rarr;</span>';
      }
      navEl.innerHTML = html;
    }).catch(function() {});
  }

  document.addEventListener('DOMContentLoaded', function() {
    loadMatchData();
    var first = document.querySelector('.date-tab');
    if (first) {
      state.date = first.dataset.date;
      rebuildLeaguePills();
      applyFilters();
    } else {
      renderAutoSlips();
    }
    renderMySlip();
    hydrateArchiveNav();
  });
})();
"""


def _fmt_edge_pp(val):
    if pd.isna(val):
        return '<td class="tnum edge-flat">&mdash;</td>'
    pp = val * 100
    cls = "edge-pos" if pp >= 0.5 else ("edge-neg" if pp <= -0.5 else "edge-flat")
    sign = "+" if pp > 0 else ""
    return f'<td class="tnum {cls}">{sign}{pp:.1f}pp</td>'


def _consensus_vec(m):
    """Return 3-element consensus probability vector [H, D, A] across active sources."""
    no_mkt = m["consensus"].get("no_market", False)
    active = [s for s in SOURCE_LABELS if not (no_mkt and s in ("Market", "XGBoost"))]
    valid = [m["probs"][s] for s in active if not np.any(np.isnan(m["probs"][s]))]
    if not valid:
        return np.array([np.nan, np.nan, np.nan])
    return np.mean(valid, axis=0)


def _build_match_slip_payload(predictions):
    """Build JSON-serializable per-match pick metadata keyed by match _uid for client-side Slip Builder."""
    payload = {}
    for m in predictions:
        uid = m["_uid"]
        no_mkt = bool(m["consensus"].get("no_market", False))
        con_vec = _consensus_vec(m)
        mkt_vec = m["probs"]["Market"]
        has_mkt = (not no_mkt) and (not np.any(np.isnan(mkt_vec)))
        ht = str(m["home_team"])
        at = str(m["away_team"])
        cal_1x2_tag = "Well-Calibrated 1X2" if has_mkt else "No Market Odds"
        cal_1x2_cls = "cal-good" if has_mkt else "cal-warn"

        picks = {}
        if not np.any(np.isnan(con_vec)):
            for idx, (code, sel) in enumerate([
                ("H", f"{ht} to win"),
                ("D", "Draw"),
                ("A", f"{at} to win"),
            ]):
                p_val = float(con_vec[idx])
                b_odds = round(1.0 / float(mkt_vec[idx]), 2) if (has_mkt and mkt_vec[idx] > 0) else None
                picks[f"1x2_{code}"] = {
                    "market": "1X2",
                    "code": code,
                    "selection": sel,
                    "prob": round(p_val, 4),
                    "book_odds": b_odds,
                    "cal_tag": cal_1x2_tag,
                    "cal_cls": cal_1x2_cls,
                    "unvalidated": False,
                }

        if "over_under" in m:
            ou = m["over_under"]
            ou_mkt = ou.get("market") or {}
            picks["ou_over"] = {
                "market": "O/U",
                "selection": "Over 2.5 goals",
                "prob": round(float(ou["model_over"]), 4),
                "book_odds": round(1.0 / float(ou_mkt["over"]), 2) if ou_mkt.get("over") else None,
                "cal_tag": "~7pp Overconfident",
                "cal_cls": "cal-warn",
                "unvalidated": False,
            }
            picks["ou_under"] = {
                "market": "O/U",
                "selection": "Under 2.5 goals",
                "prob": round(float(ou["model_under"]), 4),
                "book_odds": round(1.0 / float(ou_mkt["under"]), 2) if ou_mkt.get("under") else None,
                "cal_tag": "~7pp Overconfident",
                "cal_cls": "cal-warn",
                "unvalidated": False,
            }

        if "asian_handicap" in m:
            ah = m["asian_handicap"]
            line = ah["line"]
            line_str = f"{line:+.2g}" if line != 0 else "0"
            ah_mkt = ah.get("market") or {}
            picks["ah_home"] = {
                "market": "AH",
                "selection": f"{ht} covers AH {line_str}",
                "prob": round(float(ah["home_cover"]), 4),
                "book_odds": round(1.0 / float(ah_mkt["home_cover"]), 2) if ah_mkt.get("home_cover") else None,
                "cal_tag": "~7pp Overconfident",
                "cal_cls": "cal-warn",
                "unvalidated": False,
            }
            picks["ah_away"] = {
                "market": "AH",
                "selection": f"{at} covers AH {line_str}",
                "prob": round(float(ah["home_lose"]), 4),
                "book_odds": round(1.0 / float(ah_mkt["away_cover"]), 2) if ah_mkt.get("away_cover") else None,
                "cal_tag": "~7pp Overconfident",
                "cal_cls": "cal-warn",
                "unvalidated": False,
            }

        if "btts" in m:
            b = m["btts"]
            picks["btts_yes"] = {
                "market": "BTTS",
                "selection": "Both teams to score",
                "prob": round(float(b["yes"]), 4),
                "book_odds": None,
                "cal_tag": "Unvalidated BTTS",
                "cal_cls": "cal-unval",
                "unvalidated": True,
            }
            picks["btts_no"] = {
                "market": "BTTS",
                "selection": "One or both teams kept clean",
                "prob": round(float(b["no"]), 4),
                "book_odds": None,
                "cal_tag": "Unvalidated BTTS",
                "cal_cls": "cal-unval",
                "unvalidated": True,
            }

        best_1x2_key = f"1x2_{m['consensus']['pick']}"
        if best_1x2_key not in picks:
            best_1x2_key = next((k for k in picks if k.startswith("1x2_")), None)

        all_keys = list(picks.keys())
        non_btts_keys = [k for k in all_keys if not picks[k]["unvalidated"]]
        best_all_key = max(all_keys, key=lambda k: picks[k]["prob"]) if all_keys else None
        best_all_no_btts_key = max(non_btts_keys, key=lambda k: picks[k]["prob"]) if non_btts_keys else best_all_key

        payload[uid] = {
            "id": uid,
            "date": m["date"].strftime("%Y-%m-%d"),
            "kickoff": m["date"].strftime("%H:%M"),
            "league": str(m["league"]),
            "home": ht,
            "away": at,
            "has_odds": has_mkt,
            "picks": picks,
            "best_1x2_key": best_1x2_key,
            "best_all_key": best_all_key,
            "best_all_no_btts_key": best_all_no_btts_key,
        }
    return payload


def _render_match_detail(m, body):
    """Append the 4-block click-to-reveal probability drawer for a single match."""
    has_actual = "actual" in m
    no_mkt = m["consensus"].get("no_market", False)
    con_vec = _consensus_vec(m)
    mkt_vec = m["probs"]["Market"]
    has_mkt = (not no_mkt) and (not np.any(np.isnan(mkt_vec)))
    agree = html_mod.escape(_agreement_text(m))

    body.append('<div class="drawer-grid">')

    # ── Block 1: 1X2 Consensus vs Market ──
    body.append('<div class="drawer-block">')
    body.append('<div class="block-hdr">')
    body.append('<span class="block-title">1X2 Consensus vs Market</span>')
    if no_mkt:
        body.append('<span class="no-odds-pill">NO ODDS &middot; 2 sources, no market</span>')
    else:
        body.append(f'<span class="agree-pill">{agree}</span>')
    body.append('</div>')

    if not np.any(np.isnan(con_vec)):
        w_h, w_d, w_a = max(con_vec[0] * 100, 6), max(con_vec[1] * 100, 6), max(con_vec[2] * 100, 6)
        body.append(
            f'<div class="prob-bar-3 tnum">'
            f'<div class="pseg pseg-h" style="width:{w_h:.1f}%">H {con_vec[0]*100:.1f}%</div>'
            f'<div class="pseg pseg-d" style="width:{w_d:.1f}%">D {con_vec[1]*100:.1f}%</div>'
            f'<div class="pseg pseg-a" style="width:{w_a:.1f}%">A {con_vec[2]*100:.1f}%</div>'
            f'</div>'
        )

    body.append('<table class="prob-table tnum"><thead><tr>'
                '<th>Source</th><th>Home</th><th>Draw</th><th>Away</th>'
                '</tr></thead><tbody>')

    table_sources = [("Elo", "Elo"), ("Dixon-Coles", "Dixon-Coles")]
    if not no_mkt:
        table_sources.append(("XGBoost", "XGBoost"))
    for src_key, src_label in table_sources:
        p = m["probs"][src_key]
        body.append(
            f'<tr><td>{src_label}</td>'
            f'<td>{_fmt_pct(p[0]).strip()}</td>'
            f'<td>{_fmt_pct(p[1]).strip()}</td>'
            f'<td>{_fmt_pct(p[2]).strip()}</td></tr>'
        )
    body.append(
        f'<tr class="row-consensus"><td>Consensus</td>'
        f'<td>{_fmt_pct(con_vec[0]).strip()}</td>'
        f'<td>{_fmt_pct(con_vec[1]).strip()}</td>'
        f'<td>{_fmt_pct(con_vec[2]).strip()}</td></tr>'
    )
    if has_mkt:
        body.append(
            f'<tr><td>Book Fair</td>'
            f'<td>{_fmt_pct(mkt_vec[0]).strip()}</td>'
            f'<td>{_fmt_pct(mkt_vec[1]).strip()}</td>'
            f'<td>{_fmt_pct(mkt_vec[2]).strip()}</td></tr>'
        )
        edge = con_vec - mkt_vec
        body.append(
            f'<tr class="row-edge"><td>Edge</td>'
            f'{_fmt_edge_pp(edge[0])}{_fmt_edge_pp(edge[1])}{_fmt_edge_pp(edge[2])}</tr>'
        )
    body.append('</tbody></table>')
    uid_esc = html_mod.escape(m.get("_uid", ""))
    if not np.any(np.isnan(con_vec)):
        ht_esc = html_mod.escape(m["home_team"])
        at_esc = html_mod.escape(m["away_team"])
        body.append(
            f'<div class="slip-pick-row tnum">'
            f'<button type="button" class="slip-add-btn" data-slip-match="{uid_esc}" data-slip-key="1x2_H" '
            f'onclick="toggleSlipLeg(\'{uid_esc}\',\'1x2_H\',event)">+ Slip {ht_esc} ({con_vec[0]*100:.0f}%)</button>'
            f'<button type="button" class="slip-add-btn" data-slip-match="{uid_esc}" data-slip-key="1x2_D" '
            f'onclick="toggleSlipLeg(\'{uid_esc}\',\'1x2_D\',event)">+ Slip Draw ({con_vec[1]*100:.0f}%)</button>'
            f'<button type="button" class="slip-add-btn" data-slip-match="{uid_esc}" data-slip-key="1x2_A" '
            f'onclick="toggleSlipLeg(\'{uid_esc}\',\'1x2_A\',event)">+ Slip {at_esc} ({con_vec[2]*100:.0f}%)</button>'
            f'</div>'
        )
    body.append('</div>')  # Block 1

    # ── Block 2: Derived Markets (Dixon-Coles) ──
    has_derived = any(k in m for k in ("over_under", "btts", "asian_handicap"))
    if has_derived:
        body.append('<div class="drawer-block">')
        body.append('<div class="block-hdr"><span class="block-title">Derived Markets (Dixon-Coles)</span></div>')
        body.append('<div class="derived-grid">')

        if "over_under" in m:
            ou = m["over_under"]
            p_o, p_u = ou["model_over"], ou["model_under"]
            w_o, w_u = max(p_o * 100, 8), max(p_u * 100, 8)
            mkt_txt = (
                f'Book Fair: Over {ou["market"]["over"]*100:.1f}% / Under {ou["market"]["under"]*100:.1f}%'
                if ou["market"] else 'Model only &mdash; no market odds'
            )
            body.append(
                f'<div class="derived-card">'
                f'<div class="derived-hdr"><span class="derived-name">Over / Under 2.5 Goals</span></div>'
                f'<div class="two-bar tnum">'
                f'<div class="pseg seg-over" style="width:{w_o:.1f}%">O {p_o*100:.0f}%</div>'
                f'<div class="pseg seg-under" style="width:{w_u:.1f}%">U {p_u*100:.0f}%</div>'
                f'</div>'
                f'<div class="derived-sub tnum">{mkt_txt}</div>'
                f'<div class="derived-slip-row tnum">'
                f'<button type="button" class="slip-add-btn" data-slip-match="{uid_esc}" data-slip-key="ou_over" '
                f'onclick="toggleSlipLeg(\'{uid_esc}\',\'ou_over\',event)">+ Slip Over 2.5</button>'
                f'<button type="button" class="slip-add-btn" data-slip-match="{uid_esc}" data-slip-key="ou_under" '
                f'onclick="toggleSlipLeg(\'{uid_esc}\',\'ou_under\',event)">+ Slip Under 2.5</button>'
                f'</div>'
                f'</div>'
            )

        if "btts" in m:
            b = m["btts"]
            w_y, w_n = max(b["yes"] * 100, 8), max(b["no"] * 100, 8)
            body.append(
                f'<div class="derived-card">'
                f'<div class="derived-hdr"><span class="derived-name">Both Teams to Score (BTTS)</span>'
                f'<span class="unval-tag">No odds &middot; unvalidated</span></div>'
                f'<div class="two-bar tnum">'
                f'<div class="pseg seg-yes" style="width:{w_y:.1f}%">Yes {b["yes"]*100:.0f}%</div>'
                f'<div class="pseg seg-no" style="width:{w_n:.1f}%">No {b["no"]*100:.0f}%</div>'
                f'</div>'
                f'<div class="derived-sub tnum">Yes {b["yes"]*100:.1f}% / No {b["no"]*100:.1f}%</div>'
                f'<div class="derived-slip-row tnum">'
                f'<button type="button" class="slip-add-btn" data-slip-match="{uid_esc}" data-slip-key="btts_yes" '
                f'onclick="toggleSlipLeg(\'{uid_esc}\',\'btts_yes\',event)">+ Slip BTTS Yes</button>'
                f'<button type="button" class="slip-add-btn" data-slip-match="{uid_esc}" data-slip-key="btts_no" '
                f'onclick="toggleSlipLeg(\'{uid_esc}\',\'btts_no\',event)">+ Slip BTTS No</button>'
                f'</div>'
                f'</div>'
            )

        if "asian_handicap" in m:
            ah = m["asian_handicap"]
            line = ah["line"]
            line_str = f"{line:+.2f}".rstrip("0").rstrip(".") if line != 0 else "0"
            w_c = max(ah["home_cover"] * 100, 8)
            w_p = max(ah["push"] * 100, 4) if ah["push"] > 0.005 else 0
            w_l = max(ah["home_lose"] * 100, 8)
            segs = f'<div class="pseg seg-cover" style="width:{w_c:.1f}%">H {ah["home_cover"]*100:.0f}%</div>'
            if w_p > 0:
                segs += f'<div class="pseg seg-push" style="width:{w_p:.1f}%">P {ah["push"]*100:.0f}%</div>'
            segs += f'<div class="pseg seg-lose" style="width:{w_l:.1f}%">A {ah["home_lose"]*100:.0f}%</div>'
            mkt_txt = (
                f'Book Fair: Home {ah["market"]["home_cover"]*100:.1f}% / Away {ah["market"]["away_cover"]*100:.1f}%'
                if ah["market"] else 'Model only'
            )
            body.append(
                f'<div class="derived-card">'
                f'<div class="derived-hdr"><span class="derived-name">Asian Handicap ({html_mod.escape(line_str)})</span></div>'
                f'<div class="two-bar tnum">{segs}</div>'
                f'<div class="derived-sub tnum">{mkt_txt}</div>'
                f'<div class="derived-slip-row tnum">'
                f'<button type="button" class="slip-add-btn" data-slip-match="{uid_esc}" data-slip-key="ah_home" '
                f'onclick="toggleSlipLeg(\'{uid_esc}\',\'ah_home\',event)">+ Slip Home AH</button>'
                f'<button type="button" class="slip-add-btn" data-slip-match="{uid_esc}" data-slip-key="ah_away" '
                f'onclick="toggleSlipLeg(\'{uid_esc}\',\'ah_away\',event)">+ Slip Away AH</button>'
                f'</div>'
                f'</div>'
            )

        body.append('</div></div>')  # Block 2

    # ── Block 3: Top 5 Correct Scorelines ──
    if "correct_score" in m:
        body.append('<div class="drawer-block">')
        body.append('<div class="block-hdr"><span class="block-title">Top 5 Correct Scorelines</span></div>')
        body.append('<div class="score-pills tnum">')
        for score, prob in m["correct_score"]:
            body.append(
                f'<div class="score-pill"><strong>{html_mod.escape(score)}</strong>'
                f'<span>{prob*100:.1f}%</span></div>'
            )
        body.append('</div></div>')  # Block 3

    # ── Block 4: Second-Opinion Pick Comparison ──
    best_1x2_pick = html_mod.escape(_consensus_pick(m))
    best_1x2_pct = m["consensus"]["avg_pct"] * 100
    best_all = _best_overall_pick(m)
    best_all_mkt = html_mod.escape(best_all["market"])
    best_all_cls = {"1X2": "1x2", "O/U": "ou", "BTTS": "btts", "AH": "ah"}.get(best_all["market"], "1x2")
    best_all_text = html_mod.escape(best_all["pick_text"])
    best_all_pct = best_all["prob"] * 100
    best_all_note = "No odds · unvalidated" if best_all["tag"] else ("~7pp overconfident" if best_all["market"] != "1X2" else "Matches 1X2 baseline")

    body.append('<div class="drawer-block">')
    body.append('<div class="block-hdr"><span class="block-title">Second-Opinion Pick Comparison</span></div>')
    body.append('<div class="compare-grid">')
    body.append(
        f'<div class="compare-card">'
        f'<div class="compare-label">Best-Calibrated Pick (1X2 Only)</div>'
        f'<div class="compare-pick">{best_1x2_pick}</div>'
        f'<div class="compare-meta tnum"><span class="mkt-chip mkt-1x2">1X2</span>'
        f'<strong>{best_1x2_pct:.1f}%</strong> &middot; {agree}</div>'
        f'</div>'
    )
    body.append(
        f'<div class="compare-card">'
        f'<div class="compare-label">Best Pick (All Markets)</div>'
        f'<div class="compare-pick">{best_all_text}</div>'
        f'<div class="compare-meta tnum"><span class="mkt-chip mkt-{best_all_cls}">{best_all_mkt}</span>'
        f'<strong>{best_all_pct:.1f}%</strong> &middot; {best_all_note}</div>'
        f'</div>'
    )
    body.append('</div>')
    if has_actual:
        act = m["actual"]
        rw = OUTCOME_WORDS[act["result"]]
        body.append(
            f'<div class="actual-strip tnum">Historical Actual Result: '
            f'<strong>{act["home_goals"]}-{act["away_goals"]}</strong> ({rw})</div>'
        )
    body.append('</div>')  # Block 4

    body.append('</div>')  # drawer-grid


def _render_archive_nav_links(nav):
    """Return inner HTML for the prev/latest/next archive navigation bar."""
    is_archive = bool(nav.get("is_archive"))
    prefix = "" if is_archive else "archive/"
    parts = []
    if nav.get("prev_date"):
        pd_label = datetime.strptime(nav["prev_date"], "%Y-%m-%d").strftime("%b %d")
        parts.append(f'<a class="archive-nav-link tnum" href="{prefix}predictions-{nav["prev_date"]}.html">&larr; {pd_label}</a>')
    else:
        parts.append('<span class="archive-nav-link disabled">&larr; Prev</span>')

    cur_label = datetime.strptime(nav["current_date"], "%Y-%m-%d").strftime("%b %d")
    if is_archive:
        parts.append('<a class="archive-nav-link" href="../index.html">Latest</a>')
    else:
        parts.append(f'<span class="archive-nav-current tnum">{cur_label} (Latest)</span>')

    if nav.get("next_date"):
        nd_label = datetime.strptime(nav["next_date"], "%Y-%m-%d").strftime("%b %d")
        parts.append(f'<a class="archive-nav-link tnum" href="{prefix}predictions-{nav["next_date"]}.html">{nd_label} &rarr;</a>')
    else:
        parts.append('<span class="archive-nav-link disabled">Next &rarr;</span>')
    return "".join(parts)


def _render_archive_nav(nav):
    """Return HTML for the prev/next archive navigation bar (legacy + new wrapper)."""
    cur_date = nav["current_date"]
    is_archive = bool(nav.get("is_archive"))
    nav_html = (
        f'<!-- ARCHIVE_NAV_START --><nav class="archive-nav" id="archive-nav" '
        f'data-current-date="{cur_date}" data-is-archive="{"true" if is_archive else "false"}">'
        f'{_render_archive_nav_links(nav)}</nav><!-- ARCHIVE_NAV_END -->'
    )
    return nav_html


def _render_archive_banner(nav):
    if not nav or not nav.get("is_archive"):
        return '<!-- ARCHIVE_BANNER_START --><!-- ARCHIVE_BANNER_END -->'
    cur_label = datetime.strptime(nav["current_date"], "%Y-%m-%d").strftime("%b %d, %Y")
    return (
        f'<!-- ARCHIVE_BANNER_START --><div class="archive-banner">'
        f'<span>Archived prediction round from <strong>{cur_label}</strong></span>'
        f'<a href="../index.html">View latest predictions &rarr;</a>'
        f'</div><!-- ARCHIVE_BANNER_END -->'
    )


def render_html(predictions, demo_mode, as_of_date, archive_nav=None, output_path=None):
    """Write a self-contained HTML report and return the output path.

    archive_nav: optional dict with keys 'prev_date', 'next_date', 'current_date',
                 'is_archive' for inter-page navigation.
    output_path: optional explicit output file path (str or Path).
    """
    date_label = as_of_date if demo_mode else datetime.now().strftime("%Y-%m-%d")
    if output_path:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = ROOT_DIR / "output"
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / f"predictions_{date_label}.html"

    # Group by date → league → matches
    by_date = {}
    for m in predictions:
        dk = m["date"].strftime("%Y-%m-%d")
        by_date.setdefault(dk, []).append(m)
    sorted_dates = sorted(by_date.keys())

    # Assign stable match IDs for jump-to-match from mode summary strips
    for idx, m in enumerate(predictions):
        m["_uid"] = f"match-{idx}"

    ref_today = datetime.strptime(as_of_date, "%Y-%m-%d").date() if demo_mode else datetime.now().date()

    def _tab_label(ds):
        d = datetime.strptime(ds, "%Y-%m-%d").date()
        if d == ref_today:
            return "Today"
        if d == ref_today + timedelta(days=1):
            return "Tomorrow"
        return d.strftime("%a %d %b")

    default_nav = archive_nav or {
        "prev_date": None,
        "next_date": None,
        "current_date": date_label,
        "is_archive": False,
    }

    body = []

    # ── Sticky Header ──
    body.append('<header class="site-header"><div class="header-inner">')
    body.append('<div class="header-top">')
    body.append(
        f'<div class="brand-block">'
        f'<div class="brand-title"><span class="brand-dot"></span>The Second Opinion</div>'
        f'<div class="brand-meta tnum">Generated {datetime.now().strftime("%Y-%m-%d %H:%M")} '
        f'&middot; {len(predictions)} matches across {len(sorted_dates)} day(s)</div>'
        f'</div>'
    )
    body.append(_render_archive_nav(default_nav))
    body.append('</div>')  # header-top

    # Date tabs inside sticky header
    body.append('<div class="date-tabs" role="tablist">')
    for ds in sorted_dates:
        label = html_mod.escape(_tab_label(ds))
        n = len(by_date[ds])
        body.append(
            f'<button type="button" class="date-tab tnum" data-date="{ds}" '
            f'onclick="switchDate(\'{ds}\')">{label}<span class="tab-cnt">({n})</span></button>'
        )
    body.append('</div>')
    body.append('</div></header>')

    body.append('<main class="container">')

    # Archive banner + forward-test tally placeholders (filled when archived/backfilled)
    body.append(_render_archive_banner(archive_nav))
    body.append('<!-- FORWARD_TEST_START --><!-- FORWARD_TEST_END -->')

    # Demo banner
    if demo_mode:
        body.append(
            f'<div class="demo-banner">'
            f'<span class="demo-pill">DEMO SNAPSHOT</span>'
            f'<span>Historical fixtures from <strong class="tnum">{html_mod.escape(as_of_date)}</strong> '
            f'&mdash; stand-in snapshot, not live upcoming matches.</span>'
            f'</div>'
        )

    # Filter pills (Leagues + Mode)
    body.append('<div class="filter-bar">')
    body.append('<div class="pill-row" id="league-pills"></div>')
    body.append(
        '<div class="pill-row">'
        '<button type="button" class="filter-pill mode-pill active" data-mode="all" onclick="setMode(\'all\')">All Fixtures</button>'
        '<button type="button" class="filter-pill mode-pill" data-mode="1x2" onclick="setMode(\'1x2\')">Best-Calibrated (1X2 Only)</button>'
        '<button type="button" class="filter-pill mode-pill" data-mode="all_markets" onclick="setMode(\'all_markets\')">Best Pick (All Markets)</button>'
        '<span class="overconf-badge" id="overconf-badge">~7pp overconfident</span>'
        '</div>'
    )
    body.append('</div>')

    # Mode summary panel: Best-Calibrated (1X2 Only)
    ranked_hda = sorted(predictions, key=lambda m: m["consensus"]["avg_pct"], reverse=True)
    body.append('<section class="mode-panel" id="mode-panel-1x2">')
    body.append('<div class="mode-panel-hdr"><span class="mode-panel-title">Best-Calibrated Picks (1X2 Only)</span></div>')
    body.append('<p class="mode-panel-note">Well-calibrated 1X2 baseline (50.5% stated vs 51.3% actual in 8-season backtest). Click any row to jump to its full breakdown.</p>')
    body.append('<ul class="pick-strip-list">')
    for m in ranked_hda:
        dk = m["date"].strftime("%Y-%m-%d")
        lg = html_mod.escape(m["league"])
        pick = html_mod.escape(_consensus_pick(m))
        matchup = html_mod.escape(f"{m['home_team']} vs {m['away_team']}")
        pct = m["consensus"]["avg_pct"] * 100
        body.append(
            f'<li class="pick-strip-item" data-date="{dk}" data-league="{lg}" onclick="jumpToMatch(\'{m["_uid"]}\')">'
            f'<div class="pick-strip-left"><span class="mkt-chip mkt-1x2">1X2</span>'
            f'<span>{pick}</span><span class="pick-strip-match">({matchup})</span></div>'
            f'<div class="pick-strip-right tnum">{pct:.1f}%</div></li>'
        )
    body.append('</ul></section>')

    # Mode summary panel: Best Pick (All Markets)
    all_market_picks = sorted(
        [(m, _best_overall_pick(m)) for m in predictions],
        key=lambda x: x[1]["prob"], reverse=True
    )
    body.append('<section class="mode-panel" id="mode-panel-all">')
    body.append('<div class="mode-panel-hdr"><span class="mode-panel-title">Best Pick Every Match (All Markets)</span>'
                '<span class="overconf-badge visible">~7pp overconfident</span></div>')
    body.append('<p class="mode-panel-note">Secondary markets (O/U, BTTS, AH) come from a single Dixon-Coles grid and run ~7pp hot on average (stated ~65% vs ~58% actual). BTTS is unvalidated against bookmaker odds.</p>')
    body.append('<ul class="pick-strip-list">')
    for m, best in all_market_picks:
        dk = m["date"].strftime("%Y-%m-%d")
        lg = html_mod.escape(m["league"])
        mkt = html_mod.escape(best["market"])
        mkt_cls = {"1X2": "1x2", "O/U": "ou", "BTTS": "btts", "AH": "ah"}.get(best["market"], "1x2")
        pick_text = html_mod.escape(best["pick_text"])
        matchup = html_mod.escape(f"{m['home_team']} vs {m['away_team']}")
        pct = best["prob"] * 100
        unval = ' <span class="unval-tag">unvalidated</span>' if best["tag"] else ""
        body.append(
            f'<li class="pick-strip-item" data-date="{dk}" data-league="{lg}" onclick="jumpToMatch(\'{m["_uid"]}\')">'
            f'<div class="pick-strip-left"><span class="mkt-chip mkt-{mkt_cls}">{mkt}</span>'
            f'<span>{pick_text}</span><span class="pick-strip-match">({matchup})</span>{unval}</div>'
            f'<div class="pick-strip-right tnum">{pct:.1f}%</div></li>'
        )
    body.append('</ul></section>')

    # ── Second-Opinion Slip Generator (Dynamic Auto-Slips per Date & League) ──
    body.append(
        '<section class="slip-gen-card" id="slip-gen-card" aria-label="Second-Opinion Slip Generator">'
        '<div class="slip-gen-hdr">'
        '<div class="slip-gen-title">Second-Opinion Slip Generator</div>'
        '<span class="slip-gen-sub tnum" id="slip-gen-sub"></span>'
        '</div>'
        '<div class="slip-gen-controls">'
        '<button type="button" class="slip-mode-btn active" data-slip-mode="1x2" onclick="setSlipMode(\'1x2\')">Calibrated 1X2 Only (Recommended)</button>'
        '<button type="button" class="slip-mode-btn warn-mode" data-slip-mode="all_markets" onclick="setSlipMode(\'all_markets\')">All Markets (~7pp overconfident)</button>'
        '<label class="slip-btts-toggle" id="slip-btts-toggle">'
        '<input type="checkbox" onchange="toggleSlipBtts(this.checked)"> Include unvalidated BTTS'
        '</label>'
        '</div>'
        '<div class="slip-presets-grid" id="slip-presets-grid"></div>'
        '</section>'
    )

    # ── Fixture Groups by Date → League ──
    for ds in sorted_dates:
        day_matches = sorted(by_date[ds], key=lambda x: (x["league"], x["date"]))
        day_date = datetime.strptime(ds, "%Y-%m-%d").date()
        day_delta = (day_date - ref_today).days
        body.append(f'<div class="date-group" id="day-{ds}">')

        day_by_league = {}
        for m in day_matches:
            day_by_league.setdefault(m["league"], []).append(m)

        for league in sorted(day_by_league):
            matches = day_by_league[league]
            display_league = html_mod.escape(_LEAGUE_DISPLAY.get(league, league))
            short_league = html_mod.escape(league)
            body.append(
                f'<section class="league-card" data-league="{short_league}" data-league-short="{short_league}">'
                f'<div class="league-hdr"><span>{display_league}</span>'
                f'<span class="league-cnt tnum">{len(matches)}</span></div>'
            )

            for m in matches:
                ht = html_mod.escape(m["home_team"])
                at = html_mod.escape(m["away_team"])
                ht_svg = _team_shield_svg(m["home_team"])
                at_svg = _team_shield_svg(m["away_team"])
                kick_time = m["date"].strftime("%H:%M")
                day_badge = f'<span class="day-offset-badge tnum">+{day_delta}d</span>' if day_delta > 0 else ""

                body.append(f'<div class="match-row-wrap" id="{m["_uid"]}">')
                body.append(
                    f'<div class="match-row" role="button" tabindex="0" aria-expanded="false" '
                    f'onclick="toggleMatch(this)" onkeydown="if(event.key===\'Enter\'||event.key===\' \'){{event.preventDefault();toggleMatch(this);}}">'
                    f'<div class="team-side home"><span class="team-name">{ht}</span>{ht_svg}</div>'
                    f'<div class="kickoff-cell"><span class="kickoff-time tnum">{kick_time}</span>{day_badge}</div>'
                    f'<div class="team-side away">{at_svg}<span class="team-name">{at}</span></div>'
                    f'<svg class="chevron" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">'
                    f'<path d="M5.5 7.5L10 12L14.5 7.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'
                    f'</div>'
                )
                body.append('<div class="match-drawer">')
                _render_match_detail(m, body)
                body.append('</div>')  # match-drawer
                body.append('</div>')  # match-row-wrap

            body.append('</section>')  # league-card

        body.append('</div>')  # date-group

    # ── Full-Weight Calibration & Market Reality Card ──
    body.append(
        '<section class="calibration-card" aria-label="Calibration and Market Reality">'
        '<div class="calibration-title">Calibration &amp; Market Reality</div>'
        '<p style="font-size:0.8rem;color:var(--text-sec);">'
        'Honest 8-season out-of-sample backtest diagnostics across 9 European leagues. '
        'These probabilities are an independent statistical second opinion &mdash; not a claim of beating sharp bookmakers.'
        '</p>'
        '<ul class="calibration-list tnum">'
        '<li class="cal-item"><strong>Negative Pinnacle CLV (-2.4% to -3.5%)</strong>'
        'Across out-of-sample backtests, model prices trail Pinnacle closing lines by -2.4% to -3.5% CLV. '
        'None of these models consistently beat sharp closing markets.</li>'
        '<li class="cal-item"><strong>1X2 Baseline Well-Calibrated (50.5% vs 51.3%)</strong>'
        'Match-result consensus picks are well-calibrated: 50.5% average stated confidence vs 51.3% actual hit rate.</li>'
        '<li class="cal-item"><strong>All-Market Overconfidence (~7pp hot)</strong>'
        'Derived Dixon-Coles markets (O/U 2.5, BTTS, AH) run ~7pp overconfident on average (stated ~65% vs ~58% actual).</li>'
        '<li class="cal-item"><strong>Unvalidated BTTS &amp; Losing Parlays</strong>'
        'BTTS has never been validated against historical bookmaker odds. Multi-leg parlay/accumulator backtests lose money over time due to compounding vig and calibration error.</li>'
        '</ul>'
        '</section>'
    )

    # ── Commercial-Ready 18+ Footer ──
    body.append(
        '<footer class="site-footer">'
        '<div class="footer-top">'
        '<span class="age-badge">18+</span>'
        '<span class="footer-heading">Informational &amp; Statistical Research Only</span>'
        '</div>'
        '<p>The Second Opinion publishes independent statistical match probabilities for informational and research purposes only. '
        'This site does not accept, facilitate, or broker wagers, does not provide financial or betting advice, and makes no guarantee of profit or accuracy. '
        'Highest probability indicates the most likely modeled outcome, not positive expected value against market odds.</p>'
        '<p>All interface components and team monogram shields are original geometric graphics created for this project, '
        'with no affiliation to, endorsement by, or connection with any third-party sports application, league, or football club.</p>'
        + ('<p>Demo mode: historical actual results are displayed for visual sanity-checking only and do not constitute a backtest.</p>' if demo_mode else '')
        + '</footer>'
    )

    body.append('</main>')

    # ── Sticky Bottom My Slip Bar & Drawer ──
    body.append(
        '<div class="my-slip-shell" id="my-slip-shell">'
        '<div class="my-slip-inner">'
        '<section class="my-slip-panel" id="my-slip-panel" aria-label="My Slip">'
        '<div class="my-slip-bar" role="button" tabindex="0" onclick="toggleSlipDrawer()" '
        'onkeydown="if(event.key===\'Enter\'||event.key===\' \'){event.preventDefault();toggleSlipDrawer();}">'
        '<div class="my-slip-bar-left">'
        '<span class="my-slip-title">My Slip</span>'
        '<span class="my-slip-count empty tnum" id="my-slip-count">0 legs</span>'
        '<div class="my-slip-summary tnum" id="my-slip-summary"></div>'
        '</div>'
        '<svg class="my-slip-chev" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">'
        '<path d="M5.5 12.5L10 8L14.5 12.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'
        '</div>'
        '<div class="my-slip-drawer" id="my-slip-drawer">'
        '<ul class="my-slip-legs" id="my-slip-legs"></ul>'
        '<div class="my-slip-footer">'
        '<span class="my-slip-caveat" id="my-slip-caveat"></span>'
        '<button type="button" class="my-slip-clear" onclick="clearSlip()">Clear All</button>'
        '</div>'
        '</div>'
        '</section>'
        '</div>'
        '</div>'
    )

    slip_json = json.dumps(_build_match_slip_payload(predictions), separators=(",", ":")).replace("</", "<\\/")

    html_content = (
        "<!DOCTYPE html>\n<html lang='en'>\n<head>\n"
        "<meta charset='utf-8'>\n"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
        f"<title>The Second Opinion &middot; Predictions {html_mod.escape(date_label)}</title>\n"
        f"<style>{_HTML_CSS}</style>\n"
        "</head>\n<body>\n"
        + "\n".join(body)
        + f"\n<script type='application/json' id='match-picks-data'>{slip_json}</script>"
        + f"\n<script>{_HTML_JS}</script>\n"
        "</body>\n</html>\n"
    )

    out_path.write_text(html_content, encoding="utf-8")
    return out_path


def build_archive(html_path, predictions=None):
    """Copy current HTML into archive/, save structured JSON snapshot, update index.json,
    and inject nav into all pages.

    Returns the archive directory path.
    """
    archive_dir = ROOT_DIR / "archive"
    archive_dir.mkdir(exist_ok=True)

    # Determine today's date label from the HTML filename (predictions_YYYY-MM-DD.html)
    m = re.search(r"predictions_(\d{4}-\d{2}-\d{2})\.html", html_path.name)
    if not m:
        logger.warning("Could not parse date from %s — skipping archive", html_path.name)
        return archive_dir
    current_date = m.group(1)

    # Copy into archive with hyphenated name
    archive_file = archive_dir / f"predictions-{current_date}.html"
    shutil.copy2(html_path, archive_file)
    logger.info("Archived: %s", archive_file)

    # Save structured JSON snapshot alongside the archived HTML page
    if predictions is not None:
        from src.predict.backfill_archive import build_snapshot_from_predictions

        snap = build_snapshot_from_predictions(current_date, predictions)
        json_file = archive_dir / f"predictions-{current_date}.json"
        json_file.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
        logger.info("Archived snapshot: %s (%d matches)", json_file, len(snap["matches"]))

    # Build/update index.json — sorted list of all archived dates
    index_path = archive_dir / "index.json"
    if index_path.exists():
        existing = json.loads(index_path.read_text())
    else:
        existing = []
    dates = sorted(set(existing) | {current_date})
    index_path.write_text(json.dumps(dates, indent=2) + "\n")
    logger.info("Archive index: %s dates", len(dates))

    # Now inject navigation into all archive pages + the live page
    for i, d in enumerate(dates):
        nav = {
            "prev_date": dates[i - 1] if i > 0 else None,
            "next_date": dates[i + 1] if i < len(dates) - 1 else None,
            "current_date": d,
            "is_archive": True,
        }
        _inject_nav_into_html(archive_dir / f"predictions-{d}.html", nav)

    # Inject nav into the live page (index.html will be copied from this)
    cur_idx = dates.index(current_date)
    live_nav = {
        "prev_date": dates[cur_idx - 1] if cur_idx > 0 else None,
        "next_date": None,
        "current_date": current_date,
        "is_archive": False,
    }
    _inject_nav_into_html(html_path, live_nav)

    return archive_dir


def _inject_nav_into_html(html_path, nav):
    """Replace or insert archive nav into an existing HTML file (new or legacy template)."""
    if not html_path.exists():
        return
    content = html_path.read_text(encoding="utf-8")
    nav_html = _render_archive_nav(nav)

    if "<!-- ARCHIVE_NAV_START -->" in content:
        content = re.sub(
            r'<!-- ARCHIVE_NAV_START -->.*?<!-- ARCHIVE_NAV_END -->',
            nav_html, content, flags=re.DOTALL)
        if "<!-- ARCHIVE_BANNER_START -->" in content:
            content = re.sub(
                r'<!-- ARCHIVE_BANNER_START -->.*?<!-- ARCHIVE_BANNER_END -->',
                _render_archive_banner(nav), content, flags=re.DOTALL)
    else:
        # Legacy archive HTML pages
        legacy_parts = ['<div class="archive-nav">']
        is_arch = bool(nav.get("is_archive"))
        prefix = "" if is_arch else "archive/"
        if nav.get("prev_date"):
            pd_lbl = datetime.strptime(nav["prev_date"], "%Y-%m-%d").strftime("%b %d")
            legacy_parts.append(f'<a class="archive-nav-link" href="{prefix}predictions-{nav["prev_date"]}.html">&larr; {pd_lbl}</a>')
        else:
            legacy_parts.append('<span class="archive-nav-link disabled"></span>')
        cur_lbl = datetime.strptime(nav["current_date"], "%Y-%m-%d").strftime("%b %d")
        legacy_parts.append(f'<span class="archive-nav-current">{cur_lbl}{"" if is_arch else " (latest)"}</span>')
        if nav.get("next_date"):
            nd_lbl = datetime.strptime(nav["next_date"], "%Y-%m-%d").strftime("%b %d")
            legacy_parts.append(f'<a class="archive-nav-link" href="{prefix}predictions-{nav["next_date"]}.html">&rarr; {nd_lbl}</a>')
        else:
            legacy_parts.append('<span class="archive-nav-link disabled"></span>')
        legacy_parts.append('</div>')
        if is_arch:
            legacy_parts.append(
                f'<div class="archive-banner">Archived prediction round from {cur_lbl} &mdash; '
                f'<a href="../index.html">view latest predictions</a></div>')
        legacy_nav = "\n".join(legacy_parts)
        content = re.sub(
            r'<div class="archive-nav">.*?</div>\s*(?:<div class="archive-banner">.*?</div>)?\s*',
            '', content, flags=re.DOTALL)
        content = content.replace("<body>\n", "<body>\n" + legacy_nav + "\n", 1)

    html_path.write_text(content, encoding="utf-8")


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Compare model probabilities against market odds for upcoming fixtures.")
    parser.add_argument("--as-of", metavar="YYYY-MM-DD",
                        help="Demo mode: use matches from this past date as stand-in fixtures.")
    parser.add_argument("--html", nargs="?", const=True, default=False, metavar="PATH",
                        help="Also generate an HTML report (default: output/predictions_YYYY-MM-DD.html, or explicit PATH).")
    parser.add_argument("--archive", action="store_true",
                        help="Archive the HTML report (implies --html).")
    args = parser.parse_args()
    if args.archive and not args.html:
        args.html = True

    demo_mode = args.as_of is not None
    actuals = None

    print("=" * 64)
    print("UPCOMING FIXTURE PROBABILITY COMPARISON")
    print("=" * 64)

    if demo_mode:
        print(
            f"\n[DEMO MODE] Using historical date {args.as_of} as a stand-in"
            f" for upcoming fixtures — NOT live data"
        )
        fixtures, actuals = fetch_demo_fixtures(args.as_of)
        if fixtures.empty:
            print(f"\nNo matches found on {args.as_of} for the {len(TARGET_DIVS)} target leagues.")
            return
        print(f"Found {len(fixtures)} matches on {args.as_of} across: "
              f"{', '.join(sorted(fixtures['league'].unique()))}")
    else:
        print("\nFetching upcoming fixtures from football-data.co.uk...")
        try:
            fixtures = fetch_fixtures()
        except Exception as exc:
            logger.error("  football-data.co.uk fixtures fetch failed: %s", exc)
            run_status.record("football_data_fetch_error", f"fixtures.csv: {exc}")
            fixtures = pd.DataFrame()  # fall through to the TheSportsDB backup for all leagues
        if "_from_tsdb" not in fixtures.columns and not fixtures.empty:
            fixtures["_from_tsdb"] = False

        # Query TheSportsDB for leagues missing from football-data.co.uk AND for any later
        # dates in the 7-day window not covered by near-term/midweek fixtures.csv rows.
        tsdb_league_dates = compute_tsdb_missing_league_dates(fixtures, LEAGUE_NAMES)

        if tsdb_league_dates:
            n_day_queries = sum(len(ds) for ds in tsdb_league_dates.values())
            print(
                f"  Checking TheSportsDB backup for {len(tsdb_league_dates)} league(s) "
                f"({n_day_queries} uncovered day-queries): {', '.join(sorted(tsdb_league_dates))}"
            )
            tsdb_fx = fetch_tsdb_fixtures(league_dates=tsdb_league_dates)
            if not tsdb_fx.empty:
                print(f"  TheSportsDB found {len(tsdb_fx)} fixture(s) across: "
                      f"{', '.join(sorted(tsdb_fx['league'].unique()))}")
                fixtures = merge_fixtures_prefer_fd(fixtures, tsdb_fx)
            else:
                print("  TheSportsDB returned no additional upcoming fixtures.")

        if fixtures.empty:
            run_status.record("no_live_fixtures",
                              f"0 fixtures from football-data.co.uk and TheSportsDB for {len(TARGET_DIVS)} leagues")
            print(f"\nNo upcoming fixtures found for the {len(TARGET_DIVS)} target leagues.")
            print("This is expected during the off-season (June-August).")
            print("Tip: use --as-of YYYY-MM-DD to demo against a past matchday.")
            return

        n_tsdb = int(fixtures["_from_tsdb"].sum()) if "_from_tsdb" in fixtures.columns else 0
        n_fd = len(fixtures) - n_tsdb
        parts = []
        if n_fd:
            parts.append(f"{n_fd} from football-data.co.uk")
        if n_tsdb:
            parts.append(f"{n_tsdb} from TheSportsDB (no odds)")
        print(f"Found {len(fixtures)} upcoming fixtures ({', '.join(parts)}) across: "
              f"{', '.join(sorted(fixtures['league'].unique()))}")

    # Load historical data, cut off strictly before fixture date
    cfg = load_config()
    hist = load_historical_data()
    if demo_mode:
        cutoff = pd.Timestamp(args.as_of)
        train_data = hist[hist["date"] < cutoff]
        print(f"\nTraining on {len(train_data)} matches strictly before {args.as_of}")
    else:
        train_data = hist

    print("Fitting models...")
    elo, train_df, team_stats = build_elo_and_features(train_data, cfg)
    train_clean = train_df.dropna(subset=["target", "elo_diff"])
    ref_date = pd.Timestamp(args.as_of) if demo_mode else pd.Timestamp.now()
    elo_model, dc, xgb_model = fit_models(train_clean, ref_date)

    # Compute features and predictions ONCE
    fx_features = compute_fixture_features(fixtures, elo, team_stats)
    predictions = compute_all_predictions(
        fixtures, fx_features, elo_model, dc, xgb_model, actuals=actuals)

    # Render terminal
    render_terminal(predictions, demo_mode)

    print(f"\n{'=' * 64}")
    print("Probabilities shown are model estimates, not recommendations.")
    print("Highest probability = what the model considers most likely, not")
    print("value against the bookmaker's price.")
    if demo_mode:
        print("Actual results shown for gut-check only — this is not a backtest.")
    print("=" * 64)

    # Render HTML if requested
    if args.html:
        explicit_path = args.html if isinstance(args.html, str) else None
        html_path = render_html(predictions, demo_mode, args.as_of or "", output_path=explicit_path)
        print(f"\nHTML report written to: {html_path}")

        if args.archive:
            archive_dir = build_archive(html_path, predictions=predictions)
            print(f"Archive updated: {archive_dir}")


if __name__ == "__main__":
    main()
