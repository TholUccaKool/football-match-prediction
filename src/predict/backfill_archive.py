"""Backfill final scores and forward-test tallies into archived prediction snapshots.

Workflow:
1. For each archived round in ``archive/`` (``predictions-YYYY-MM-DD.json`` or legacy/FotMob
   ``predictions-YYYY-MM-DD.html``), load or parse the structured fixture snapshot.
2. Match fixtures against completed matches in ``data/processed/matches.parquet`` first
   using a ±1 day kickoff window and canonical/normalized team-name mappings (zero API calls).
3. Only for recent completed dates within the last 7 days that are not yet present in
   ``matches.parquet``, optionally query TheSportsDB ``eventsday`` using ``TSDB_API_KEY``
   with 4.2s pacing (never logging the API key, never failing the pipeline on errors).
4. Grade the Best-Calibrated 1X2 pick and Best All-Markets pick for each completed match,
   persist ``archive/predictions-YYYY-MM-DD.json``, and inject:
   - ``FT {home_goals} - {away_goals}`` in the center column of completed match rows
   - Hit/Miss/Push badges for Best-Calibrated 1X2 and Best All-Markets inside expanded drawers
   - A compact Forward-Test Tally banner at the top of archived pages (preserving all honest
     CLV and calibration caveats).
5. Print team-name match rate and matched/unmatched counts to stdout.
"""

from __future__ import annotations

import argparse
import html as html_mod
import json
import logging
import os
import re
import time
import unicodedata
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.data.build_dataset import _UNDERSTAT_TO_FD
from src.predict.team_mapping import TSDB_LEAGUE_IDS, _TSDB_TO_FD, _map_tsdb_team
from src.utils.io import get_processed_dir

ROOT_DIR = Path(__file__).resolve().parents[2]
OUTCOME_WORDS = {"H": "Home win", "D": "Draw", "A": "Away win"}
_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

TSDB_BACKFILL_DELAY = 4.2  # seconds between TheSportsDB requests
TSDB_RETRY_WAITS = (15, 30)
TSDB_FINISHED_STATUSES = {"FT", "Match Finished", "AET", "PEN", "FT_PEN"}

# Extra aliases observed between TheSportsDB / archive HTML and football-data.co.uk
_EXTRA_TEAM_ALIASES = {
    "Birmingham City": "Birmingham",
    "Nacional de Madeira": "Nacional",
    "Almería": "Almeria",
    "Leganés": "Leganes",
    "Córdoba": "Cordoba",
    "Braga": "Sp Braga",
    "Deportivo Alaves": "Alaves",
    "Atletico Madrid": "Ath Madrid",
    "Saint-Etienne": "St Etienne",
    "Sporting de Gijon": "Sp Gijon",
    "Gimnastic de Tarragona": "Gimnastic",
    "Castellon": "Castellon",
    "Cadiz": "Cadiz",
    "Malaga": "Malaga",
    "Vitoria de Guimaraes": "Guimaraes",
    "Maritimo": "Maritimo",
    "Pacos de Ferreira": "Pacos Ferreira",
    "Academico de Viseu": "Vizela",
    "Academico Viseu": "Academico Viseu",
    "Celta B": "Celta Fortuna",
    "PSV": "PSV Eindhoven",
    "AZ": "AZ Alkmaar",
    "FC Bayern Munich": "Bayern Munich",
    "Bayern München": "Bayern Munich",
    "1. FC Köln": "FC Koln",
    "1. FC Koln": "FC Koln",
    "1. FSV Mainz 05": "Mainz",
    "1. FC Union Berlin": "Union Berlin",
    "1. FC Heidenheim": "Heidenheim",
    "1. FC Heidenheim 1846": "Heidenheim",
    "SV Werder Bremen": "Werder Bremen",
    "Borussia Monchengladbach": "M'gladbach",
    "Tottenham Hotspur": "Tottenham",
    "Wolverhampton": "Wolves",
    "Nottingham": "Nott'm Forest",
    "Sheffield Wed": "Sheffield Weds",
    "Sheffield Utd": "Sheffield United",
    "Charlton Athletic": "Charlton",
    "QPR": "QPR",
    "West Brom": "West Brom",
    "Paris Saint Germain": "Paris SG",
    "Olympique Lyon": "Lyon",
    "Olympique Marseille": "Marseille",
    "AS Saint-Étienne": "St Etienne",
    "Stade de Reims": "Reims",
    "Stade Brestois": "Brest",
    "RC Strasbourg Alsace": "Strasbourg",
    "RC Strasbourg": "Strasbourg",
    "FC Lorient": "Lorient",
    "AJ Auxerre": "Auxerre",
    "Le Havre AC": "Le Havre",
    "Toulouse FC": "Toulouse",
    "LOSC Lille": "Lille",
    "FC Metz": "Metz",
    "Internazionale": "Inter",
    "AS Roma": "Roma",
    "SS Lazio": "Lazio",
    "SSC Napoli": "Napoli",
    "ACF Fiorentina": "Fiorentina",
    "Atalanta BC": "Atalanta",
    "Bologna FC": "Bologna",
    "Torino FC": "Torino",
    "Udinese Calcio": "Udinese",
    "Genoa CFC": "Genoa",
    "Cagliari Calcio": "Cagliari",
    "US Lecce": "Lecce",
    "Empoli FC": "Empoli",
    "Como 1907": "Como",
    "Venezia FC": "Venezia",
    "AC Monza": "Monza",
    "Parma Calcio": "Parma",
    "Frosinone Calcio": "Frosinone",
    "US Sassuolo": "Sassuolo",
    "SL Benfica": "Benfica",
    "FC Porto": "Porto",
    "SC Braga": "Sp Braga",
    "Boavista FC": "Boavista",
    "Gil Vicente FC": "Gil Vicente",
    "Rio Ave FC": "Rio Ave",
    "FC Famalicão": "Famalicao",
    "Famalicão": "Famalicao",
    "Moreirense FC": "Moreirense",
    "Casa Pia AC": "Casa Pia",
    "FC Arouca": "Arouca",
    "CD Santa Clara": "Santa Clara",
    "AVS Futebol SAD": "AVS",
    "SC Farense": "Farense",
    "CD Nacional": "Nacional",
    "Ajax Amsterdam": "Ajax",
    "AFC Ajax": "Ajax",
    "Feyenoord Rotterdam": "Feyenoord",
    "Sparta Rotterdam": "Sparta Rotterdam",
    "Go Ahead Eagles": "Go Ahead Eagles",
    "Heracles Almelo": "Heracles",
    "Almere City FC": "Almere City",
    "Willem II Tilburg": "Willem II",
    "NAC Breda": "NAC Breda",
}

_STRIP_TOKENS = {
    "fc", "cf", "cd", "sc", "sv", "rc", "ud", "ac", "as", "ss", "us",
    "afc", "ssc", "vfb", "vfl", "tsg", "ogc", "pec", "ado", "nec", "rkc",
    "sl", "sd", "ca", "rcd", "real", "club", "de", "1", "04", "05", "07",
}

BACKFILL_CSS = """\
/* ── Archive Backfill & Forward-Test Tracker ── */
.ft-score {
  display: inline-block;
  font-size: 0.78rem;
  font-weight: 700;
  color: #86EFAC;
  background: rgba(34, 197, 94, 0.14);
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
  background: #161618;
  border: 1px solid #323238;
  border-left: 3px solid #22C55E;
  color: #F4F4F5;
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
.ft-banner-title {
  font-weight: 700;
  font-size: 0.84rem;
  color: #F4F4F5;
}
.ft-banner-count {
  font-size: 0.74rem;
  color: #A1A1AA;
}
.ft-banner-stats {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 18px;
  font-size: 0.79rem;
  color: #E4E4E7;
  margin-bottom: 5px;
}
.ft-banner-caveat {
  font-size: 0.72rem;
  color: #A1A1AA;
}
"""

LEGACY_BACKFILL_CSS = """\
.ft-score {
  display: inline-block;
  font-size: 0.75rem;
  font-weight: 700;
  color: #166534;
  background: #dcfce7;
  border: 1px solid #86efac;
  border-radius: 4px;
  padding: 1px 6px;
  white-space: nowrap;
}
.outcome-badge {
  display: inline-block;
  font-size: 0.68rem;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 4px;
  text-transform: uppercase;
  vertical-align: middle;
}
.outcome-hit { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
.outcome-miss { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
.outcome-push { background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; }
.forward-test-banner {
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-left: 4px solid #16a34a;
  color: #1a1a1a;
  border-radius: 8px;
  padding: 10px 14px;
  margin-bottom: 14px;
  font-size: 0.82rem;
  line-height: 1.45;
}
.ft-banner-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 5px;
}
.ft-banner-title { font-weight: 700; font-size: 0.86rem; }
.ft-banner-count { font-size: 0.76rem; color: #555; }
.ft-banner-stats {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 16px;
  margin-bottom: 5px;
}
.ft-banner-caveat { font-size: 0.73rem; color: #666; }
"""


# ── Team Name Normalization ──────────────────────────────────────────────

def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def canonical_team_name(name: str) -> str:
    """Map a team name through existing TSDB/Understat/extra aliases to canonical FD name."""
    s = html_mod.unescape(str(name)).strip()
    if s in _TSDB_TO_FD:
        return _TSDB_TO_FD[s]
    if s in _UNDERSTAT_TO_FD:
        return _UNDERSTAT_TO_FD[s]
    if s in _EXTRA_TEAM_ALIASES:
        return _EXTRA_TEAM_ALIASES[s]
    ascii_s = _strip_accents(s)
    if ascii_s in _TSDB_TO_FD:
        return _TSDB_TO_FD[ascii_s]
    if ascii_s in _UNDERSTAT_TO_FD:
        return _UNDERSTAT_TO_FD[ascii_s]
    if ascii_s in _EXTRA_TEAM_ALIASES:
        return _EXTRA_TEAM_ALIASES[ascii_s]
    return s


def normalize_team_key(name: str) -> str:
    """Accent-stripped, punctuation-free, lowercase team key for fuzzy fallback matching."""
    canon = canonical_team_name(name)
    s = _strip_accents(canon).lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    tokens = [t for t in s.split() if t and t not in _STRIP_TOKENS]
    if not tokens:
        tokens = s.split()
    return " ".join(tokens)


# ── Pick Grading ─────────────────────────────────────────────────────────

def _infer_1x2_code(pick_text: str, home_team: str, away_team: str) -> str | None:
    pt = html_mod.unescape(pick_text).strip()
    if pt.lower() == "draw":
        return "D"
    m = re.match(r"^(.+?)\s+to\s+win$", pt, flags=re.IGNORECASE)
    if not m:
        return None
    winner = m.group(1).strip()
    if winner == home_team or normalize_team_key(winner) == normalize_team_key(home_team):
        return "H"
    if winner == away_team or normalize_team_key(winner) == normalize_team_key(away_team):
        return "A"
    return None


def grade_1x2_pick(
    pick_code: str | None,
    pick_text: str,
    home_team: str,
    away_team: str,
    home_goals: int,
    away_goals: int,
) -> str:
    """Return 'hit', 'miss', or 'unknown' for a 1X2 pick."""
    actual = "H" if home_goals > away_goals else ("A" if away_goals > home_goals else "D")
    code = pick_code or _infer_1x2_code(pick_text, home_team, away_team)
    if code not in {"H", "D", "A"}:
        return "unknown"
    return "hit" if code == actual else "miss"


def grade_market_pick(
    market: str,
    pick_text: str,
    home_team: str,
    away_team: str,
    home_goals: int,
    away_goals: int,
) -> str:
    """Return 'hit', 'miss', 'push', or 'unknown' for any market (1X2, O/U, BTTS, AH)."""
    mkt = (market or "").strip().upper()
    pt = html_mod.unescape(pick_text or "").strip()

    if mkt == "1X2":
        return grade_1x2_pick(None, pt, home_team, away_team, home_goals, away_goals)

    if mkt == "O/U":
        total = home_goals + away_goals
        m_ou = re.match(r"^(Over|Under)\s+([0-9]+(?:\.[0-9]+)?)", pt, flags=re.IGNORECASE)
        if not m_ou:
            return "unknown"
        side = m_ou.group(1).lower()
        line = float(m_ou.group(2))
        if side == "over":
            return "hit" if total > line else "miss"
        return "hit" if total <= line else "miss"

    if mkt == "BTTS":
        both_scored = home_goals > 0 and away_goals > 0
        low = pt.lower()
        if "both teams to score" in low or low == "yes":
            return "hit" if both_scored else "miss"
        if "kept clean" in low or low == "no":
            return "hit" if not both_scored else "miss"
        return "unknown"

    if mkt == "AH":
        m_ah = re.match(r"^(.+?)\s+covers\s+AH\s+([+-]?[0-9]+(?:\.[0-9]+)?)$", pt, flags=re.IGNORECASE)
        if not m_ah:
            return "unknown"
        team_str = m_ah.group(1).strip()
        line = float(m_ah.group(2))
        # In predict_fixtures.py, line is always the home team's Asian Handicap line.
        # Home covers when (home_goals - away_goals) + line > 0; away covers when < 0.
        adjusted = (home_goals - away_goals) + line
        is_home = (
            team_str == home_team
            or normalize_team_key(team_str) == normalize_team_key(home_team)
        )
        is_away = (
            team_str == away_team
            or normalize_team_key(team_str) == normalize_team_key(away_team)
        )
        if not is_home and not is_away:
            return "unknown"
        if abs(adjusted) < 1e-9:
            return "push"
        if is_home:
            return "hit" if adjusted > 0 else "miss"
        return "hit" if adjusted < 0 else "miss"

    return "unknown"


# ── Snapshot Serialization & HTML Parsing ────────────────────────────────

def build_snapshot_from_predictions(
    round_date: str,
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a JSON-serializable snapshot dict from live predict_fixtures predictions."""
    from src.predict.predict_fixtures import _best_overall_pick, _consensus_pick

    matches = []
    for idx, m in enumerate(predictions):
        best_all = _best_overall_pick(m)
        dt = m["date"]
        date_str = dt.strftime("%Y-%m-%d") if hasattr(dt, "strftime") else str(dt)[:10]
        kick_str = dt.strftime("%Y-%m-%dT%H:%M:%S") if hasattr(dt, "strftime") else str(dt)
        matches.append({
            "uid": m.get("_uid", f"match-{idx}"),
            "date": date_str,
            "kickoff": kick_str,
            "league": str(m["league"]),
            "home_team": str(m["home_team"]),
            "away_team": str(m["away_team"]),
            "best_1x2": {
                "pick": str(m["consensus"]["pick"]),
                "pick_text": _consensus_pick(m),
                "prob": round(float(m["consensus"]["avg_pct"]), 4),
                "unanimous": bool(m["consensus"].get("unanimous", False)),
                "no_market": bool(m["consensus"].get("no_market", False)),
            },
            "best_all": {
                "market": str(best_all["market"]),
                "pick_text": str(best_all["pick_text"]),
                "prob": round(float(best_all["prob"]), 4),
                "tag": str(best_all.get("tag", "")),
            },
            "actual": None,
        })

    return {
        "round_date": round_date,
        "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "template": "fotmob",
        "matches": matches,
    }


def parse_archive_html(html_path: Path) -> dict[str, Any]:
    """Parse either a FotMob-style or legacy archived HTML file into a snapshot dict."""
    m_date = re.search(r"predictions-(\d{4}-\d{2}-\d{2})\.html", html_path.name)
    round_date = m_date.group(1) if m_date else html_path.stem
    content = html_path.read_text(encoding="utf-8")

    if 'class="match-row-wrap"' in content:
        return _parse_fotmob_html(round_date, content)
    return _parse_legacy_html(round_date, content)


def _parse_fotmob_html(round_date: str, content: str) -> dict[str, Any]:
    matches: list[dict[str, Any]] = []

    date_starts = list(re.finditer(r'<div class="date-group" id="day-(\d{4}-\d{2}-\d{2})">', content))
    for i, dm in enumerate(date_starts):
        day_str = dm.group(1)
        start = dm.end()
        end = date_starts[i + 1].start() if i + 1 < len(date_starts) else len(content)
        day_chunk = content[start:end]

        league_starts = list(re.finditer(r'<section class="league-card" data-league="([^"]+)"', day_chunk))
        for j, lm in enumerate(league_starts):
            league = html_mod.unescape(lm.group(1))
            l_start = lm.end()
            l_end = league_starts[j + 1].start() if j + 1 < len(league_starts) else len(day_chunk)
            league_chunk = day_chunk[l_start:l_end]

            row_starts = list(re.finditer(r'<div class="match-row-wrap" id="(match-\d+)">', league_chunk))
            for k, rm in enumerate(row_starts):
                uid = rm.group(1)
                r_start = rm.end()
                r_end = row_starts[k + 1].start() if k + 1 < len(row_starts) else len(league_chunk)
                row_chunk = league_chunk[r_start:r_end]

                m_home = re.search(r'<div class="team-side home"><span class="team-name">([^<]+)</span>', row_chunk)
                m_away = re.search(r'<div class="team-side away">.*?<span class="team-name">([^<]+)</span>', row_chunk, flags=re.DOTALL)
                if not m_home or not m_away:
                    continue
                home_team = html_mod.unescape(m_home.group(1)).strip()
                away_team = html_mod.unescape(m_away.group(1)).strip()

                m_time = re.search(r'<span class="kickoff-time[^"]*">(\d{2}:\d{2})</span>', row_chunk)
                kick_hm = m_time.group(1) if m_time else "00:00"

                # Block 4: Best-Calibrated 1X2
                m_1x2 = re.search(
                    r'Best-Calibrated Pick \(1X2 Only\)</div>\s*'
                    r'<div class="compare-pick">([^<]+)</div>\s*'
                    r'<div class="compare-meta[^"]*">.*?<strong>([0-9.]+)%</strong>',
                    row_chunk, flags=re.DOTALL,
                )
                if m_1x2:
                    p1_text = html_mod.unescape(m_1x2.group(1)).strip()
                    p1_prob = round(float(m_1x2.group(2)) / 100.0, 4)
                    p1_code = _infer_1x2_code(p1_text, home_team, away_team) or "H"
                else:
                    p1_text, p1_prob, p1_code = "", 0.0, "H"

                # Block 4: Best Pick (All Markets)
                m_all = re.search(
                    r'Best Pick \(All Markets\)</div>\s*'
                    r'<div class="compare-pick">([^<]+)</div>\s*'
                    r'<div class="compare-meta[^"]*"><span class="mkt-chip[^"]*">([^<]+)</span>'
                    r'<strong>([0-9.]+)%</strong>',
                    row_chunk, flags=re.DOTALL,
                )
                if m_all:
                    pa_text = html_mod.unescape(m_all.group(1)).strip()
                    pa_mkt = html_mod.unescape(m_all.group(2)).strip()
                    pa_prob = round(float(m_all.group(3)) / 100.0, 4)
                else:
                    pa_text, pa_mkt, pa_prob = p1_text, "1X2", p1_prob

                matches.append({
                    "uid": uid,
                    "date": day_str,
                    "kickoff": f"{day_str}T{kick_hm}:00",
                    "league": league,
                    "home_team": home_team,
                    "away_team": away_team,
                    "best_1x2": {
                        "pick": p1_code,
                        "pick_text": p1_text,
                        "prob": p1_prob,
                    },
                    "best_all": {
                        "market": pa_mkt,
                        "pick_text": pa_text,
                        "prob": pa_prob,
                    },
                    "actual": None,
                })

    return {
        "round_date": round_date,
        "template": "fotmob",
        "matches": matches,
    }


def _parse_legacy_html(round_date: str, content: str) -> dict[str, Any]:
    # Extract Best Pick Every Match (All Markets) lookup keyed by (date, home, away)
    all_mkt_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    m_top = re.search(
        r'<div class="top-picks-hdr">Best Pick Every Match \(All Markets\)</div>.*?</ol></div>',
        content, flags=re.DOTALL,
    )
    if m_top:
        for li in re.finditer(
            r'<li class="top-pick-item" data-date="(\d{4}-\d{2}-\d{2})">'
            r'<span class="market-tag[^"]*">([^<]+)</span>'
            r'<span class="pick-name">([^<]+)</span>\s*'
            r'<span class="pick-matchup">\(([^)]+)\)</span>\s*&mdash;\s*'
            r'<span class="pick-pct">([0-9.]+)%</span>',
            m_top.group(0),
        ):
            d_str = li.group(1)
            mkt = html_mod.unescape(li.group(2)).strip()
            pick_text = html_mod.unescape(li.group(3)).strip()
            matchup = html_mod.unescape(li.group(4)).strip()
            prob = round(float(li.group(5)) / 100.0, 4)
            if " v " in matchup:
                ht, at = matchup.split(" v ", 1)
                all_mkt_lookup[(d_str, ht.strip(), at.strip())] = {
                    "market": mkt,
                    "pick_text": pick_text,
                    "prob": prob,
                }

    matches: list[dict[str, Any]] = []
    idx = 0
    date_starts = list(re.finditer(r'<div class="date-group" id="day-(\d{4}-\d{2}-\d{2})">', content))
    for i, dm in enumerate(date_starts):
        day_str = dm.group(1)
        start = dm.end()
        end = date_starts[i + 1].start() if i + 1 < len(date_starts) else len(content)
        day_chunk = content[start:end]

        league_starts = list(re.finditer(r'<div class="league-section">\s*<div class="league-hdr">([^<]+)</div>', day_chunk))
        for j, lm in enumerate(league_starts):
            league = html_mod.unescape(lm.group(1)).strip()
            l_start = lm.end()
            l_end = league_starts[j + 1].start() if j + 1 < len(league_starts) else len(day_chunk)
            league_chunk = day_chunk[l_start:l_end]

            card_starts = list(re.finditer(r'<div class="match-card">', league_chunk))
            for k, cm in enumerate(card_starts):
                c_start = cm.end()
                c_end = card_starts[k + 1].start() if k + 1 < len(card_starts) else len(league_chunk)
                card_chunk = league_chunk[c_start:c_end]

                m_teams = re.search(r'<div class="match-teams">(.*?)</div>', card_chunk, flags=re.DOTALL)
                if not m_teams:
                    continue
                teams_clean = re.sub(r'<[^>]+>.*?</[^>]+>', '', m_teams.group(1), flags=re.DOTALL)
                teams_clean = html_mod.unescape(teams_clean).strip()
                if " v " not in teams_clean:
                    continue
                home_team, away_team = [t.strip() for t in teams_clean.split(" v ", 1)]

                m_time = re.search(r'<div class="match-time">(\d{2}:\d{2})</div>', card_chunk)
                kick_hm = m_time.group(1) if m_time else "00:00"

                m_con = re.search(
                    r'<div class="consensus-badge">Model favors:\s*<strong>([^<]+)</strong>\s*&mdash;\s*([0-9.]+)%',
                    card_chunk,
                )
                if m_con:
                    p1_text = html_mod.unescape(m_con.group(1)).strip()
                    p1_prob = round(float(m_con.group(2)) / 100.0, 4)
                    p1_code = _infer_1x2_code(p1_text, home_team, away_team) or "H"
                else:
                    p1_text, p1_prob, p1_code = "", 0.0, "H"

                best_all = all_mkt_lookup.get(
                    (day_str, home_team, away_team),
                    {"market": "1X2", "pick_text": p1_text, "prob": p1_prob},
                )

                matches.append({
                    "uid": f"legacy-{idx}",
                    "date": day_str,
                    "kickoff": f"{day_str}T{kick_hm}:00",
                    "league": league,
                    "home_team": home_team,
                    "away_team": away_team,
                    "best_1x2": {
                        "pick": p1_code,
                        "pick_text": p1_text,
                        "prob": p1_prob,
                    },
                    "best_all": best_all,
                    "actual": None,
                })
                idx += 1

    return {
        "round_date": round_date,
        "template": "legacy",
        "matches": matches,
    }


# ── Parquet & TheSportsDB Result Lookups ─────────────────────────────────

class ParquetResultIndex:
    """Fast ±1 day lookup of completed matches from data/processed/matches.parquet."""

    def __init__(self, df: pd.DataFrame):
        self.exact: dict[tuple[date, str, str], tuple[int, int]] = {}
        self.norm: dict[tuple[date, str, str], tuple[int, int]] = {}
        self.dates_present: set[date] = set()
        self.max_date: date | None = None

        if df is None or df.empty:
            return

        dates = pd.to_datetime(df["date"]).dt.date
        self.max_date = dates.max()
        for row_date, ht, at, hg, ag in zip(
            dates,
            df["home_team"],
            df["away_team"],
            df["home_goals"],
            df["away_goals"],
        ):
            if pd.isna(hg) or pd.isna(ag):
                continue
            hg_i, ag_i = int(hg), int(ag)
            self.dates_present.add(row_date)
            ch, ca = canonical_team_name(ht), canonical_team_name(at)
            self.exact[(row_date, ch, ca)] = (hg_i, ag_i)
            nh, na = normalize_team_key(ht), normalize_team_key(at)
            self.norm[(row_date, nh, na)] = (hg_i, ag_i)

    def lookup(self, fixture_date: date, home_team: str, away_team: str) -> tuple[int, int] | None:
        ch, ca = canonical_team_name(home_team), canonical_team_name(away_team)
        nh, na = normalize_team_key(home_team), normalize_team_key(away_team)
        for delta in (0, -1, 1):
            d = fixture_date + timedelta(days=delta)
            hit = self.exact.get((d, ch, ca))
            if hit is not None:
                return hit
            hit = self.norm.get((d, nh, na))
            if hit is not None:
                return hit
        return None


def _tsdb_backfill_get(path_and_query: str, api_key: str) -> dict[str, Any] | None:
    """GET a TheSportsDB endpoint with 4.2s pacing and masked logging (never logs API key)."""
    url = f"https://www.thesportsdb.com/api/v1/json/{api_key}/{path_and_query}"
    n_retries = len(TSDB_RETRY_WAITS)
    for attempt in range(n_retries + 1):
        try:
            resp = requests.get(url, headers={"User-Agent": _USER_AGENT}, timeout=15)
        except Exception as exc:
            logger.warning("  TheSportsDB backfill request error for %s: %s", path_and_query, exc)
            time.sleep(TSDB_BACKFILL_DELAY)
            return None

        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt < n_retries:
                wait = TSDB_RETRY_WAITS[attempt]
                logger.warning(
                    "  TheSportsDB backfill HTTP %d for %s — backing off %ds (retry %d/%d)",
                    resp.status_code, path_and_query, wait, attempt + 1, n_retries,
                )
                time.sleep(wait)
                continue
            logger.warning("  TheSportsDB backfill HTTP %d for %s — giving up", resp.status_code, path_and_query)
            time.sleep(TSDB_BACKFILL_DELAY)
            return None

        time.sleep(TSDB_BACKFILL_DELAY)
        if resp.status_code != 200:
            logger.warning("  TheSportsDB backfill HTTP %d for %s", resp.status_code, path_and_query)
            return None
        try:
            return resp.json()
        except Exception as exc:
            logger.warning("  TheSportsDB backfill invalid JSON for %s: %s", path_and_query, exc)
            return None
    return None


def fetch_tsdb_completed_for_dates(
    league_dates: set[tuple[str, date]],
) -> dict[tuple[date, str, str], tuple[int, int]]:
    """Query TheSportsDB eventsday for recent completed (league, date) pairs."""
    if not league_dates:
        return {}

    api_key = os.getenv("TSDB_API_KEY", "").strip() or "123"
    results: dict[tuple[date, str, str], tuple[int, int]] = {}
    sorted_pairs = sorted(league_dates, key=lambda x: (x[1], x[0]))
    logger.info(
        "  Querying TheSportsDB eventsday for %d recent (league, date) pair(s) (%.1fs pacing)...",
        len(sorted_pairs), TSDB_BACKFILL_DELAY,
    )

    for league, day in sorted_pairs:
        tsdb_id = TSDB_LEAGUE_IDS.get(league)
        if tsdb_id is None:
            continue
        query = f"eventsday.php?d={day.isoformat()}&l={tsdb_id}"
        data = _tsdb_backfill_get(query, api_key)
        if not data:
            continue
        for ev in data.get("events") or []:
            status = (ev.get("strStatus") or "").strip()
            hs = ev.get("intHomeScore")
            as_ = ev.get("intAwayScore")
            if status not in TSDB_FINISHED_STATUSES or hs is None or as_ is None:
                continue
            try:
                hg_i, ag_i = int(hs), int(as_)
            except (TypeError, ValueError):
                continue
            ht = _map_tsdb_team(ev.get("strHomeTeam", ""))
            at = _map_tsdb_team(ev.get("strAwayTeam", ""))
            nh, na = normalize_team_key(ht), normalize_team_key(at)
            results[(day, nh, na)] = (hg_i, ag_i)

    return results


# ── Forward-Test Tally & HTML Injection ──────────────────────────────────

def compute_round_tally(matches: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute verified record + stated vs actual hit rate for a snapshot."""
    total = len(matches)
    verified = 0
    hits_1x2 = graded_1x2 = 0
    stated_1x2_sum = 0.0
    hits_all = graded_all = pushes_all = 0
    stated_all_sum = 0.0

    for m in matches:
        act = m.get("actual")
        if not act:
            continue
        verified += 1

        o1 = act.get("best_1x2_outcome")
        if o1 in {"hit", "miss"}:
            graded_1x2 += 1
            stated_1x2_sum += float(m.get("best_1x2", {}).get("prob", 0.0))
            if o1 == "hit":
                hits_1x2 += 1

        oa = act.get("best_all_outcome")
        if oa in {"hit", "miss"}:
            graded_all += 1
            stated_all_sum += float(m.get("best_all", {}).get("prob", 0.0))
            if oa == "hit":
                hits_all += 1
        elif oa == "push":
            pushes_all += 1

    return {
        "total": total,
        "verified": verified,
        "hits_1x2": hits_1x2,
        "graded_1x2": graded_1x2,
        "actual_1x2_pct": (hits_1x2 / graded_1x2 * 100.0) if graded_1x2 else None,
        "stated_1x2_pct": (stated_1x2_sum / graded_1x2 * 100.0) if graded_1x2 else None,
        "hits_all": hits_all,
        "graded_all": graded_all,
        "pushes_all": pushes_all,
        "actual_all_pct": (hits_all / graded_all * 100.0) if graded_all else None,
        "stated_all_pct": (stated_all_sum / graded_all * 100.0) if graded_all else None,
    }


def _render_forward_test_banner(tally: dict[str, Any]) -> str:
    if tally["verified"] == 0:
        return "<!-- FORWARD_TEST_START --><!-- FORWARD_TEST_END -->"

    stat_parts = []
    if tally["graded_1x2"] > 0:
        stat_parts.append(
            f'<span><strong>1X2 Best-Calibrated:</strong> '
            f'{tally["hits_1x2"]}/{tally["graded_1x2"]} '
            f'({tally["actual_1x2_pct"]:.1f}% actual vs {tally["stated_1x2_pct"]:.1f}% stated)</span>'
        )
    if tally["graded_all"] > 0:
        push_txt = f', {tally["pushes_all"]} push' if tally["pushes_all"] else ""
        stat_parts.append(
            f'<span><strong>All Markets:</strong> '
            f'{tally["hits_all"]}/{tally["graded_all"]} '
            f'({tally["actual_all_pct"]:.1f}% actual vs {tally["stated_all_pct"]:.1f}% stated{push_txt})</span>'
        )

    return (
        '<!-- FORWARD_TEST_START -->'
        '<section class="forward-test-banner tnum" aria-label="Forward-Test Tally">'
        '<div class="ft-banner-top">'
        '<span class="ft-banner-title">Forward-Test Tally (Verified Final Scores)</span>'
        f'<span class="ft-banner-count">{tally["verified"]} / {tally["total"]} matches verified</span>'
        '</div>'
        f'<div class="ft-banner-stats">{"".join(stat_parts)}</div>'
        '<div class="ft-banner-caveat">'
        'Honest caveat: forward-test hit rates track calibration only &mdash; '
        'models trail Pinnacle closing lines by -2.4% to -3.5% CLV in 8-season backtests, '
        'secondary markets run ~7pp overconfident, and BTTS is unvalidated against odds.'
        '</div>'
        '</section>'
        '<!-- FORWARD_TEST_END -->'
    )


def _outcome_badge_html(outcome: str | None) -> str:
    if outcome == "hit":
        return '<span class="outcome-badge outcome-hit">HIT</span>'
    if outcome == "miss":
        return '<span class="outcome-badge outcome-miss">MISS</span>'
    if outcome == "push":
        return '<span class="outcome-badge outcome-push">PUSH</span>'
    return ""


def _ensure_backfill_css(content: str, is_legacy: bool) -> str:
    if "<!-- BACKFILL_CSS_START -->" in content or ".forward-test-banner" in content:
        return content
    css_block = LEGACY_BACKFILL_CSS if is_legacy else BACKFILL_CSS
    snippet = f"\n/* <!-- BACKFILL_CSS_START --> */\n{css_block}/* <!-- BACKFILL_CSS_END --> */\n</style>"
    return content.replace("</style>", snippet, 1)


def update_archive_html(html_path: Path, snapshot: dict[str, Any]) -> bool:
    """Update an archived HTML page in-place with FT scores, hit/miss badges, and tally banner.

    Returns True if the file content changed.
    """
    if not html_path.exists():
        return False

    original = html_path.read_text(encoding="utf-8")
    tally = compute_round_tally(snapshot["matches"])
    if tally["verified"] == 0:
        return False

    is_fotmob = 'class="match-row-wrap"' in original
    content = _ensure_backfill_css(original, is_legacy=not is_fotmob)

    banner_html = _render_forward_test_banner(tally)
    if "<!-- FORWARD_TEST_START -->" in content:
        content = re.sub(
            r"<!-- FORWARD_TEST_START -->.*?<!-- FORWARD_TEST_END -->",
            banner_html,
            content,
            flags=re.DOTALL,
        )
    elif "<!-- ARCHIVE_BANNER_END -->" in content:
        content = content.replace(
            "<!-- ARCHIVE_BANNER_END -->",
            "<!-- ARCHIVE_BANNER_END -->\n" + banner_html,
            1,
        )
    elif '<div class="archive-banner">' in content:
        content = re.sub(
            r'(<div class="archive-banner">.*?</div>)',
            r"\1\n" + banner_html,
            content,
            count=1,
            flags=re.DOTALL,
        )

    if is_fotmob:
        content = _inject_fotmob_scores(content, snapshot["matches"])
    else:
        content = _inject_legacy_scores(content, snapshot["matches"])

    if content != original:
        html_path.write_text(content, encoding="utf-8")
        return True
    return False


def _inject_fotmob_scores(content: str, matches: list[dict[str, Any]]) -> str:
    by_uid = {m["uid"]: m for m in matches if m.get("actual")}
    if not by_uid:
        return content

    row_starts = list(re.finditer(r'<div class="match-row-wrap" id="(match-\d+)">', content))
    if not row_starts:
        return content

    out_parts: list[str] = []
    cursor = 0
    for i, rm in enumerate(row_starts):
        uid = rm.group(1)
        start = rm.start()
        end = row_starts[i + 1].start() if i + 1 < len(row_starts) else len(content)
        out_parts.append(content[cursor:start])
        block = content[start:end]
        cursor = end

        m = by_uid.get(uid)
        if not m:
            out_parts.append(block)
            continue

        act = m["actual"]
        hg, ag = act["home_goals"], act["away_goals"]
        res_word = OUTCOME_WORDS.get(act["result"], "")

        # 1. Center column: FT {hg} - {ag}
        ft_cell = f'<div class="kickoff-cell"><span class="ft-score tnum">FT {hg} - {ag}</span></div>'
        block = re.sub(
            r'<div class="kickoff-cell">.*?</div>',
            ft_cell,
            block,
            count=1,
            flags=re.DOTALL,
        )

        # 2. Expanded drawer Block 4: Hit/Miss badges on Best-Calibrated 1X2 & Best All-Markets
        b1 = _outcome_badge_html(act.get("best_1x2_outcome"))
        ba = _outcome_badge_html(act.get("best_all_outcome"))

        if b1:
            tag_1 = f'<!-- OUTCOME_1X2_START --> {b1}<!-- OUTCOME_1X2_END -->'
            if "<!-- OUTCOME_1X2_START -->" in block:
                block = re.sub(
                    r"<!-- OUTCOME_1X2_START -->.*?<!-- OUTCOME_1X2_END -->",
                    tag_1, block, count=1, flags=re.DOTALL,
                )
            else:
                block = re.sub(
                    r'(Best-Calibrated Pick \(1X2 Only\)</div>\s*<div class="compare-pick">[^<]+</div>\s*<div class="compare-meta[^"]*">.*?)(</div>)',
                    lambda mo: mo.group(1) + tag_1 + mo.group(2),
                    block,
                    count=1,
                    flags=re.DOTALL,
                )

        if ba:
            tag_a = f'<!-- OUTCOME_ALL_START --> {ba}<!-- OUTCOME_ALL_END -->'
            if "<!-- OUTCOME_ALL_START -->" in block:
                block = re.sub(
                    r"<!-- OUTCOME_ALL_START -->.*?<!-- OUTCOME_ALL_END -->",
                    tag_a, block, count=1, flags=re.DOTALL,
                )
            else:
                block = re.sub(
                    r'(Best Pick \(All Markets\)</div>\s*<div class="compare-pick">[^<]+</div>\s*<div class="compare-meta[^"]*">.*?)(</div>)',
                    lambda mo: mo.group(1) + tag_a + mo.group(2),
                    block,
                    count=1,
                    flags=re.DOTALL,
                )

        # 3. Actual result strip at bottom of Block 4
        strip = (
            f'<!-- ACTUAL_STRIP_START -->'
            f'<div class="actual-strip tnum">Full-Time Result: '
            f'<strong>FT {hg} - {ag}</strong> ({res_word})</div>'
            f'<!-- ACTUAL_STRIP_END -->'
        )
        if "<!-- ACTUAL_STRIP_START -->" in block:
            block = re.sub(
                r"<!-- ACTUAL_STRIP_START -->.*?<!-- ACTUAL_STRIP_END -->",
                strip, block, count=1, flags=re.DOTALL,
            )
        else:
            block = re.sub(
                r'(Second-Opinion Pick Comparison</span></div>\s*<div class="compare-grid">.*?</div>\s*</div>)(\s*</div>)',
                lambda mo: mo.group(1) + "\n" + strip + mo.group(2),
                block,
                count=1,
                flags=re.DOTALL,
            )

        out_parts.append(block)

    out_parts.append(content[cursor:])
    return "".join(out_parts)


def _inject_legacy_scores(content: str, matches: list[dict[str, Any]]) -> str:
    by_key = {
        (m["date"], m["home_team"], m["away_team"]): m
        for m in matches
        if m.get("actual")
    }
    if not by_key:
        return content

    date_starts = list(re.finditer(r'<div class="date-group" id="day-(\d{4}-\d{2}-\d{2})">', content))
    if not date_starts:
        return content

    out_parts: list[str] = []
    cursor = 0
    for i, dm in enumerate(date_starts):
        day_str = dm.group(1)
        d_start = dm.start()
        d_end = date_starts[i + 1].start() if i + 1 < len(date_starts) else len(content)
        out_parts.append(content[cursor:d_start])
        day_chunk = content[d_start:d_end]
        cursor = d_end

        card_starts = list(re.finditer(r'<div class="match-card">', day_chunk))
        if not card_starts:
            out_parts.append(day_chunk)
            continue

        c_parts: list[str] = []
        c_cursor = 0
        for j, cm in enumerate(card_starts):
            c_start = cm.start()
            c_end = card_starts[j + 1].start() if j + 1 < len(card_starts) else len(day_chunk)
            c_parts.append(day_chunk[c_cursor:c_start])
            card = day_chunk[c_start:c_end]
            c_cursor = c_end

            m_teams = re.search(r'<div class="match-teams">(.*?)</div>', card, flags=re.DOTALL)
            if not m_teams:
                c_parts.append(card)
                continue
            teams_clean = re.sub(r'<[^>]+>.*?</[^>]+>', '', m_teams.group(1), flags=re.DOTALL)
            teams_clean = html_mod.unescape(teams_clean).strip()
            if " v " not in teams_clean:
                c_parts.append(card)
                continue
            ht, at = [t.strip() for t in teams_clean.split(" v ", 1)]
            m = by_key.get((day_str, ht, at))
            if not m:
                c_parts.append(card)
                continue

            act = m["actual"]
            hg, ag = act["home_goals"], act["away_goals"]
            b1 = _outcome_badge_html(act.get("best_1x2_outcome"))
            ba = _outcome_badge_html(act.get("best_all_outcome"))
            ba_mkt = html_mod.escape(m.get("best_all", {}).get("market", "1X2"))

            # Replace match-time with FT score
            card = re.sub(
                r'<div class="match-time">.*?</div>',
                f'<div class="match-time"><span class="ft-score">FT {hg} - {ag}</span></div>',
                card,
                count=1,
                flags=re.DOTALL,
            )

            # Insert/update outcome summary line inside .match-detail
            detail_line = (
                f'<!-- LEGACY_OUTCOME_START -->'
                f'<div class="result-line">Full-Time: <strong>FT {hg} - {ag}</strong> '
                f'&middot; 1X2: {b1} &middot; Best All-Markets ({ba_mkt}): {ba}</div>'
                f'<!-- LEGACY_OUTCOME_END -->'
            )
            if "<!-- LEGACY_OUTCOME_START -->" in card:
                card = re.sub(
                    r"<!-- LEGACY_OUTCOME_START -->.*?<!-- LEGACY_OUTCOME_END -->",
                    detail_line, card, count=1, flags=re.DOTALL,
                )
            else:
                card = card.replace(
                    '<div class="match-detail">',
                    '<div class="match-detail">\n' + detail_line,
                    1,
                )

            c_parts.append(card)

        c_parts.append(day_chunk[c_cursor:])
        out_parts.append("".join(c_parts))

    out_parts.append(content[cursor:])
    return "".join(out_parts)


# ── Main Backfill Routine ────────────────────────────────────────────────

def backfill_archive(
    archive_dir: Path | None = None,
    parquet_path: Path | None = None,
    use_tsdb: bool = True,
    today: date | None = None,
) -> dict[str, Any]:
    """Run archive final-score backfill across all archived prediction rounds.

    Never raises on missing/unplayed matches or TSDB errors.
    Returns summary stats dict.
    """
    archive_dir = archive_dir or (ROOT_DIR / "archive")
    parquet_path = parquet_path or (get_processed_dir() / "matches.parquet")
    today = today or datetime.now().date()

    if not archive_dir.exists():
        print("Archive backfill: archive/ directory does not exist — skipping.")
        return {"total_fixtures": 0, "eligible_completed": 0, "matched": 0, "unmatched": 0}

    # Load matches.parquet
    if parquet_path.exists():
        hist_df = pd.read_parquet(parquet_path)
        pq_index = ParquetResultIndex(hist_df)
    else:
        logger.warning("Archive backfill: %s not found — parquet matching skipped.", parquet_path)
        pq_index = ParquetResultIndex(pd.DataFrame())

    html_files = sorted(archive_dir.glob("predictions-*.html"))
    if not html_files:
        print("Archive backfill: no archived HTML pages found.")
        return {"total_fixtures": 0, "eligible_completed": 0, "matched": 0, "unmatched": 0}

    # Step 1: Load or parse snapshots for every archived date
    snapshots: list[tuple[Path, Path, dict[str, Any]]] = []
    for html_path in html_files:
        json_path = html_path.with_suffix(".json")
        if json_path.exists():
            try:
                snap = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception:
                snap = parse_archive_html(html_path)
        else:
            snap = parse_archive_html(html_path)
        snapshots.append((html_path, json_path, snap))

    # Step 2: First pass — match against matches.parquet (0 API calls)
    recent_cutoff = today - timedelta(days=7)
    tsdb_needed_pairs: set[tuple[str, date]] = set()
    matched_parquet = 0
    already_verified = 0

    for _, _, snap in snapshots:
        for m in snap.get("matches", []):
            if m.get("actual"):
                already_verified += 1
                continue
            try:
                fdate = date.fromisoformat(m["date"])
            except Exception:
                continue

            score = pq_index.lookup(fdate, m["home_team"], m["away_team"])
            if score is not None:
                hg, ag = score
                _apply_actual(m, hg, ag, source="matches.parquet")
                matched_parquet += 1
            elif use_tsdb and recent_cutoff <= fdate <= today:
                # Only query TSDB for recent completed dates not yet covered in matches.parquet
                if pq_index.max_date is None or fdate > pq_index.max_date:
                    tsdb_needed_pairs.add((m["league"], fdate))

    # Step 3: Second pass — TheSportsDB eventsday for recent dates not in parquet
    matched_tsdb = 0
    if use_tsdb and tsdb_needed_pairs:
        tsdb_scores = fetch_tsdb_completed_for_dates(tsdb_needed_pairs)
        if tsdb_scores:
            for _, _, snap in snapshots:
                for m in snap.get("matches", []):
                    if m.get("actual"):
                        continue
                    try:
                        fdate = date.fromisoformat(m["date"])
                    except Exception:
                        continue
                    nh = normalize_team_key(m["home_team"])
                    na = normalize_team_key(m["away_team"])
                    score = None
                    for delta in (0, -1, 1):
                        score = tsdb_scores.get((fdate + timedelta(days=delta), nh, na))
                        if score is not None:
                            break
                    if score is not None:
                        _apply_actual(m, score[0], score[1], source="thesportsdb")
                        matched_tsdb += 1

    # Step 4: Persist JSON snapshots and update archived HTML pages
    total_fixtures = 0
    eligible_completed = 0
    total_matched = 0
    unmatched_completed = 0
    unplayed_future = 0
    html_updated = 0
    json_written = 0
    unmatched_samples: list[str] = []

    for html_path, json_path, snap in snapshots:
        for m in snap.get("matches", []):
            total_fixtures += 1
            try:
                fdate = date.fromisoformat(m["date"])
            except Exception:
                fdate = today
            if m.get("actual"):
                total_matched += 1
                eligible_completed += 1
            elif fdate < today:
                eligible_completed += 1
                unmatched_completed += 1
                if len(unmatched_samples) < 8:
                    unmatched_samples.append(f"{m['date']} {m['home_team']} vs {m['away_team']}")
            else:
                unplayed_future += 1

        new_json = json.dumps(snap, indent=2) + "\n"
        if not json_path.exists() or json_path.read_text(encoding="utf-8") != new_json:
            json_path.write_text(new_json, encoding="utf-8")
            json_written += 1

        if update_archive_html(html_path, snap):
            html_updated += 1

    match_rate = (total_matched / eligible_completed * 100.0) if eligible_completed else 100.0
    print("=" * 64)
    print("ARCHIVE FINAL-SCORE BACKFILL SUMMARY")
    print("=" * 64)
    print(f"  Archived rounds scanned : {len(snapshots)}")
    print(f"  Total archived fixtures : {total_fixtures} ({unplayed_future} upcoming/today)")
    print(f"  Completed fixtures      : {eligible_completed}")
    print(
        f"  Matched / Unmatched     : {total_matched} matched, {unmatched_completed} unmatched "
        f"(team-name match rate: {match_rate:.1f}%)"
    )
    print(
        f"  Match sources           : {already_verified} cached, "
        f"{matched_parquet} matches.parquet, {matched_tsdb} TheSportsDB"
    )
    print(f"  Files updated           : {json_written} JSON snapshot(s), {html_updated} HTML page(s)")
    if unmatched_samples:
        print(f"  Sample unmatched        : {', '.join(unmatched_samples[:5])}")
    print("=" * 64)

    return {
        "rounds": len(snapshots),
        "total_fixtures": total_fixtures,
        "eligible_completed": eligible_completed,
        "matched": total_matched,
        "unmatched": unmatched_completed,
        "unplayed_future": unplayed_future,
        "match_rate_pct": round(match_rate, 2),
        "matched_parquet": matched_parquet,
        "matched_tsdb": matched_tsdb,
        "html_updated": html_updated,
        "json_written": json_written,
    }


def _apply_actual(m: dict[str, Any], home_goals: int, away_goals: int, source: str) -> None:
    res = "H" if home_goals > away_goals else ("A" if away_goals > home_goals else "D")
    b1 = m.get("best_1x2") or {}
    ba = m.get("best_all") or {}
    o1 = grade_1x2_pick(
        b1.get("pick"),
        b1.get("pick_text", ""),
        m["home_team"],
        m["away_team"],
        home_goals,
        away_goals,
    )
    oa = grade_market_pick(
        ba.get("market", "1X2"),
        ba.get("pick_text", ""),
        m["home_team"],
        m["away_team"],
        home_goals,
        away_goals,
    )
    m["actual"] = {
        "home_goals": int(home_goals),
        "away_goals": int(away_goals),
        "result": res,
        "source": source,
        "best_1x2_outcome": o1,
        "best_all_outcome": oa,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill final scores and forward-test tallies into archive/ snapshots."
    )
    parser.add_argument(
        "--no-tsdb",
        action="store_true",
        help="Only match against data/processed/matches.parquet (skip TheSportsDB fallback).",
    )
    args = parser.parse_args()
    backfill_archive(use_tsdb=not args.no_tsdb)


if __name__ == "__main__":
    main()
