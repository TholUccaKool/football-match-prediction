"""Unit tests for archive final-score backfill and forward-test tracker."""

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.predict.backfill_archive import (
    ParquetResultIndex,
    backfill_archive,
    canonical_team_name,
    compute_round_tally,
    grade_1x2_pick,
    grade_market_pick,
    normalize_team_key,
    parse_archive_html,
    update_archive_html,
)


SAMPLE_FOTMOB_HTML = """<!DOCTYPE html>
<html lang='en'>
<head>
<meta charset='utf-8'>
<title>The Second Opinion &middot; Predictions 2026-12-01</title>
<style>body { background: #09090B; }</style>
</head>
<body>
<main class="container">
<!-- ARCHIVE_BANNER_START --><div class="archive-banner"><span>Archived prediction round from <strong>Dec 01, 2026</strong></span><a href="../index.html">View latest predictions &rarr;</a></div><!-- ARCHIVE_BANNER_END -->
<!-- FORWARD_TEST_START --><!-- FORWARD_TEST_END -->
<div class="date-group" id="day-2026-12-01">
<section class="league-card" data-league="EPL" data-league-short="EPL"><div class="league-hdr"><span>England - Premier League</span><span class="league-cnt tnum">2</span></div>
<div class="match-row-wrap" id="match-0">
<div class="match-row" role="button" tabindex="0" aria-expanded="false" onclick="toggleMatch(this)"><div class="team-side home"><span class="team-name">Chelsea</span></div><div class="kickoff-cell"><span class="kickoff-time tnum">19:30</span></div><div class="team-side away"><span class="team-name">Crystal Palace</span></div></div>
<div class="match-drawer">
<div class="drawer-grid">
<div class="drawer-block">
<div class="block-hdr"><span class="block-title">Second-Opinion Pick Comparison</span></div>
<div class="compare-grid">
<div class="compare-card"><div class="compare-label">Best-Calibrated Pick (1X2 Only)</div><div class="compare-pick">Chelsea to win</div><div class="compare-meta tnum"><span class="mkt-chip mkt-1x2">1X2</span><strong>60.0%</strong> &middot; all sources agree</div></div>
<div class="compare-card"><div class="compare-label">Best Pick (All Markets)</div><div class="compare-pick">Over 2.5 goals</div><div class="compare-meta tnum"><span class="mkt-chip mkt-ou">O/U</span><strong>72.0%</strong> &middot; ~7pp overconfident</div></div>
</div>
</div>
</div>
</div>
</div>
<div class="match-row-wrap" id="match-1">
<div class="match-row" role="button" tabindex="0" aria-expanded="false" onclick="toggleMatch(this)"><div class="team-side home"><span class="team-name">Hull</span></div><div class="kickoff-cell"><span class="kickoff-time tnum">19:45</span></div><div class="team-side away"><span class="team-name">Nott&#x27;m Forest</span></div></div>
<div class="match-drawer">
<div class="drawer-grid">
<div class="drawer-block">
<div class="block-hdr"><span class="block-title">Second-Opinion Pick Comparison</span></div>
<div class="compare-grid">
<div class="compare-card"><div class="compare-label">Best-Calibrated Pick (1X2 Only)</div><div class="compare-pick">Nott&#x27;m Forest to win</div><div class="compare-meta tnum"><span class="mkt-chip mkt-1x2">1X2</span><strong>45.0%</strong> &middot; all sources agree</div></div>
<div class="compare-card"><div class="compare-label">Best Pick (All Markets)</div><div class="compare-pick">Hull covers AH +0.5</div><div class="compare-meta tnum"><span class="mkt-chip mkt-ah">AH</span><strong>60.0%</strong> &middot; ~7pp overconfident</div></div>
</div>
</div>
</div>
</div>
</div>
</section>
</div>
</main>
<script>(function(){ console.log('ok'); })();</script>
</body>
</html>
"""


class TestBackfillArchive(unittest.TestCase):

    def test_team_name_normalization(self):
        self.assertEqual(canonical_team_name("Manchester United"), "Man United")
        self.assertEqual(canonical_team_name("Atlético Madrid"), "Ath Madrid")
        self.assertEqual(canonical_team_name("Birmingham City"), "Birmingham")
        self.assertEqual(normalize_team_key("Almería"), normalize_team_key("Almeria"))
        self.assertEqual(normalize_team_key("FC Koln"), normalize_team_key("1. FC Köln"))

    def test_grade_1x2_and_markets(self):
        self.assertEqual(grade_1x2_pick("H", "Chelsea to win", "Chelsea", "Arsenal", 2, 1), "hit")
        self.assertEqual(grade_1x2_pick("H", "Chelsea to win", "Chelsea", "Arsenal", 1, 1), "miss")
        self.assertEqual(grade_1x2_pick(None, "Draw", "Chelsea", "Arsenal", 1, 1), "hit")

        self.assertEqual(grade_market_pick("O/U", "Over 2.5 goals", "A", "B", 2, 1), "hit")
        self.assertEqual(grade_market_pick("O/U", "Under 2.5 goals", "A", "B", 1, 1), "hit")
        self.assertEqual(grade_market_pick("O/U", "Under 2.5 goals", "A", "B", 2, 1), "miss")

        self.assertEqual(grade_market_pick("BTTS", "Both teams to score", "A", "B", 1, 1), "hit")
        self.assertEqual(grade_market_pick("BTTS", "One or both teams kept clean", "A", "B", 2, 0), "hit")
        self.assertEqual(grade_market_pick("BTTS", "One or both teams kept clean", "A", "B", 2, 1), "miss")

        # AH: home line -0.5, home wins 1-0 -> home covers
        self.assertEqual(grade_market_pick("AH", "A covers AH -0.5", "A", "B", 1, 0), "hit")
        # AH: home line -1, home wins 1-0 -> push
        self.assertEqual(grade_market_pick("AH", "A covers AH -1", "A", "B", 1, 0), "push")
        # AH: home line -0.5, away pick (away covers when home loses AH, i.e. draw or away win)
        self.assertEqual(grade_market_pick("AH", "B covers AH -0.5", "A", "B", 1, 1), "hit")
        self.assertEqual(grade_market_pick("AH", "B covers AH -0.5", "A", "B", 2, 1), "miss")

    def test_parquet_lookup_plus_minus_one_day(self):
        df = pd.DataFrame([
            {
                "date": pd.Timestamp("2026-12-02 20:00:00"),
                "league": "EPL",
                "home_team": "Chelsea",
                "away_team": "Crystal Palace",
                "home_goals": 3,
                "away_goals": 1,
                "result": "H",
            }
        ])
        idx = ParquetResultIndex(df)
        self.assertEqual(idx.lookup(date(2026, 12, 1), "Chelsea", "Crystal Palace"), (3, 1))
        self.assertEqual(idx.lookup(date(2026, 12, 2), "Chelsea", "Crystal Palace"), (3, 1))
        self.assertEqual(idx.lookup(date(2026, 12, 3), "Chelsea", "Crystal Palace"), (3, 1))
        self.assertIsNone(idx.lookup(date(2026, 11, 28), "Chelsea", "Crystal Palace"))

    def test_end_to_end_fotmob_backfill_and_idempotency(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            arch_dir = tmp_dir / "archive"
            arch_dir.mkdir()
            html_file = arch_dir / "predictions-2026-12-01.html"
            html_file.write_text(SAMPLE_FOTMOB_HTML, encoding="utf-8")

            pq_file = tmp_dir / "matches.parquet"
            pd.DataFrame([
                {
                    "date": pd.Timestamp("2026-12-01 19:30:00"),
                    "league": "EPL",
                    "home_team": "Chelsea",
                    "away_team": "Crystal Palace",
                    "home_goals": 2,
                    "away_goals": 1,
                    "result": "H",
                },
                {
                    "date": pd.Timestamp("2026-12-01 19:45:00"),
                    "league": "EPL",
                    "home_team": "Hull",
                    "away_team": "Nott'm Forest",
                    "home_goals": 1,
                    "away_goals": 1,
                    "result": "D",
                },
            ]).to_parquet(pq_file)

            with patch("src.predict.backfill_archive.fetch_tsdb_completed_for_dates") as mock_tsdb:
                stats = backfill_archive(
                    archive_dir=arch_dir,
                    parquet_path=pq_file,
                    use_tsdb=True,
                    today=date(2026, 12, 3),
                )
                # Zero TSDB calls because both matched in matches.parquet!
                mock_tsdb.assert_not_called()

            self.assertEqual(stats["matched"], 2)
            self.assertEqual(stats["unmatched"], 0)
            self.assertEqual(stats["match_rate_pct"], 100.0)

            snap = json.loads((arch_dir / "predictions-2026-12-01.json").read_text(encoding="utf-8"))
            self.assertEqual(len(snap["matches"]), 2)
            self.assertEqual(snap["matches"][0]["actual"]["best_1x2_outcome"], "hit")
            self.assertEqual(snap["matches"][0]["actual"]["best_all_outcome"], "hit")
            self.assertEqual(snap["matches"][1]["actual"]["best_1x2_outcome"], "miss")
            self.assertEqual(snap["matches"][1]["actual"]["best_all_outcome"], "hit")

            updated_html = html_file.read_text(encoding="utf-8")
            self.assertIn("FT 2 - 1", updated_html)
            self.assertIn("FT 1 - 1", updated_html)
            self.assertIn("Forward-Test Tally", updated_html)
            self.assertIn("Pinnacle closing lines", updated_html)
            self.assertIn("outcome-hit", updated_html)
            self.assertIn("outcome-miss", updated_html)

            # Re-running must be idempotent (no duplicate badges or banners)
            changed = update_archive_html(html_file, snap)
            self.assertFalse(changed)
            self.assertEqual(updated_html.count('class="forward-test-banner'), 1)


if __name__ == "__main__":
    unittest.main()
