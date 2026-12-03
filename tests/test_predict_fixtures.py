"""Unit tests for 7-day TheSportsDB gap-fill, fixture deduplication, and team mappings."""

import json
import re
import subprocess
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.predict.backfill_archive import parse_archive_html
from src.predict.predict_fixtures import (
    compute_tsdb_missing_league_dates,
    merge_fixtures_prefer_fd,
    render_html,
)
from src.predict.team_mapping import _TSDB_TO_FD, _map_tsdb_team


class TestFixtureGapFillAndMapping(unittest.TestCase):

    def test_deportivo_alaves_mapping(self):
        self.assertEqual(_TSDB_TO_FD["Deportivo Alaves"], "Alaves")
        self.assertEqual(_TSDB_TO_FD["Deportivo Alavés"], "Alaves")
        self.assertEqual(_map_tsdb_team("Deportivo Alaves"), "Alaves")
        self.assertEqual(_map_tsdb_team("Deportivo Alavés"), "Alaves")
        self.assertEqual(_map_tsdb_team("Espanyol"), "Espanol")

    def test_2026_27_promoted_and_tsdb_aliases(self):
        expected = {
            "Hull City": "Hull",
            "Coventry City": "Coventry",
            "SC Paderborn 07": "Paderborn",
            "SV Elversberg": "Elversberg",
            "Paris FC": "Paris FC",
            "Le Mans FC": "Le Mans",
            "Racing Santander": "Santander",
            "Racing de Santander": "Santander",
            "SC Telstar": "Telstar",
            "Birmingham City": "Birmingham",
            "Tottenham Hotspur": "Tottenham",
            "Almería": "Almeria",
            "Córdoba": "Cordoba",
            "Leganés": "Leganes",
            "Académico de Viseu": "Academico Viseu",
            "Celta Fortuna": "Celta B",
            "Nacional de Madeira": "Nacional",
            "Braga": "Sp Braga",
        }
        for tsdb_name, canonical in expected.items():
            self.assertEqual(_map_tsdb_team(tsdb_name), canonical)

    def test_midweek_fd_still_queries_later_weekend_dates(self):
        today = date(2026, 12, 3)
        fd = pd.DataFrame([
            {
                "date": pd.Timestamp("2026-12-03 20:00:00"),
                "league": "EPL",
                "home_team": "Tottenham",
                "away_team": "Fulham",
            },
            {
                "date": pd.Timestamp("2026-12-03 19:00:00"),
                "league": "La Liga",
                "home_team": "Betis",
                "away_team": "Sevilla",
            },
        ])
        missing = compute_tsdb_missing_league_dates(
            fd, leagues=["EPL", "La Liga", "Serie A"], today=today, window_days=7
        )
        # EPL & La Liga have Dec 3 in fixtures.csv -> must still query Dec 4..Dec 9 (including Sat Dec 5)
        expected_later = [date(2026, 12, d) for d in range(4, 10)]
        self.assertEqual(missing["EPL"], expected_later)
        self.assertEqual(missing["La Liga"], expected_later)
        self.assertIn(date(2026, 12, 5), missing["La Liga"])
        self.assertIn(date(2026, 12, 5), missing["EPL"])
        # Serie A has no rows in fixtures.csv -> queries all 7 days Dec 3..Dec 9
        self.assertEqual(missing["Serie A"], [date(2026, 12, d) for d in range(3, 10)])

    def test_merge_prefers_fixtures_csv_odds_over_tsdb(self):
        fd = pd.DataFrame([
            {
                "date": pd.Timestamp("2026-12-05 15:15:00"),
                "league": "La Liga",
                "home_team": "Alaves",
                "away_team": "Espanol",
                "home_odds": 2.15,
                "draw_odds": 3.20,
                "away_odds": 3.50,
                "_from_tsdb": False,
            },
        ])
        tsdb = pd.DataFrame([
            {
                # Duplicate of Alaves vs Espanol (with accented TSDB name + slightly different kickoff)
                "date": pd.Timestamp("2026-12-05 15:00:00"),
                "league": "La Liga",
                "home_team": "Deportivo Alavés",
                "away_team": "Espanyol",
                "home_odds": np.nan,
                "draw_odds": np.nan,
                "away_odds": np.nan,
                "_from_tsdb": True,
            },
            {
                # Distinct Saturday EPL match only in TSDB
                "date": pd.Timestamp("2026-12-05 15:00:00"),
                "league": "EPL",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "home_odds": np.nan,
                "draw_odds": np.nan,
                "away_odds": np.nan,
                "_from_tsdb": True,
            },
        ])

        merged = merge_fixtures_prefer_fd(fd, tsdb)
        self.assertEqual(len(merged), 2)

        alaves_row = merged[merged["league"] == "La Liga"].iloc[0]
        self.assertFalse(alaves_row["_from_tsdb"])
        self.assertAlmostEqual(alaves_row["home_odds"], 2.15)
        self.assertEqual(alaves_row["home_team"], "Alaves")

        epl_row = merged[merged["league"] == "EPL"].iloc[0]
        self.assertTrue(epl_row["_from_tsdb"])
        self.assertEqual(epl_row["home_team"], "Arsenal")

    def test_render_html_slip_generator_my_slip_and_js_valid(self):
        preds = []
        for idx, (ht, at, p_h, p_d, p_a, p_o, p_b) in enumerate([
            ("Arsenal", "Chelsea", 0.62, 0.22, 0.16, 0.68, 0.61),
            ("Liverpool", "Everton", 0.70, 0.18, 0.12, 0.71, 0.55),
            ("Man City", "Leeds", 0.74, 0.16, 0.10, 0.75, 0.52),
            ("Alaves", "Espanol", 0.48, 0.28, 0.24, 0.41, 0.45),
        ]):
            vec = np.array([p_h, p_d, p_a])
            preds.append({
                "home_team": ht,
                "away_team": at,
                "date": pd.Timestamp("2026-12-05 15:00:00"),
                "league": "EPL" if idx < 3 else "La Liga",
                "probs": {"Market": vec, "Elo": vec, "Dixon-Coles": vec, "XGBoost": vec},
                "consensus": {
                    "pick": "H",
                    "avg_pct": p_h,
                    "unanimous": True,
                    "n_sources": 4,
                    "no_market": False,
                },
                "over_under": {
                    "model_over": p_o,
                    "model_under": 1.0 - p_o,
                    "market": {"over": p_o, "under": 1.0 - p_o},
                },
                "btts": {"yes": p_b, "no": 1.0 - p_b},
                "correct_score": [("2-1", 0.11), ("2-0", 0.10)],
                "asian_handicap": {
                    "line": -0.5,
                    "home_cover": p_h,
                    "push": 0.0,
                    "home_lose": 1.0 - p_h,
                    "market": {"home_cover": p_h, "away_cover": 1.0 - p_h},
                },
            })

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "predictions-2026-12-05.html"
            render_html(preds, demo_mode=False, as_of_date="2026-12-05", output_path=out_path)
            html_txt = out_path.read_text(encoding="utf-8")

            # Slip Generator & Auto-Slip presets
            self.assertIn('id="slip-gen-card"', html_txt)
            self.assertIn("Second-Opinion Slip Generator", html_txt)
            self.assertIn("Calibrated 1X2 Only (Recommended)", html_txt)
            self.assertIn("All Markets (~7pp overconfident)", html_txt)
            self.assertIn("Include unvalidated BTTS", html_txt)
            self.assertIn("Recommended Single", html_txt)
            self.assertIn("2-Leg Double", html_txt)
            self.assertIn("Load into My Slip", html_txt)

            # My Slip drawer + tap buttons + caveats + 18+ footer + backfill marker
            self.assertIn('id="my-slip-shell"', html_txt)
            self.assertIn('id="my-slip-drawer"', html_txt)
            self.assertIn("toggleSlipLeg(", html_txt)
            self.assertIn("Calibration &amp; Market Reality", html_txt)
            self.assertIn("Informational &amp; Statistical Research Only", html_txt)
            self.assertIn("<!-- FORWARD_TEST_START -->", html_txt)

            # Embedded JSON payload valid & complete
            m_json = re.search(
                r"<script type='application/json' id='match-picks-data'>(.*?)</script>",
                html_txt,
                flags=re.DOTALL,
            )
            self.assertIsNotNone(m_json)
            data = json.loads(m_json.group(1))
            self.assertEqual(len(data), 4)
            self.assertEqual(data["match-0"]["best_1x2_key"], "1x2_H")
            self.assertTrue(data["match-0"]["picks"]["btts_yes"]["unvalidated"])

            # Validate JS syntax with node --check
            js_blocks = re.findall(r"<script>(.*?)</script>", html_txt, flags=re.DOTALL)
            self.assertTrue(js_blocks)
            js_file = Path(tmp) / "check.js"
            js_file.write_text("\n".join(js_blocks), encoding="utf-8")
            proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"node --check failed: {proc.stderr}")

            # Backfill archive parser compatibility
            parsed = parse_archive_html(out_path)
            self.assertEqual(len(parsed["matches"]), 4)
            self.assertEqual(parsed["matches"][0]["home_team"], "Arsenal")
            self.assertEqual(parsed["matches"][3]["home_team"], "Alaves")


if __name__ == "__main__":
    unittest.main()
