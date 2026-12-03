"""Unit tests for 7-day TheSportsDB gap-fill, fixture deduplication, and team mappings."""

import unittest
from datetime import date

import numpy as np
import pandas as pd

from src.predict.predict_fixtures import (
    compute_tsdb_missing_league_dates,
    merge_fixtures_prefer_fd,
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


if __name__ == "__main__":
    unittest.main()
