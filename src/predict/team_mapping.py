"""Shared TheSportsDB league IDs and team-name mappings to football-data.co.uk canonical names."""

TSDB_LEAGUE_IDS = {
    "EPL": 4328, "La Liga": 4335, "Serie A": 4332,
    "Bundesliga": 4331, "Ligue 1": 4334,
    "Championship": 4329, "Segunda Division": 4400,
    "Eredivisie": 4337, "Primeira Liga": 4344,
}

# TheSportsDB team name -> football-data.co.uk canonical name (matches.parquet)
_TSDB_TO_FD = {
    # La Liga
    "Deportivo Alavés": "Alaves", "Deportivo Alaves": "Alaves",
    "Athletic Bilbao": "Ath Bilbao",
    "Atlético Madrid": "Ath Madrid", "Atletico Madrid": "Ath Madrid",
    "Celta Vigo": "Celta",
    "Real Betis": "Betis", "Rayo Vallecano": "Vallecano",
    "Real Sociedad": "Sociedad", "Deportivo de A Coruña": "La Coruna",
    "Racing de Santander": "Santander", "Málaga": "Malaga", "Malaga": "Malaga",
    # EPL
    "Manchester City": "Man City", "Manchester United": "Man United",
    "Newcastle United": "Newcastle", "Nottingham Forest": "Nott'm Forest",
    "Leeds United": "Leeds", "Leicester City": "Leicester",
    "Wolverhampton Wanderers": "Wolves", "West Bromwich Albion": "West Brom",
    "West Ham United": "West Ham", "Brighton and Hove Albion": "Brighton",
    "Ipswich Town": "Ipswich", "Coventry City": "Coventry",
    "Sheffield United": "Sheffield United", "Hull City": "Hull",
    "Sunderland AFC": "Sunderland", "AFC Bournemouth": "Bournemouth",
    # Serie A
    "Inter Milan": "Inter", "AC Milan": "Milan",
    "Hellas Verona": "Verona",
    # Bundesliga
    "Borussia Dortmund": "Dortmund", "Eintracht Frankfurt": "Ein Frankfurt",
    "Borussia Mönchengladbach": "M'gladbach", "Bayer Leverkusen": "Leverkusen",
    "FC Cologne": "FC Koln", "SC Freiburg": "Freiburg",
    "TSG Hoffenheim": "Hoffenheim", "VfL Wolfsburg": "Wolfsburg",
    "Werder Bremen": "Werder Bremen", "FC Augsburg": "Augsburg",
    "Hertha Berlin": "Hertha", "Schalke 04": "Schalke 04",
    "SC Paderborn 07": "Paderborn", "Holstein Kiel": "Holstein Kiel",
    "FC St. Pauli": "St Pauli", "Mainz 05": "Mainz",
    "VfB Stuttgart": "Stuttgart", "Hamburger SV": "Hamburg",
    # Ligue 1
    "Paris Saint-Germain": "Paris SG", "AS Monaco": "Monaco",
    "Saint-Étienne": "St Etienne", "Stade Rennais": "Rennes",
    "Stade Brestois 29": "Brest", "Montpellier HSC": "Montpellier",
    "RC Lens": "Lens", "OGC Nice": "Nice",
    "Olympique Lyonnais": "Lyon", "Olympique de Marseille": "Marseille",
    "FC Nantes": "Nantes", "Stade de Reims": "Reims",
    "Clermont Foot": "Clermont", "Angers SCO": "Angers",
    # Eredivisie
    "NEC Nijmegen": "Nijmegen", "ADO Den Haag": "Den Haag",
    "Fortuna Sittard": "For Sittard", "RKC Waalwijk": "Waalwijk",
    "FC Twente": "Twente", "FC Utrecht": "Utrecht",
    "FC Groningen": "Groningen", "SC Heerenveen": "Heerenveen",
    "PEC Zwolle": "Zwolle", "SC Cambuur": "Cambuur",
    # Primeira Liga
    "Sporting CP": "Sp Lisbon", "Sporting Braga": "Sp Braga",
    "Vitória de Guimarães": "Guimaraes", "Marítimo": "Maritimo",
    "Estoril Praia": "Estoril", "Estrela Amadora": "Estrela",
    "Académico de Viseu": "Vizela", "Paços de Ferreira": "Pacos Ferreira",
    # La Liga (accent variant)
    "Espanyol": "Espanol",
    # Championship
    "Blackburn Rovers": "Blackburn", "Bolton Wanderers": "Bolton",
    "Preston North End": "Preston", "Norwich City": "Norwich",
    "Lincoln City": "Lincoln", "Queens Park Rangers": "QPR",
    "Swansea City": "Swansea", "Sheffield Wednesday": "Sheffield Weds",
    "Stoke City": "Stoke", "Cardiff City": "Cardiff",
    "Derby County": "Derby", "Huddersfield Town": "Huddersfield",
    "Plymouth Argyle": "Plymouth", "Wigan Athletic": "Wigan",
    "Peterborough United": "Peterboro", "Oxford United": "Oxford",
    "Portsmouth FC": "Portsmouth", "Luton Town": "Luton",
    # Segunda Division
    "Sporting de Gijón": "Sp Gijon", "Real Zaragoza": "Zaragoza",
    "CD Tenerife": "Tenerife", "Gimnàstic de Tarragona": "Gimnastic",
    "Real Sociedad B": "Sociedad B", "Castellón": "Castellon",
    "Real Oviedo": "Oviedo", "Cádiz": "Cadiz",
    "Celta Fortuna": "Celta Fortuna",
    "Real Valladolid": "Valladolid", "FC Andorra": "Andorra",
}


def _map_tsdb_team(name: str) -> str:
    """Map a TheSportsDB team name to its football-data.co.uk canonical name."""
    s = str(name).strip()
    if s in _TSDB_TO_FD:
        return _TSDB_TO_FD[s]
    import unicodedata
    ascii_s = "".join(
        ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch)
    )
    return _TSDB_TO_FD.get(ascii_s, s)
