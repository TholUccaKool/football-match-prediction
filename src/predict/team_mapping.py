"""Shared TheSportsDB league IDs and team-name mappings to football-data.co.uk canonical names."""

import unicodedata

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
    "Athletic Bilbao": "Ath Bilbao", "Athletic Club": "Ath Bilbao",
    "Atlético Madrid": "Ath Madrid", "Atletico Madrid": "Ath Madrid",
    "Celta Vigo": "Celta", "RC Celta de Vigo": "Celta",
    "Real Betis": "Betis", "Rayo Vallecano": "Vallecano",
    "Real Sociedad": "Sociedad",
    "Deportivo de A Coruña": "La Coruna", "Deportivo La Coruña": "La Coruna",
    "Deportivo La Coruna": "La Coruna",
    "Racing de Santander": "Santander", "Racing Santander": "Santander",
    "Málaga": "Malaga", "Malaga": "Malaga",
    "Espanyol": "Espanol", "RCD Espanyol": "Espanol",
    "Elche CF": "Elche", "Getafe CF": "Getafe", "CA Osasuna": "Osasuna",
    "Levante UD": "Levante", "UD Levante": "Levante",
    "Sevilla FC": "Sevilla", "Valencia CF": "Valencia", "Villarreal CF": "Villarreal",
    # EPL
    "Manchester City": "Man City", "Manchester United": "Man United",
    "Newcastle United": "Newcastle", "Nottingham Forest": "Nott'm Forest",
    "Leeds United": "Leeds", "Leicester City": "Leicester",
    "Wolverhampton Wanderers": "Wolves", "West Bromwich Albion": "West Brom",
    "West Ham United": "West Ham",
    "Brighton and Hove Albion": "Brighton", "Brighton & Hove Albion": "Brighton",
    "Tottenham Hotspur": "Tottenham",
    "Ipswich Town": "Ipswich", "Coventry City": "Coventry",
    "Sheffield United": "Sheffield United", "Sheffield Utd": "Sheffield United",
    "Hull City": "Hull",
    "Sunderland AFC": "Sunderland", "AFC Bournemouth": "Bournemouth",
    # Serie A
    "Inter Milan": "Inter", "Internazionale": "Inter",
    "AC Milan": "Milan", "Hellas Verona": "Verona",
    "AS Roma": "Roma", "SS Lazio": "Lazio", "SSC Napoli": "Napoli",
    "ACF Fiorentina": "Fiorentina", "Atalanta BC": "Atalanta",
    "Bologna FC": "Bologna", "Torino FC": "Torino", "Udinese Calcio": "Udinese",
    "Genoa CFC": "Genoa", "Cagliari Calcio": "Cagliari", "US Lecce": "Lecce",
    "Como 1907": "Como", "Venezia FC": "Venezia", "AC Monza": "Monza",
    "Parma Calcio": "Parma", "Parma Calcio 1913": "Parma",
    "Frosinone Calcio": "Frosinone", "US Sassuolo": "Sassuolo",
    # Bundesliga
    "FC Bayern Munich": "Bayern Munich", "Bayern München": "Bayern Munich",
    "Borussia Dortmund": "Dortmund", "Eintracht Frankfurt": "Ein Frankfurt",
    "Borussia Mönchengladbach": "M'gladbach", "Borussia Monchengladbach": "M'gladbach",
    "Bayer Leverkusen": "Leverkusen",
    "FC Cologne": "FC Koln", "1. FC Köln": "FC Koln", "1. FC Koln": "FC Koln",
    "SC Freiburg": "Freiburg", "TSG Hoffenheim": "Hoffenheim",
    "VfL Wolfsburg": "Wolfsburg",
    "Werder Bremen": "Werder Bremen", "SV Werder Bremen": "Werder Bremen",
    "FC Augsburg": "Augsburg", "Hertha Berlin": "Hertha",
    "Schalke 04": "Schalke 04", "FC Schalke 04": "Schalke 04",
    "SC Paderborn 07": "Paderborn", "Holstein Kiel": "Holstein Kiel",
    "SV Elversberg": "Elversberg",
    "FC St. Pauli": "St Pauli",
    "Mainz 05": "Mainz", "1. FSV Mainz 05": "Mainz",
    "1. FC Union Berlin": "Union Berlin",
    "VfB Stuttgart": "Stuttgart", "Hamburger SV": "Hamburg",
    # Ligue 1
    "Paris Saint-Germain": "Paris SG", "Paris Saint Germain": "Paris SG",
    "Paris FC": "Paris FC",
    "AS Monaco": "Monaco",
    "Saint-Étienne": "St Etienne", "AS Saint-Étienne": "St Etienne",
    "Stade Rennais": "Rennes", "Stade Brestois 29": "Brest",
    "Montpellier HSC": "Montpellier",
    "RC Lens": "Lens", "OGC Nice": "Nice",
    "Olympique Lyonnais": "Lyon", "Olympique de Marseille": "Marseille",
    "FC Nantes": "Nantes", "Stade de Reims": "Reims",
    "Clermont Foot": "Clermont", "Angers SCO": "Angers",
    "Le Mans FC": "Le Mans", "Le Havre AC": "Le Havre",
    "RC Strasbourg": "Strasbourg", "RC Strasbourg Alsace": "Strasbourg",
    "FC Lorient": "Lorient", "AJ Auxerre": "Auxerre",
    "LOSC Lille": "Lille", "Toulouse FC": "Toulouse", "ESTAC Troyes": "Troyes",
    # Eredivisie
    "NEC Nijmegen": "Nijmegen", "ADO Den Haag": "Den Haag",
    "Fortuna Sittard": "For Sittard", "RKC Waalwijk": "Waalwijk",
    "FC Twente": "Twente", "FC Utrecht": "Utrecht",
    "FC Groningen": "Groningen", "SC Heerenveen": "Heerenveen",
    "PEC Zwolle": "Zwolle", "SC Cambuur": "Cambuur",
    "SC Telstar": "Telstar", "Telstar 1963": "Telstar",
    "Excelsior Rotterdam": "Excelsior", "SBV Excelsior": "Excelsior",
    "Willem II Tilburg": "Willem II",
    "PSV": "PSV Eindhoven", "AZ": "AZ Alkmaar",
    "AFC Ajax": "Ajax", "Ajax Amsterdam": "Ajax",
    "Feyenoord Rotterdam": "Feyenoord",
    # Primeira Liga
    "Sporting CP": "Sp Lisbon",
    "Sporting Braga": "Sp Braga", "SC Braga": "Sp Braga", "Braga": "Sp Braga",
    "Vitória de Guimarães": "Guimaraes", "Vitoria de Guimaraes": "Guimaraes",
    "Marítimo": "Maritimo", "Estoril Praia": "Estoril",
    "Estrela Amadora": "Estrela",
    "Académico de Viseu": "Academico Viseu", "Academico de Viseu": "Academico Viseu",
    "Paços de Ferreira": "Pacos Ferreira",
    "Nacional de Madeira": "Nacional", "CD Nacional": "Nacional",
    "Famalicão": "Famalicao", "FC Famalicão": "Famalicao", "FC Famalicao": "Famalicao",
    "FC Alverca": "Alverca", "FC Arouca": "Arouca",
    "SL Benfica": "Benfica", "FC Porto": "Porto",
    "Casa Pia AC": "Casa Pia", "Gil Vicente FC": "Gil Vicente",
    "Moreirense FC": "Moreirense", "Rio Ave FC": "Rio Ave",
    "CD Santa Clara": "Santa Clara",
    # Championship
    "Birmingham City": "Birmingham",
    "Blackburn Rovers": "Blackburn", "Bolton Wanderers": "Bolton",
    "Charlton Athletic": "Charlton",
    "Preston North End": "Preston", "Norwich City": "Norwich",
    "Lincoln City": "Lincoln", "Queens Park Rangers": "QPR",
    "Swansea City": "Swansea", "Sheffield Wednesday": "Sheffield Weds",
    "Stoke City": "Stoke", "Cardiff City": "Cardiff",
    "Derby County": "Derby", "Huddersfield Town": "Huddersfield",
    "Plymouth Argyle": "Plymouth", "Wigan Athletic": "Wigan",
    "Peterborough United": "Peterboro", "Oxford United": "Oxford",
    "Portsmouth FC": "Portsmouth", "Luton Town": "Luton",
    "Wrexham AFC": "Wrexham",
    # Segunda Division
    "Sporting de Gijón": "Sp Gijon", "Real Zaragoza": "Zaragoza",
    "CD Tenerife": "Tenerife", "Gimnàstic de Tarragona": "Gimnastic",
    "Real Sociedad B": "Sociedad B",
    "Castellón": "Castellon", "CD Castellón": "Castellon",
    "Real Oviedo": "Oviedo", "Cádiz": "Cadiz",
    "Celta Fortuna": "Celta B", "Celta Vigo B": "Celta B",
    "Real Valladolid": "Valladolid", "FC Andorra": "Andorra",
    "Almería": "Almeria", "UD Almería": "Almeria", "UD Almeria": "Almeria",
    "Córdoba": "Cordoba", "Córdoba CF": "Cordoba", "Cordoba CF": "Cordoba",
    "Leganés": "Leganes", "CD Leganés": "Leganes", "CD Leganes": "Leganes",
    "CE Sabadell": "Sabadell", "AD Ceuta FC": "Ceuta",
    "CD Eldense": "Eldense", "Burgos CF": "Burgos", "SD Eibar": "Eibar",
    "Albacete Balompié": "Albacete", "UD Las Palmas": "Las Palmas",
    "RCD Mallorca": "Mallorca", "Granada CF": "Granada", "Girona FC": "Girona",
}


def _map_tsdb_team(name: str) -> str:
    """Map a TheSportsDB team name to its football-data.co.uk canonical name."""
    s = str(name).strip()
    if s in _TSDB_TO_FD:
        return _TSDB_TO_FD[s]
    ascii_s = "".join(
        ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch)
    )
    return _TSDB_TO_FD.get(ascii_s, ascii_s)
