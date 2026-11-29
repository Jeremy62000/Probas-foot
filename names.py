"""Harmonisation des noms d'équipes entre sources.

Nom canonique = nom utilisé par football-data.co.uk (source principale).
Les noms openfootball / Understat sont ramenés à ce nom.
"""
import difflib
import re
import unicodedata

# clé normalisée -> nom canonique football-data
ALIASES = {
    # Angleterre
    "afc bournemouth": "Bournemouth", "bournemouth": "Bournemouth",
    "arsenal": "Arsenal", "aston villa": "Aston Villa", "brentford": "Brentford",
    "brighton hove albion": "Brighton", "brighton": "Brighton",
    "burnley": "Burnley", "chelsea": "Chelsea", "coventry city": "Coventry",
    "coventry": "Coventry", "crystal palace": "Crystal Palace", "everton": "Everton",
    "fulham": "Fulham", "hull city": "Hull", "hull": "Hull", "ipswich town": "Ipswich",
    "ipswich": "Ipswich", "leeds united": "Leeds", "leeds": "Leeds",
    "leicester city": "Leicester", "leicester": "Leicester", "liverpool": "Liverpool",
    "manchester city": "Man City", "man city": "Man City",
    "manchester united": "Man United", "man united": "Man United",
    "newcastle united": "Newcastle", "newcastle": "Newcastle",
    "nottingham forest": "Nott'm Forest", "nottm forest": "Nott'm Forest",
    "southampton": "Southampton", "sunderland": "Sunderland",
    "tottenham hotspur": "Tottenham", "tottenham": "Tottenham",
    "west ham united": "West Ham", "west ham": "West Ham",
    "wolverhampton wanderers": "Wolves", "wolves": "Wolves",
    "sheffield united": "Sheffield United", "luton town": "Luton", "luton": "Luton",
    "middlesbrough": "Middlesbrough", "norwich city": "Norwich", "watford": "Watford",
    "west bromwich albion": "West Brom", "west brom": "West Brom",
    "birmingham city": "Birmingham", "stoke city": "Stoke", "swansea city": "Swansea",
    # Espagne
    "athletic": "Ath Bilbao", "athletic bilbao": "Ath Bilbao", "ath bilbao": "Ath Bilbao",
    "osasuna": "Osasuna", "leganes": "Leganes",
    "atletico madrid": "Ath Madrid", "atletico de madrid": "Ath Madrid", "ath madrid": "Ath Madrid",
    "alaves": "Alaves", "elche": "Elche", "barcelona": "Barcelona", "getafe": "Getafe",
    "girona": "Girona", "levante": "Levante", "malaga": "Malaga",
    "celta vigo": "Celta", "celta": "Celta", "deportivo la coruna": "La Coruna", "deportivo a coruna": "La Coruna", "deportivo alaves": "Alaves",
    "la coruna": "La Coruna", "espanyol barcelona": "Espanol", "espanyol": "Espanol",
    "espanol": "Espanol", "mallorca": "Mallorca", "rayo vallecano": "Vallecano",
    "rayo vallecano madrid": "Vallecano", "vallecano": "Vallecano",
    "betis": "Betis", "real betis": "Betis", "real betis balompie": "Betis",
    "real madrid": "Real Madrid", "oviedo": "Oviedo", "real oviedo": "Oviedo",
    "racing santander": "Santander", "santander": "Santander",
    "real sociedad": "Sociedad", "sociedad": "Sociedad", "real sociedad futbol": "Sociedad",
    "real valladolid": "Valladolid", "valladolid": "Valladolid", "sevilla": "Sevilla",
    "las palmas": "Las Palmas", "valencia": "Valencia", "villarreal": "Villarreal",
    "cadiz": "Cadiz", "granada": "Granada", "almeria": "Almeria",
    # Italie
    "milan": "Milan", "ac milan": "Milan", "monza": "Monza", "pisa": "Pisa",
    "fiorentina": "Fiorentina", "roma": "Roma", "atalanta": "Atalanta",
    "bologna": "Bologna", "cagliari": "Cagliari", "como": "Como", "empoli": "Empoli",
    "internazionale milano": "Inter", "internazionale": "Inter", "inter": "Inter", "inter milan": "Inter",
    "frosinone": "Frosinone", "genoa": "Genoa", "hellas verona": "Verona", "verona": "Verona",
    "juventus": "Juventus", "parma": "Parma", "lazio": "Lazio", "napoli": "Napoli",
    "torino": "Torino", "cremonese": "Cremonese", "lecce": "Lecce", "sassuolo": "Sassuolo",
    "udinese": "Udinese", "venezia": "Venezia", "salernitana": "Salernitana",
    "spezia": "Spezia", "sampdoria": "Sampdoria", "palermo": "Palermo",
    # Allemagne
    "heidenheim": "Heidenheim", "koln": "FC Koln", "cologne": "FC Koln", "fc koln": "FC Koln",
    "union berlin": "Union Berlin", "mainz": "Mainz", "leverkusen": "Leverkusen",
    "bayer leverkusen": "Leverkusen", "borussia dortmund": "Dortmund", "dortmund": "Dortmund",
    "borussia monchengladbach": "M'gladbach", "monchengladbach": "M'gladbach",
    "borussia m gladbach": "M'gladbach", "mgladbach": "M'gladbach", "m gladbach": "M'gladbach",
    "eintracht frankfurt": "Ein Frankfurt", "ein frankfurt": "Ein Frankfurt",
    "augsburg": "Augsburg", "bayern munchen": "Bayern Munich", "bayern munich": "Bayern Munich",
    "schalke": "Schalke 04", "schalke 04": "Schalke 04", "st pauli": "St Pauli",
    "hamburger": "Hamburg", "hamburg": "Hamburg", "holstein kiel": "Holstein Kiel",
    "rb leipzig": "RB Leipzig", "rasenballsport leipzig": "RB Leipzig", "leipzig": "RB Leipzig",
    "freiburg": "Freiburg", "paderborn": "Paderborn", "elversberg": "Elversberg",
    "werder bremen": "Werder Bremen", "hoffenheim": "Hoffenheim",
    "stuttgart": "Stuttgart", "bochum": "Bochum", "wolfsburg": "Wolfsburg",
    "darmstadt": "Darmstadt", "hertha berlin": "Hertha", "hertha": "Hertha",
    # France
    "auxerre": "Auxerre", "monaco": "Monaco", "saint etienne": "St Etienne",
    "st etienne": "St Etienne", "angers": "Angers", "troyes": "Troyes", "estac troyes": "Troyes",
    "lorient": "Lorient", "metz": "Metz", "nantes": "Nantes", "le havre": "Le Havre",
    "le mans": "Le Mans", "lille": "Lille", "losc lille": "Lille", "montpellier": "Montpellier", "nice": "Nice",
    "lyon": "Lyon", "olympique lyonnais": "Lyon", "marseille": "Marseille",
    "olympique marseille": "Marseille", "paris": "Paris FC", "paris fc": "Paris FC",
    "paris saint germain": "Paris SG", "paris sg": "Paris SG", "psg": "Paris SG",
    "strasbourg": "Strasbourg", "strasbourg alsace": "Strasbourg",
    "lens": "Lens", "racing lens": "Lens", "brest": "Brest", "stade brestois": "Brest",
    "rennes": "Rennes", "stade rennais": "Rennes", "reims": "Reims", "stade reims": "Reims",
    "toulouse": "Toulouse", "clermont": "Clermont", "ajaccio": "Ajaccio",
}

# mots retirés avant comparaison (formes juridiques, années, etc.)
_STOP = {
    "fc", "afc", "cf", "ac", "acf", "as", "ss", "ssc", "us", "sc", "rc", "rcd", "ud", "cd",
    "ca", "ogc", "sco", "es", "aj", "hsc", "osc", "tsg", "vfb", "vfl", "sv", "fsv", "bc",
    "cfc", "calcio", "club", "de", "del", "1", "04", "05", "07", "29",
    "1846", "1848", "1899", "1900", "1901", "1907", "1909", "1910", "1913", "balompie",
    "futbol", "real racing", "and", "hove albion",
}


def normalize(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " ").replace("'", "").replace(".", " ").replace("-", " ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    tokens = [t for t in s.split() if t not in _STOP]
    return " ".join(tokens).strip()


def canonical(name: str) -> str:
    """Nom canonique (football-data) ; si inconnu, renvoie le nom d'origine."""
    key = normalize(name)
    if key in ALIASES:
        return ALIASES[key]
    # suppression progressive de mots (« olympique de marseille » -> « marseille »)
    for k in (key.replace("olympique", "").strip(), key.replace("stade", "").strip(),
              key.replace("racing", "").strip(), key.replace("real", "").strip()):
        if k in ALIASES:
            return ALIASES[k]
    return name


def match_to_set(name: str, candidates) -> str | None:
    """Rattache un nom à l'équipe la plus proche d'un ensemble connu."""
    c = canonical(name)
    if c in candidates:
        return c
    norm = {normalize(x): x for x in candidates}
    best = difflib.get_close_matches(normalize(name), list(norm), n=1, cutoff=0.6)
    return norm[best[0]] if best else None
