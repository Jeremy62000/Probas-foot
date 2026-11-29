"""Configuration générale du pipeline."""
from datetime import date
from pathlib import Path

# Racine du dépôt (dossier qui contient requirements.txt) et dossier du site (celui qui contient index.html).
# Fonctionne avec les fichiers rangés en dossiers (pipeline/, site/) ou tous à la racine.
ROOT = Path(__file__).resolve().parent
while ROOT != ROOT.parent and not (ROOT / "requirements.txt").exists():
    ROOT = ROOT.parent
SITE = ROOT / "site" if (ROOT / "site" / "index.html").exists() else ROOT

# Les 5 grands championnats
LEAGUES = {
    "E0":  {"nom": "Premier League", "pays": "Angleterre", "drapeau": "🏴",
            "understat": "EPL", "openfootball": "en.1", "mirror": "premier-league",
            "ldc": 4, "relegation": 3},
    "SP1": {"nom": "LaLiga", "pays": "Espagne", "drapeau": "🇪🇸",
            "understat": "La_liga", "openfootball": "es.1", "mirror": "la-liga",
            "ldc": 4, "relegation": 3},
    "I1":  {"nom": "Serie A", "pays": "Italie", "drapeau": "🇮🇹",
            "understat": "Serie_A", "openfootball": "it.1", "mirror": "serie-a",
            "ldc": 4, "relegation": 3},
    "D1":  {"nom": "Bundesliga", "pays": "Allemagne", "drapeau": "🇩🇪",
            "understat": "Bundesliga", "openfootball": "de.1", "mirror": "bundesliga",
            "ldc": 4, "relegation": 2},
    "F1":  {"nom": "Ligue 1", "pays": "France", "drapeau": "🇫🇷",
            "understat": "Ligue_1", "openfootball": "fr.1", "mirror": "ligue-1",
            "ldc": 3, "relegation": 2},
}

# Nombre de saisons d'historique utilisées (saison en cours incluse)
N_SEASONS = 3

# Modèle clubs
HALF_LIFE_DAYS = 365        # poids d'un match divisé par 2 tous les 365 jours (meilleur score en validation)
TEAM_HOME_REG = 15.0        # avantage du terrain propre à chaque équipe, rappelé vers la moyenne
XG_WEIGHT = 0.6             # part des xG dans la cible (le reste = buts réels)
REG_STRENGTH = 4.0          # rappel des forces vers la moyenne (évite les excès)
PROMOTED_PRIOR = (-0.20, 0.20)  # promu : attaque plus faible, défense plus faible
MAX_GOALS = 10

# Simulation de fin de saison
N_SIMULATIONS = 20000

# Nations
NATIONS_RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
NATIONS_HOME_ADV = 100      # points Elo d'avantage à domicile
NATIONS_ACTIVE_YEARS = 4    # une sélection doit avoir joué depuis 4 ans pour être listée

# Matchs à venir affichés
UPCOMING_DAYS = 10

TIMEOUT = 30
USER_AGENT = "Mozilla/5.0 (compatible; foot-proba/1.0; usage personnel)"


def season_start_year(d: date) -> int:
    """Une saison commence en juillet."""
    return d.year if d.month >= 7 else d.year - 1


def fd_code(start_year: int) -> str:
    """2026 -> '2627' (format football-data.co.uk)."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def of_code(start_year: int) -> str:
    """2026 -> '2026-27' (format openfootball)."""
    return f"{start_year}-{(start_year + 1) % 100:02d}"
