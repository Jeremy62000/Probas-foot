"""Logos des clubs (PNG) depuis le dépôt public luukhopman/football-logos.

Les fichiers sont téléchargés une seule fois dans site/logos/ puis réutilisés.
"""
import json
import logging
import re
import unicodedata
from pathlib import Path
from urllib.parse import quote

from names import canonical
import sources
from config import SITE

log = logging.getLogger("logos")
REPO = "luukhopman/football-logos"
BRANCH = "master"
FOLDERS = {
    "E0": "England - Premier League", "SP1": "Spain - LaLiga", "I1": "Italy - Serie A",
    "D1": "Germany - Bundesliga", "F1": "France - Ligue 1",
}
OUT = SITE / "logos"


def _slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def list_files():
    """Liste de tous les logos du dépôt (une seule requête à l'API GitHub)."""
    raw = sources._get(f"https://api.github.com/repos/{REPO}/git/trees/{BRANCH}?recursive=1", 24 * 7)
    return [t["path"] for t in json.loads(raw)["tree"] if t["path"].startswith("logos/") and t["path"].endswith(".png")]


def fetch(teams_by_league: dict, paths=None) -> dict:
    """Renvoie {nom canonique: 'logos/xxx.png'} pour les équipes trouvées."""
    from names import match_to_set
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        paths = paths or list_files()
    except Exception as e:
        log.warning("liste des logos indisponible : %s", e)
        paths = []
    mapping = {}
    for div, folder in FOLDERS.items():
        teams = teams_by_league.get(div, set())
        for p in paths:
            parts = p.split("/")
            if len(parts) != 3 or parts[1] != folder:
                continue
            name = parts[2][:-4]
            team = canonical(name) if canonical(name) in teams else match_to_set(name, teams)
            if not team:
                continue
            fname = _slug(team) + ".png"
            dest = OUT / fname
            if not dest.exists():
                try:
                    url = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{quote(p)}"
                    dest.write_bytes(sources._get(url, None))
                except Exception as e:
                    log.info("logo %s indisponible : %s", name, e)
                    continue
            mapping[team] = f"logos/{fname}"
    log.info("logos : %d équipes", len(mapping))
    return mapping


def fetch_remote(items: dict, sub: str, size: int = 128) -> dict:
    """Télécharge des images distantes (logos ESPN) dans site/logos/<sub>/, réduites à `size` px.

    Les copies locales permettent de les dessiner dans l'image à partager (pas de blocage
    d'origine croisée) et de les garder hors ligne. Renvoie {clé: 'logos/<sub>/x.png'}.
    """
    folder = OUT / sub
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, url in items.items():
        if not url:
            continue
        dest = folder / (_slug(key) + ".png")
        if not dest.exists():
            try:
                raw = sources._get(url, None)
                try:
                    import io
                    from PIL import Image
                    im = Image.open(io.BytesIO(raw)).convert("RGBA")
                    im.thumbnail((size, size))
                    im.save(dest, optimize=True)
                except ImportError:
                    dest.write_bytes(raw)
            except Exception as e:
                log.debug("image %s indisponible : %s", url, e)
                continue
        out[key] = f"logos/{sub}/{dest.name}"
    return out
