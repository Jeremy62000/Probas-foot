"""Collecte des données brutes (gratuites, sans clé API).

Sources :
- football-data.co.uk : résultats, stats de tirs, cotes (ouverture + clôture), matchs à venir
- Understat           : xG par match (5 grands championnats)
- openfootball        : calendrier complet (secours si football-data indisponible)
- martj42 (GitHub)    : tous les matchs internationaux depuis 1872
Chaque téléchargement est mis en cache dans data/raw/ pour ne pas solliciter les sites inutilement.
"""
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests

from config import TIMEOUT, USER_AGENT, NATIONS_RESULTS_URL, ROOT
from names import canonical

CACHE = ROOT / "data" / "raw"
CACHE.mkdir(parents=True, exist_ok=True)
SESSION = requests.Session()
SESSION.headers["User-Agent"] = USER_AGENT


def _get(url: str, max_age_h: float, headers=None) -> bytes:
    """Téléchargement avec cache disque. max_age_h=None -> cache permanent."""
    f = CACHE / (hashlib.md5(url.encode()).hexdigest() + ".bin")
    if f.exists() and (max_age_h is None or time.time() - f.stat().st_mtime < max_age_h * 3600):
        return f.read_bytes()
    try:
        r = SESSION.get(url, timeout=TIMEOUT, headers=headers or {})
        r.raise_for_status()
        f.write_bytes(r.content)
        time.sleep(1.0)  # politesse envers les sites gratuits
        return r.content
    except Exception:
        if f.exists():  # source en panne : on garde la dernière version connue
            return f.read_bytes()
        raise


def _read_csv(content: bytes) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(content), encoding=enc, on_bad_lines="skip")
            df.columns = [str(c).strip().lstrip("﻿").replace("ï»¿", "") for c in df.columns]
            return df
        except Exception:
            continue
    raise ValueError("CSV illisible")


def _first(df, cols):
    """Première colonne existante et non vide parmi une liste."""
    out = pd.Series([float("nan")] * len(df), index=df.index)
    for c in cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            out = out.fillna(v)
    return out


def _std_fd(df: pd.DataFrame, upcoming=False) -> pd.DataFrame:
    df = df.dropna(subset=["HomeTeam", "AwayTeam"]).copy()
    out = pd.DataFrame({
        "date": pd.to_datetime(df["Date"], dayfirst=True, errors="coerce"),
        "time": df["Time"] if "Time" in df.columns else "",
        "home": df["HomeTeam"].map(canonical),
        "away": df["AwayTeam"].map(canonical),
    })
    if "Div" in df.columns:
        out["div"] = df["Div"].astype(str).str.strip()
    if not upcoming:
        out["hg"] = pd.to_numeric(df["FTHG"], errors="coerce")
        out["ag"] = pd.to_numeric(df["FTAG"], errors="coerce")
        for a, b in (("hs", "HS"), ("as_", "AS"), ("hst", "HST"), ("ast", "AST"), ("hthg", "HTHG"), ("htag", "HTAG")):
            out[a] = pd.to_numeric(df[b], errors="coerce") if b in df.columns else float("nan")
    # Cotes « marché » : Pinnacle de clôture > moyenne de clôture > Pinnacle > moyenne
    for k, s in (("h", "H"), ("d", "D"), ("a", "A")):
        out[f"odds_{k}"] = _first(df, [f"PSC{s}", f"AvgC{s}", f"PS{s}", f"Avg{s}", f"B365{s}"])
        out[f"max_{k}"] = _first(df, [f"MaxC{s}", f"Max{s}"])
    out["odds_o25"] = _first(df, ["PC>2.5", "AvgC>2.5", "P>2.5", "Avg>2.5", "B365>2.5"])
    out["odds_u25"] = _first(df, ["PC<2.5", "AvgC<2.5", "P<2.5", "Avg<2.5", "B365<2.5"])
    out["max_o25"] = _first(df, ["MaxC>2.5", "Max>2.5"])
    out["max_u25"] = _first(df, ["MaxC<2.5", "Max<2.5"])
    return out.dropna(subset=["date"])


def fd_season(div: str, code: str, current: bool) -> pd.DataFrame:
    url = f"https://www.football-data.co.uk/mmz4281/{code}/{div}.csv"
    df = _std_fd(_read_csv(_get(url, 12 if current else None)))
    return df.dropna(subset=["hg", "ag"])


def fd_fixtures() -> pd.DataFrame:
    url = "https://www.football-data.co.uk/fixtures.csv"
    return _std_fd(_read_csv(_get(url, 6)), upcoming=True)


def mirror_season(mirror: str, code: str) -> pd.DataFrame:
    """Copie GitHub (datasets/football-datasets) de football-data, sans les cotes."""
    url = f"https://raw.githubusercontent.com/datasets/football-datasets/main/datasets/{mirror}/season-{code}.csv"
    df = _read_csv(_get(url, 24))
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%d/%m/%Y")
    return _std_fd(df).dropna(subset=["hg", "ag"])


def openfootball(of_league: str, of_season: str):
    """Renvoie (matchs joués, matchs à venir) depuis openfootball."""
    url = f"https://raw.githubusercontent.com/openfootball/football.json/master/{of_season}/{of_league}.json"
    data = json.loads(_get(url, 12))
    played, upcoming = [], []
    for m in data.get("matches", []):
        s = m.get("score")
        ft = s.get("ft") if isinstance(s, dict) else (s if isinstance(s, list) else None)
        row = {"date": pd.to_datetime(m["date"]), "time": m.get("time", ""),
               "home": canonical(m["team1"]), "away": canonical(m["team2"])}
        if ft and len(ft) == 2:
            row.update(hg=ft[0], ag=ft[1])
            played.append(row)
        else:
            upcoming.append(row)
    return pd.DataFrame(played), pd.DataFrame(upcoming)


def understat_xg(league: str, start_year: int, current: bool) -> pd.DataFrame:
    """xG par match. Deux méthodes (Understat a changé de format en 2025)."""
    rows = []
    try:
        raw = _get(f"https://understat.com/getLeagueData/{league}/{start_year}",
                   6 if current else None,
                   headers={"X-Requested-With": "XMLHttpRequest",
                            "Referer": f"https://understat.com/league/{league}/{start_year}"})
        dates = json.loads(raw).get("dates", [])
    except Exception:
        html = _get(f"https://understat.com/league/{league}/{start_year}",
                    6 if current else None).decode("utf-8", "ignore")
        m = re.search(r"datesData\s*=\s*JSON\.parse\('(.*?)'\)", html)
        if not m:
            raise ValueError("format Understat inconnu")
        dates = json.loads(m.group(1).encode().decode("unicode_escape"))
    for d in dates:
        if not d.get("isResult"):
            continue
        rows.append({
            "date": pd.to_datetime(d["datetime"]).normalize(),
            "home_u": d["h"]["title"], "away_u": d["a"]["title"],
            "xg_h": float(d["xG"]["h"]), "xg_a": float(d["xG"]["a"]),
        })
    return pd.DataFrame(rows)


def nations() -> pd.DataFrame:
    df = _read_csv(_get(NATIONS_RESULTS_URL, 12))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["neutral"] = df["neutral"].astype(str).str.upper().eq("TRUE")
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    return df.dropna(subset=["date"])
