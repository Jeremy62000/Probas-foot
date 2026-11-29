"""Championnats via ESPN : statistiques de match (possession, tirs, corners…) et calendrier complet.

Ces chiffres servent à l'affichage (fiche équipe, duel en chiffres, calendrier de difficulté).
Ils n'entrent pas dans le calcul des probabilités.
"""
import json
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import numpy as np

import sources
from config import ROOT, season_start_year
from europe import _espn_day, _match

log = logging.getLogger("espn")
SLUGS = {"E0": "eng.1", "SP1": "esp.1", "I1": "ita.1", "D1": "ger.1", "F1": "fra.1"}
AHEAD_DAYS = 60
CACHE = ROOT / "data" / "raw" / "espn_lg_v1"


def _days(slug, today):
    """Jours de match de la saison (calendrier fourni par ESPN), du début de saison à +60 jours."""
    start, end = date(season_start_year(today), 7, 1), today + timedelta(days=AHEAD_DAYS)
    try:
        raw = sources._get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard", 24)
        cal = (json.loads(raw).get("leagues") or [{}])[0].get("calendar") or []
        days = set()
        for x in cal:
            v = x if isinstance(x, str) else (x.get("startDate") or "")
            if v:
                days.add(datetime.fromisoformat(v.replace("Z", "+00:00")).date())
        days = sorted(d for d in days if start <= d <= end)
        if days:
            return days
    except Exception as e:
        log.info("calendrier %s indisponible : %s", slug, e)
    out, d = [], start  # secours : tous les jours
    while d <= end:
        out.append(d)
        d += timedelta(days=1)
    return out


def events(div, today):
    slug = SLUGS[div]
    days = _days(slug, today)
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda d: _espn_day(slug, d, today, CACHE), days))
    return [e for r in res for e in r]


def team_map(evs, pool):
    """Identifiant ESPN -> nom football-data (nom complet, puis nom court)."""
    out, miss = {}, set()
    for e in evs:
        for s in ("h", "a"):
            tid = e[f"{s}_id"]
            if tid in out:
                continue
            n = _match(e[f"{s}_nom"], pool) or (e.get(f"{s}_court") and _match(e[f"{s}_court"], pool))
            out[tid] = n
            if not n:
                miss.add(e[f"{s}_nom"])
    if miss:
        log.warning("ESPN : équipes non reconnues %s", sorted(miss))
    return out


def season_stats(evs, ids):
    """Moyennes par match de la saison : possession, tirs, tirs cadrés, corners, fautes, cartons."""
    acc = defaultdict(lambda: defaultdict(list))
    for e in evs:
        if not e.get("done") or not e.get("h_st") or not e.get("a_st"):
            continue
        h, a = ids.get(e["h_id"]), ids.get(e["a_id"])
        if not h or not a:
            continue
        for t, me, op in ((h, "h_st", "a_st"), (a, "a_st", "h_st")):
            for k, v in e[me].items():
                acc[t][k].append(v)
            for k in ("tirs", "cadres", "corners"):
                if k in e[op]:
                    acc[t][k + "_c"].append(e[op][k])
    # minutes des buts : pour / contre
    mins = defaultdict(lambda: {"pour": [], "contre": [], "m": 0})
    for e in evs:
        if not e.get("done") or "h_min" not in e or len(e["h_min"]) != e.get("hg") or len(e["a_min"]) != e.get("ag"):
            continue
        h, a = ids.get(e["h_id"]), ids.get(e["a_id"])
        if not h or not a:
            continue
        for t, me, op in ((h, "h_min", "a_min"), (a, "a_min", "h_min")):
            mins[t]["pour"] += e[me]; mins[t]["contre"] += e[op]; mins[t]["m"] += 1
    out = {}
    for t, d in acc.items():
        out[t] = {k: round(float(np.mean(v)), 2) for k, v in d.items() if v}
        out[t]["n_espn"] = max(len(v) for v in d.values())
    for t, d in mins.items():
        if d["m"] < 3:
            continue
        o = out.setdefault(t, {})
        p, c = d["pour"], d["contre"]
        if p:
            o["min_moy"] = round(float(np.mean(p)), 1)
            o["pct_2mt"] = round(float(np.mean([x > 45 for x in p])), 3)
            o["fin_pour"] = round(float(np.mean([x > 75 for x in p])), 3)
        if c:
            o["fin_contre"] = round(float(np.mean([x > 75 for x in c])), 3)
            o["pct_2mt_contre"] = round(float(np.mean([x > 45 for x in c])), 3)
    return out


def upcoming(evs, ids, today):
    """Matchs à venir : [(date, heure, dom, ext, id ESPN)] avec les noms football-data."""
    out = []
    for e in evs:
        if e.get("done") or e["date"] < str(today):
            continue
        h, a = ids.get(e["h_id"]), ids.get(e["a_id"])
        if h and a:
            out.append((e["date"], e["heure"], h, a, e["id"]))
    return sorted(out)


def dispersion(evs):
    """Variance / moyenne des corners, tirs cadrés et cartons jaunes (par match et par équipe).

    Ces chiffres sont toujours > 1 : on utilise une loi binomiale négative plutôt que Poisson
    pour ne pas surestimer les paris « plus de / moins de » sur ces statistiques.
    """
    out = {}
    for k in ("corners", "cadres", "jaunes"):
        tot, eq = [], []
        for e in evs:
            if e.get("done") and k in (e.get("h_st") or {}) and k in (e.get("a_st") or {}):
                tot.append(e["h_st"][k] + e["a_st"][k]); eq += [e["h_st"][k], e["a_st"][k]]
        if len(tot) >= 30:
            out[k] = {"moy": round(float(np.mean(tot)), 2),
                      "tot": round(max(1.0, float(np.var(tot) / np.mean(tot))), 3),
                      "eq": round(max(1.0, float(np.var(eq) / np.mean(eq))), 3)}
    return out


def missing_results(evs, ids, data, season):
    """Matchs terminés chez ESPN mais pas encore publiés par football-data (même saison)."""
    import pandas as pd
    cur = data[data.season == season]
    known = set(zip(cur.home, cur.away))
    rows = []
    for e in evs:
        if not e.get("done") or e.get("hg") is None or e.get("ag") is None:
            continue
        h, a = ids.get(e["h_id"]), ids.get(e["a_id"])
        if not h or not a or (h, a) in known:
            continue
        known.add((h, a))
        rows.append({"date": pd.Timestamp(e["date"]), "home": h, "away": a,
                     "hg": int(e["hg"]), "ag": int(e["ag"]), "season": season})
    return pd.DataFrame(rows)
