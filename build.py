"""Point d'entrée : collecte -> modèles -> site/data.json

    python pipeline/build.py            # exécution complète (ou python build.py si tout est à la racine)
    python pipeline/build.py --no-backtest
"""
import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clubs  # noqa: E402
import europe  # noqa: E402
import logos  # noqa: E402
import nations  # noqa: E402
import sources  # noqa: E402
from config import LEAGUES, SITE, season_start_year  # noqa: E402

OUT = SITE / "data.json"
log = logging.getLogger("build")

# marchés évalués dans le backtest
OUTCOMES = {
    "1": lambda h, a: h > a, "N": lambda h, a: h == a, "2": lambda h, a: h < a,
    "1N": lambda h, a: h >= a, "N2": lambda h, a: h <= a, "12": lambda h, a: h != a,
    "o15": lambda h, a: h + a > 1.5, "o25": lambda h, a: h + a > 2.5, "o35": lambda h, a: h + a > 3.5,
    "u25": lambda h, a: h + a < 2.5, "u35": lambda h, a: h + a < 3.5,
    "btts_oui": lambda h, a: h > 0 and a > 0, "btts_non": lambda h, a: h == 0 or a == 0,
    "dom_o05": lambda h, a: h > 0, "ext_o05": lambda h, a: a > 0,
}
ODDS_IDX = {"1": 0, "N": 1, "2": 2, "o25": 3, "u25": 4}


def _ll(p):
    return float(-np.mean(np.log(np.clip(p, 1e-6, 1))))


def evaluate(recs):
    if not recs:
        return None
    res = {}
    # 1N2 : log loss, Brier, % de favoris gagnants
    pm, pk, pmk, fav = [], [], [], []
    for r in recs:
        o = 0 if r["hg"] > r["ag"] else (1 if r["hg"] == r["ag"] else 2)
        v = [r["p"]["1"], r["p"]["N"], r["p"]["2"]]
        pm.append(v[o]); fav.append(int(np.argmax(v)) == o)
        if r["m1"]:
            pk.append(r["m1"][o]); pmk.append(v[o])
    res["n"] = len(recs)
    res["logloss"] = round(_ll(pm), 4)
    res["favori_ok"] = round(float(np.mean(fav)), 4)
    res["n_marche"] = len(pk)
    if pk:
        res["logloss_modele_vs"] = round(_ll(pmk), 4)
        res["logloss_marche"] = round(_ll(pk), 4)
    # calibration : quand le modèle dit X %, ça passe combien de fois ?
    bins = [[0, 0.0, 0] for _ in range(10)]
    sel = []
    for r in recs:
        for k, fn in OUTCOMES.items():
            p = r["p"][k]
            ok = fn(r["hg"], r["ag"])
            b = min(int(p * 10), 9)
            bins[b][0] += 1; bins[b][1] += p; bins[b][2] += ok
            odds = r["cotes"][ODDS_IDX[k]] if k in ODDS_IDX else None
            sel.append((p, ok, odds))
    res["calibration"] = [{"de": i / 10, "a": (i + 1) / 10, "n": n,
                           "predit": round(s / n, 3) if n else None,
                           "reel": round(w / n, 3) if n else None}
                          for i, (n, s, w) in enumerate(bins)]
    seuils = []
    for t in (0.6, 0.7, 0.8, 0.9):
        s = [x for x in sel if x[0] >= t]
        row = {"seuil": t, "n": len(s)}
        if s:
            row["reussite"] = round(float(np.mean([x[1] for x in s])), 4)
            row["predit"] = round(float(np.mean([x[0] for x in s])), 4)
            wo = [x for x in s if x[2] and x[2] > 1]
            if wo:
                row["n_cotes"] = len(wo)
                row["roi"] = round(float(np.mean([(x[2] - 1) if x[1] else -1 for x in wo])), 4)
                row["cote_moy"] = round(float(np.mean([x[2] for x in wo])), 3)
        seuils.append(row)
    res["seuils"] = seuils
    val = [x for x in sel if x[2] and x[2] > 1 and x[0] * x[2] > 1.05]
    if val:
        res["value"] = {"n": len(val), "roi": round(float(np.mean([(x[2] - 1) if x[1] else -1 for x in val])), 4)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-backtest", action="store_true")
    ap.add_argument("--today", help="AAAA-MM-JJ (tests)")
    ap.add_argument("--logo-paths", help="liste locale des chemins de logos (tests hors ligne)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    now = datetime.now(ZoneInfo("Europe/Paris"))
    today = pd.Timestamp(args.today) if args.today else pd.Timestamp(now.date())

    try:
        fixtures = sources.fd_fixtures()
        log.info("matchs à venir football-data : %d", len(fixtures))
    except Exception as e:
        log.warning("fixtures.csv indisponible : %s", e)
        fixtures = None

    out = {"maj": now.isoformat(timespec="minutes"), "date_ref": str(today.date()),
           "saison": f"{season_start_year(today)}-{season_start_year(today) + 1}",
           "ligues": {}, "matchs": [], "sources": {}}
    bt_all = {}
    big5 = {}

    for div, cfg in LEAGUES.items():
        log.info("=== %s", cfg["nom"])
        data, used, of_up = clubs.load_league(div, today)
        if data.empty:
            log.warning("%s : aucune donnée", div)
            continue
        out["sources"][div] = {str(k): v for k, v in used.items()}
        big5[div] = data
        cur = season_start_year(today)
        extra = set(of_up.home) | set(of_up.away) if len(of_up) else set()
        p = clubs.fit_at(data, today + pd.Timedelta(days=1), cur, extra_teams=extra)
        sim, n_rest = clubs.season_projection(div, data, p, of_up, today)
        matchs = clubs.upcoming_matches(div, data, p, fixtures, of_up, today)
        cur_teams = {r["equipe"] for r in sim}
        out["ligues"][div] = {
            "nom": cfg["nom"], "pays": cfg["pays"], "drapeau": cfg["drapeau"],
            "ldc": cfg["ldc"], "relegation": cfg["relegation"],
            "params": {"mu": round(p["mu"], 4), "home": round(p["home"], 4), "rho": round(p["rho"], 4),
                       "att": {t: round(v, 4) for t, v in p["att"].items() if t in cur_teams},
                       "def": {t: round(v, 4) for t, v in p["def"].items() if t in cur_teams},
                       "th": {t: round(v, 4) for t, v in p["th"].items() if t in cur_teams}},
            "xg_part": round(p["xg_share"], 3), "classement": sim, "matchs_restants": n_rest,
            "derniere_journee": data[data.season == cur].date.max().strftime("%Y-%m-%d")
            if (data.season == cur).any() else None,
        }
        out["matchs"] += matchs
        if not args.no_backtest:
            bt_all[div] = clubs.backtest(div, data, today)
            log.info("%s backtest : %d matchs", div, len(bt_all[div]))

    try:
        teams = {div: {r["equipe"] for r in lg["classement"]} for div, lg in out["ligues"].items()}
        for m in out["matchs"]:
            teams.setdefault(m["comp"], set()).update((m["dom"], m["ext"]))
        out["logos"] = logos.fetch(teams, paths=args.logo_paths and
                                   [l.strip() for l in open(args.logo_paths, encoding="utf-8") if l.strip()])
    except Exception as e:
        log.warning("logos indisponibles : %s", e)
        out["logos"] = {}

    log.info("=== Coupes d'Europe")
    try:
        eu, eu_bt = europe.build(big5, today)
        out["europe"] = {"classement": eu["classement"], "modele": eu["modele"]}
        out["matchs"] += eu["a_venir"]
        out["sources"]["EUR"] = {"matchs": "ESPN", "championnats": "football-data.co.uk"}
        if not args.no_backtest:
            bt_all["EUR"] = eu_bt
    except Exception as e:
        log.warning("coupes d'Europe indisponibles : %s", e)

    log.info("=== Nations")
    nat, nat_bt = nations.build(sources.nations(), today)
    out["nations"] = nat
    out["matchs"] += nat["a_venir"]
    out["sources"]["NAT"] = {"resultats": "martj42/international_results (GitHub)"}
    if not args.no_backtest:
        bt_all["NAT"] = nat_bt

    if bt_all:
        clubs_recs = [r for k, v in bt_all.items() if k not in ("NAT", "EUR") for r in v]
        out["fiabilite"] = {"clubs": evaluate(clubs_recs), "europe": evaluate(bt_all.get("EUR", [])),
                            "nations": evaluate(bt_all.get("NAT", [])),
                            "par_ligue": {k: evaluate(v) for k, v in bt_all.items() if v}}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log.info("écrit %s (%.0f ko, %d matchs à venir)", OUT, OUT.stat().st_size / 1024, len(out["matchs"]))


if __name__ == "__main__":
    main()
