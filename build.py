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
import espn_leagues  # noqa: E402
import historique
import paris3  # noqa: E402
import pdv  # noqa: E402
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
    # période couverte, 30 derniers jours, réussite par type de pari (lecture simple sur le site)
    dates = sorted(r["date"] for r in recs if r.get("date"))
    if dates:
        res["periode"] = {"debut": dates[0], "fin": dates[-1]}
        lim = str((pd.Timestamp(dates[-1]) - pd.Timedelta(days=30)).date())
        rec30 = [r for r in recs if r.get("date", "") >= lim]
        s30 = [(r["p"][k], fn(r["hg"], r["ag"])) for r in rec30 for k, fn in OUTCOMES.items() if r["p"][k] >= 0.7]
        f30 = [int(np.argmax([r["p"]["1"], r["p"]["N"], r["p"]["2"]])) ==
               (0 if r["hg"] > r["ag"] else (1 if r["hg"] == r["ag"] else 2)) for r in rec30]
        res["recent"] = {"depuis": lim, "matchs": len(rec30), "n70": len(s30),
                         "reussite70": round(float(np.mean([x[1] for x in s30])), 4) if s30 else None,
                         "predit70": round(float(np.mean([x[0] for x in s30])), 4) if s30 else None,
                         "favori_ok": round(float(np.mean(f30)), 4) if f30 else None}
    TYPES = {"res": ["1", "N", "2", "1N", "N2", "12"], "buts": ["o15", "o25", "o35", "u25", "u35", "dom_o05", "ext_o05"],
             "btts": ["btts_oui", "btts_non"]}
    res["par_type"] = {}
    for t, ks in TYPES.items():
        s = [(r["p"][k], OUTCOMES[k](r["hg"], r["ag"])) for r in recs for k in ks if r["p"][k] >= 0.7]
        if s:
            res["par_type"][t] = {"n": len(s), "reussite": round(float(np.mean([x[1] for x in s])), 4),
                                  "predit": round(float(np.mean([x[0] for x in s])), 4)}
    val = [x for x in sel if x[2] and x[2] > 1 and x[0] * x[2] > 1.05]
    if val:
        res["value"] = {"n": len(val), "roi": round(float(np.mean([(x[2] - 1) if x[1] else -1 for x in val])), 4)}
    return res


def _ht_share(d):
    """Part des buts marqués en 1re mi-temps dans le championnat (sinon 45 %)."""
    if "hthg" not in d:
        return 0.45
    h = d[d.hthg.notna()]
    tot = (h.hg + h.ag).sum()
    return round(float((h.hthg + h.htag).sum() / tot), 3) if tot > 50 else 0.45


# paris retenus pour « le pari le plus sûr » (même règle que le site)
SAFE = ["1", "2", "1N", "N2", "12", "o15", "o25", "u25", "u35", "btts_oui", "btts_non"]


def safest(p):
    c = sorted(((k, p[k]) for k in SAFE if p[k] < 0.9), key=lambda x: -x[1])
    return c[0] if c else max(((k, p[k]) for k in SAFE), key=lambda x: x[1])


def bilan(recs, today, logos_map, keep_nat, days=7):
    """Les matchs des derniers jours : pronostic d'avant-match à côté du vrai score."""
    start = str((today - pd.Timedelta(days=days)).date())
    end = str(today.date())
    items = []
    for r in recs:
        d = r.get("date")
        if not d or not (start <= d <= end):
            continue
        if r["comp"] == "NAT" and not ({r["dom"], r["ext"]} & keep_nat):
            continue
        p, hg, ag = r["p"], r["hg"], r["ag"]
        trio = {"1": p["1"], "N": p["N"], "2": p["2"]}
        fav = max(trio, key=trio.get)
        k, pk = safest(p)
        it = {"date": d, "comp": r.get("code") or r["comp"], "dom": r["dom"], "ext": r["ext"],
              "hg": hg, "ag": ag, "p1": round(p["1"], 4), "pN": round(p["N"], 4), "p2": round(p["2"], 4),
              "fav": fav, "fav_ok": bool(OUTCOMES[fav](hg, ag)),
              "pari": k, "pari_p": round(pk, 4), "pari_ok": bool(OUTCOMES[k](hg, ag))}
        for side in ("dom", "ext"):
            lg = logos_map.get(r[side]) or r.get(f"logo_{side}")
            if lg:
                it[f"logo_{side}"] = lg
            if r.get(f"code_{side}"):
                it[f"code_{side}"] = r[f"code_{side}"]
        items.append(it)
    items.sort(key=lambda x: x["date"], reverse=True)
    n = len(items)
    return {"jours": days, "n": n, "fav_ok": sum(x["fav_ok"] for x in items),
            "paris_ok": sum(x["pari_ok"] for x in items), "matchs": items[:120]}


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
        cur = season_start_year(today)
        # ESPN publie les scores dès la fin du match ; football-data a souvent 1 à 3 jours de retard
        try:
            evs = espn_leagues.events(div, today.date())
            dteams = set(data[data.season == cur].home) | set(data[data.season == cur].away)
            ids = espn_leagues.team_map(evs, dteams)
            add = espn_leagues.missing_results(evs, ids, data, cur)
            if len(add):
                data = pd.concat([data, add], ignore_index=True).sort_values("date").reset_index(drop=True)
                log.info("%s : %d résultats récents ajoutés depuis ESPN", div, len(add))
                out["sources"][div][str(cur)] += f" + {len(add)} résultats ESPN"
        except Exception as e:
            log.warning("%s ESPN indisponible : %s", div, e)
            evs, ids = [], {}
        big5[div] = data
        extra = set(of_up.home) | set(of_up.away) if len(of_up) else set()
        p = clubs.fit_at(data, today + pd.Timedelta(days=1), cur, extra_teams=extra)
        sim, n_rest = clubs.season_projection(div, data, p, of_up, today)
        try:
            up0 = espn_leagues.upcoming(evs, ids, today.date()) if ids else []
        except Exception:
            up0 = []
        matchs = clubs.upcoming_matches(div, data, p, fixtures, of_up, today, up0)
        cur_teams = {r["equipe"] for r in sim}
        cards = clubs.team_cards(data, cur_teams, today)
        try:  # ESPN : stats de match (possession, tirs…) + calendrier complet avec horaires
            if not ids:
                ids = espn_leagues.team_map(evs, cur_teams)
            est, up = espn_leagues.season_stats(evs, ids), espn_leagues.upcoming(evs, ids, today.date())
            disp = espn_leagues.dispersion(evs)
            log.info("%s ESPN : %d matchs, stats pour %d équipes, %d matchs à venir", div, len(evs), len(est), len(up))
        except Exception as e:
            log.warning("%s ESPN indisponible : %s", div, e)
            est, up, disp = {}, [], {}
        for t, c in cards.items():
            c["stats"].update(est.get(t, {}))
            cal = []
            for d, hr, h, a, _ in up:
                if t not in (h, a) or h not in p["att"] or a not in p["att"]:
                    continue
                _, _, mk = clubs.predict_match(p, h, a)
                me = h == t
                cal.append({"date": d, "heure": hr, "adv": a if me else h, "dom": me,
                            "p": [round(mk["1" if me else "2"], 3), round(mk["N"], 3), round(mk["2" if me else "1"], 3)]})
                if len(cal) == 6:
                    break
            c["calendrier"] = cal
        times = {(h, a): (d, hr, eid) for d, hr, h, a, eid in up}
        for m in matchs:  # horaires ESPN + identifiant ESPN (bouton « résultats en direct » du site)
            x = times.get((m["dom"], m["ext"]))
            if x and abs((pd.Timestamp(x[0]) - pd.Timestamp(m["date"])).days) <= 7:
                m["eid"] = x[2]
                if x[1]:
                    m["date"], m["heure"] = x[0], x[1]  # ESPN, déjà converti en heure de Paris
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
            "equipes": cards, "disp": disp, "mt": _ht_share(data[data.season == cur]),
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
    eu_res = []
    try:
        eu, eu_bt = europe.build(big5, today)
        eu_res = [(r["date"], r["dom"], r["ext"], r["hg"], r["ag"]) for r in eu_bt]
        log.info("Europe : %d matchs à venir", len(eu["a_venir"]))
        # logos ESPN copiés en local (image à partager, mode hors ligne)
        remote = {}
        for m in eu["a_venir"]:
            for side in ("dom", "ext"):
                if m[side] not in out["logos"] and m.get(f"logo_{side}"):
                    remote[m[side]] = m[f"logo_{side}"]
        for r in eu_bt:
            for side in ("dom", "ext"):
                if r["date"] >= str((today - pd.Timedelta(days=8)).date()) and r[side] not in out["logos"] \
                        and r.get(f"logo_{side}"):
                    remote.setdefault(r[side], r[f"logo_{side}"])
        local = logos.fetch_remote(remote, "eu")
        for m in eu["a_venir"]:
            for side in ("dom", "ext"):
                m[f"logo_{side}"] = out["logos"].get(m[side]) or local.get(m[side]) or m.get(f"logo_{side}", "")
        for r in eu_bt:
            for side in ("dom", "ext"):
                if r[side] in local:
                    r[f"logo_{side}"] = local[r[side]]
        for c in eu["classement"]:
            c["logo"] = out["logos"].get(c["equipe"]) or local.get(c["equipe"]) or c["logo"]
        keep = {t for lg in out["ligues"].values() for t in lg["equipes"]} | \
               {c["equipe"] for c in eu["classement"]} | {m[s] for m in eu["a_venir"] for s in ("dom", "ext")}
        out["europe"] = {"classement": eu["classement"], "modele": eu["modele"],
                         "elo": {k: v for k, v in eu["elo"].items() if k in keep},
                         "courbes": {k: v for k, v in eu["courbes"].items() if k in keep}}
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

    try:
        out["comp_logos"] = logos.fetch_remote(europe.comp_logos(), "comp", 96)
        out["comp_logos"].update(logos.ligue1())
    except Exception as e:
        log.warning("logos des compétitions indisponibles : %s", e)
        out["comp_logos"] = {}

    if bt_all:
        top_nat = {r["nom"] for r in nat["classement"][:60]}
        out["bilan"] = bilan([r for v in bt_all.values() for r in v], today, out.get("logos", {}), top_nat)
        log.info("bilan : %d matchs sur 7 jours", out["bilan"]["n"])
        clubs_recs = [r for k, v in bt_all.items() if k not in ("NAT", "EUR") for r in v]
        out["fiabilite"] = {"clubs": evaluate(clubs_recs), "europe": evaluate(bt_all.get("EUR", [])),
                            "nations": evaluate(bt_all.get("NAT", [])),
                            "par_ligue": {k: evaluate(v) for k, v in bt_all.items() if v}}

    # cotes Parions Sport point de vente (FDJ) : toutes les cotes du site viennent de là, aucune n'est estimée
    rhos = {k: v["params"]["rho"] for k, v in out["ligues"].items()}
    rhos["NAT"] = nat["modele"]["rho"]
    rho_eu = out.get("europe", {}).get("modele", {}).get("rho", 0.0)
    shares = {k: v.get("mt", 0.45) for k, v in out["ligues"].items()}
    for c in ("UCL", "UEL", "UECL"):
        rhos.setdefault(c, rho_eu)
    n_pdv, n_pk = pdv.run(out["matchs"], rhos, shares, today.date())
    out["sources"]["PDV"] = {"cotes": "Parions Sport point de vente (offre officielle FDJ)", "matchs": n_pdv, "paris_valeur": n_pk,
                             **pdv.INFO, "regle": {"ev_min": pdv.EV_MIN, "p_min": pdv.P_MIN, "ecart_max": pdv.ECART_MAX}}

    # les 3 paris (prudent / équilibré / risqué) de chaque match, parmi les paris que la FDJ propose
    for m in out["matchs"]:
        try:
            p3 = paris3.choose_pdv(m)
            if p3:
                m["paris3"] = p3
            tn = paris3.test_nul(m)
            if tn:
                m["test_nul"] = tn
        except Exception as e:
            log.warning("paris3 %s : %s", m.get("id"), e)

    # archive des pronostics d'avant-match + résultats (onglet Résultats)
    if not args.today:
        try:
            hist = historique.load()
            res = [(r.date.strftime("%Y-%m-%d"), r.home, r.away, r.hg, r.ag)
                   for df in big5.values() for r in df[df.date >= today - pd.Timedelta(days=60)].itertuples()]
            res += eu_res
            res += [(r["date"], r["dom"], r["ext"], *map(int, r["score"].split("-"))) for r in nat["resultats"]]
            top_nat = {r["nom"] for r in nat["classement"][:60]}
            recs = [r for k, v in bt_all.items() for r in v if k != "NAT" or {r["dom"], r["ext"]} & top_nat]
            nb = historique.backfill(hist, recs, today, out.get("logos", {}))
            nu = historique.upgrade(hist, rhos, rho_eu)
            nf = historique.fill(hist, res)
            ns = historique.snapshot(hist, out["matchs"], now)
            historique.save(hist)
            out["resultats"] = historique.summary(hist, today)
            log.info("historique : %d matchs (%d reconstitués, %d mis à niveau, %d résultats ajoutés, %d pronostics enregistrés)",
                     len(hist), nb, nu, nf, ns)
        except Exception as e:
            log.warning("historique indisponible : %s", e)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log.info("écrit %s (%.0f ko, %d matchs à venir)", OUT, OUT.stat().st_size / 1024, len(out["matchs"]))


if __name__ == "__main__":
    main()
