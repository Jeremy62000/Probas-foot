"""Analyse : quelle stratégie de paris aurait rapporté le plus, sur les matchs passés ?

Chaque match est prédit sans connaître la suite (validation semaine par semaine),
puis on joue 10 € selon différentes règles, aux vraies cotes des bookmakers :
  - « cloture » : cote de clôture (Pinnacle, sinon moyenne du marché) juste avant le match
  - « max »     : meilleure cote disponible parmi les bookmakers suivis par football-data
Résultat : analyse.json (pas publié sur le site).
"""
import json
import logging
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import clubs  # noqa: E402
from config import LEAGUES  # noqa: E402

logging.basicConfig(level=logging.WARNING)
TODAY = pd.Timestamp(pd.Timestamp.now(ZoneInfo("Europe/Paris")).date())
MK = {"1": ("h", lambda h, a: h > a), "N": ("d", lambda h, a: h == a), "2": ("a", lambda h, a: h < a),
      "o25": ("o25", lambda h, a: h + a > 2.5), "u25": ("u25", lambda h, a: h + a < 2.5)}

rows = []
for div in LEAGUES:
    data, _, _ = clubs.load_league(div, TODAY)
    look = {(r.date.strftime("%Y-%m-%d"), r.home, r.away): r for r in data.itertuples()}
    for rec in clubs.backtest(div, data, TODAY):
        r = look.get((rec["date"], rec["dom"], rec["ext"]))
        if r is None:
            continue
        row = {"div": div, "date": rec["date"], "saison": int(r.season), "hg": rec["hg"], "ag": rec["ag"],
               **{"p_" + k: rec["p"][k] for k in MK}, "lh": rec["lh"], "la": rec["la"], "rho": rec["rho"]}
        for k, (o, _) in MK.items():
            for kind, col in (("cl", f"odds_{o}"), ("max", f"max_{o}")):
                v = getattr(r, col, np.nan)
                row[f"{kind}_{k}"] = float(v) if v == v and v and v > 1 else np.nan
        rows.append(row)

df = pd.DataFrame(rows)
df = df[df[[f"cl_{k}" for k in ("1", "N", "2")]].notna().all(axis=1)].reset_index(drop=True)
WIN = {k: np.array([fn(h, a) for h, a in zip(df.hg, df.ag)]) for k, (_, fn) in MK.items()}


def evaluate(name, picks, kind="cl"):
    """picks : liste (index du match, marché). Mise 10 € par pari."""
    prof, seas, divs = [], [], []
    for i, k in picks:
        o = df.at[i, f"{kind}_{k}"]
        if not (o == o) or o <= 1:
            continue
        prof.append((o - 1) if WIN[k][i] else -1.0)
        seas.append(df.at[i, "saison"]); divs.append(df.at[i, "div"])
    if len(prof) < 30:
        return None
    p = np.array(prof)
    out = {"strategie": name, "cotes": kind, "paris": len(p), "reussite": round(float((p > 0).mean()), 3),
           "roi": round(float(p.mean()), 4), "gain_10e": round(float(p.sum() * 10), 1),
           "erreur_type_roi": round(float(p.std(ddof=1) / np.sqrt(len(p))), 4)}
    for s in sorted(set(seas)):
        m = np.array(seas) == s
        out[f"roi_{s}"] = round(float(p[m].mean()), 4) if m.sum() >= 15 else None
        out[f"n_{s}"] = int(m.sum())
    out["par_ligue"] = {d: round(float(p[np.array(divs) == d].mean()), 3) for d in sorted(set(divs))}
    return out


S = []
N = len(df)
for kind in ("cl", "max"):
    pick = lambda f: [(i, k) for i in range(N) for k in [f(i)] if k]  # noqa: E731
    S.append(evaluate("Favori du modèle (1N2)", pick(lambda i: max(("1", "N", "2"), key=lambda k: df.at[i, "p_" + k])), kind))
    S.append(evaluate("Favori du bookmaker", pick(lambda i: min(("1", "N", "2"), key=lambda k: df.at[i, "cl_" + k])), kind))
    S.append(evaluate("Outsider du bookmaker", pick(lambda i: max(("1", "2"), key=lambda k: df.at[i, "cl_" + k])), kind))
    for k, lab in (("1", "Toujours domicile"), ("N", "Toujours nul"), ("2", "Toujours extérieur"),
                   ("o25", "Toujours +2,5 buts"), ("u25", "Toujours -2,5 buts")):
        S.append(evaluate(lab, [(i, k) for i in range(N)], kind))
    for k in MK:
        for t in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8):
            S.append(evaluate(f"{k} si proba ≥ {int(t*100)} %", [(i, k) for i in range(N) if df.at[i, "p_" + k] >= t], kind))
    # value bets : le modèle voit plus de chances que la cote n'en donne
    for e in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
        for k in MK:
            S.append(evaluate(f"Value {k} (avantage ≥ {int(e*100)} %)",
                              [(i, k) for i in range(N) if df.at[i, "p_" + k] * (df.at[i, "cl_" + k] or 0) >= 1 + e], kind))
        S.append(evaluate(f"Value tous marchés (avantage ≥ {int(e*100)} %)",
                          [(i, k) for i in range(N) for k in MK if df.at[i, "p_" + k] * (df.at[i, "cl_" + k] or 0) >= 1 + e], kind))
        for lo, hi in ((1.0, 1.6), (1.6, 2.5), (2.5, 4.0), (4.0, 99)):
            S.append(evaluate(f"Value tous marchés (avantage ≥ {int(e*100)} %, cote {lo}–{hi})",
                              [(i, k) for i in range(N) for k in MK
                               if df.at[i, "p_" + k] * (df.at[i, "cl_" + k] or 0) >= 1 + e
                               and lo <= (df.at[i, "cl_" + k] or 0) < hi], kind))
    # règle de l'onglet Résultats, limitée aux paris dont on a la vraie cote
    def regle(i):
        c = [(df.at[i, "p_" + k], k) for k in MK if df.at[i, "p_" + k] > 0.75 and (df.at[i, f"{kind}_{k}"] or 0) >= 1.10]
        return max(c)[1] if c else None
    S.append(evaluate("Règle de l'onglet Résultats (> 75 %, cote ≥ 1,10)", pick(regle), kind))


# ---------------------------------------------------------------- cotes >= 1,50 uniquement
S2 = []
for kind in ("cl", "max"):
    ok = lambda i, k: (df.at[i, "cl_" + k] or 0) >= 1.5  # noqa: E731
    for k in MK:
        for lo, hi in ((0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.35, 0.55), (0.45, 0.65)):
            S2.append(evaluate(f"{k} proba {int(lo*100)}-{int(hi*100)} % (cote ≥ 1,50)",
                               [(i, k) for i in range(N) if lo <= df.at[i, "p_" + k] < hi and ok(i, k)], kind))
        for e in (0.0, 0.05, 0.1):
            S2.append(evaluate(f"{k} value ≥ {int(e*100)} % (cote ≥ 1,50)",
                               [(i, k) for i in range(N) if ok(i, k) and df.at[i, "p_" + k] * df.at[i, "cl_" + k] >= 1 + e], kind))
        for lo, hi in ((1.5, 1.8), (1.8, 2.2), (2.2, 3.0), (3.0, 5.0)):
            S2.append(evaluate(f"{k} cote {lo}-{hi}", [(i, k) for i in range(N) if lo <= (df.at[i, "cl_" + k] or 0) < hi], kind))
            S2.append(evaluate(f"{k} cote {lo}-{hi} et modèle plus optimiste que le marché",
                               [(i, k) for i in range(N) if lo <= (df.at[i, "cl_" + k] or 0) < hi and df.at[i, "p_" + k] * df.at[i, "cl_" + k] > 1], kind))
    # le plus probable du match parmi les paris à cote >= 1,50
    def best15(i):
        c = [(df.at[i, "p_" + k], k) for k in MK if ok(i, k)]
        return max(c)[1] if c else None
    S2.append(evaluate("Le plus probable à cote ≥ 1,50", [(i, k) for i in range(N) for k in [best15(i)] if k], kind))
S2 = [s for s in S2 if s]
for s in S2:
    print("¤" + json.dumps(s, ensure_ascii=False, default=float))

# ---------- S3 : les 3 paris 12e Algo (prudent / équilibré / risqué) et la meilleure répartition de 20 €
import paris3  # noqa: E402
LV = ("prudent", "equilibre", "risque")
for kind in ("cl", "max"):
    R, SA, CO = [], [], []
    for i in range(N):
        c = {o: df.at[i, f"{kind}_{k}"] for k, (o, _) in MK.items() if df.at[i, f"{kind}_{k}"] == df.at[i, f"{kind}_{k}"]}
        P = paris3.choose(df.at[i, "lh"], df.at[i, "la"], df.at[i, "rho"], c)
        r = []
        for lv in LV:
            ok = paris3.grade(P[lv]["k"], df.at[i, "hg"], df.at[i, "ag"])
            r.append(0.0 if ok is None else (P[lv]["cote"] - 1 if ok else -1.0))
        R.append(r); SA.append(int(df.at[i, "saison"])); CO.append([P[lv]["est"] for lv in LV])
    R, SA = np.array(R), np.array(SA)
    out = {"kind": kind, "n": len(R), "roi": R.mean(0).round(4).tolist(), "est": np.array(CO).mean(0).round(3).tolist(),
           "par_saison": {int(s): {"n": int((SA == s).sum()), "roi": R[SA == s].mean(0).round(4).tolist()} for s in np.unique(SA)},
           "se": (R.std(0) / np.sqrt(len(R))).round(4).tolist()}
    best = []
    for a in range(21):
        for b in range(21 - a):
            for c3 in range(21 - a - b):
                if a + b + c3 == 0:
                    continue
                g = R @ np.array([a, b, c3])
                best.append((round(float(g.sum()), 1), a, b, c3, round(float(g.sum() / ((a + b + c3) * len(R))), 4),
                             {int(s): round(float(g[SA == s].sum()), 1) for s in np.unique(SA)}))
    best.sort(key=lambda x: -x[0])
    out["top"] = best[:8]
    out["splits"] = [x for x in best if (x[1], x[2], x[3]) in ((20, 0, 0), (0, 20, 0), (0, 0, 20), (10, 6, 4), (7, 7, 6), (5, 5, 10), (10, 5, 5), (12, 5, 3))]
    print("€" + json.dumps(out, ensure_ascii=False, default=float))



# ---------- S0 : 5 € sur le nul de TOUS les matchs de Premier League, saison par saison
import sources  # noqa: E402
for code in ("2122", "2223", "2324", "2425", "2526", "2627"):
    try:
        raw = sources._read_csv(sources._get(f"https://www.football-data.co.uk/mmz4281/{code}/E0.csv", None))
        res = {"saison": code, "matchs": int(len(raw)), "nuls": int((raw.FTR == "D").sum())}
        for col in ("PSCD", "AvgCD", "B365CD", "MaxCD", "PSD", "AvgD", "B365D"):
            if col in raw:
                o = pd.to_numeric(raw[col], errors="coerce")
                ok = o.notna()
                g = np.where(raw.FTR[ok] == "D", 5 * (o[ok] - 1), -5.0)
                res[col] = {"n": int(ok.sum()), "gain": round(float(g.sum()), 1), "roi": round(float(g.mean() / 5), 4),
                            "cote_moy_nuls": round(float(o[ok][raw.FTR[ok] == "D"].mean()), 2),
                            "pire_serie": int(max((len(x) for x in "".join(np.where(raw.FTR[ok] == "D", "D", "x")).split("D")), default=0)),
                            "creux": round(float((np.cumsum(g) - np.maximum.accumulate(np.cumsum(g))).min()), 1)}
        mois = raw.assign(m=pd.to_datetime(raw.Date, dayfirst=True).dt.strftime("%Y-%m"))
        o = pd.to_numeric(mois.get("AvgCD", mois.get("AvgD")), errors="coerce")
        mois["g"] = np.where(mois.FTR == "D", 5 * (o - 1), -5.0)
        res["par_mois"] = {k: round(float(v), 1) for k, v in mois.groupby("m").g.sum().items()}
        print("¥" + json.dumps(res, default=float))
    except Exception as ex:
        print("¥" + json.dumps({"saison": code, "erreur": str(ex)}))


# ---------- S0b : un même pari sur CHAQUE match, 5 championnats x 5 saisons (cotes moyennes de clôture)
rows = []
for div in ("E0", "SP1", "I1", "D1", "F1"):
    for code in ("2122", "2223", "2324", "2425", "2526"):
        try:
            raw = sources._read_csv(sources._get(f"https://www.football-data.co.uk/mmz4281/{code}/{div}.csv", None))
        except Exception:
            continue
        f = lambda *c: pd.to_numeric(raw[[x for x in c if x in raw][0]], errors="coerce") if any(x in raw for x in c) else pd.Series(np.nan, index=raw.index)
        oh, od, oa = f("AvgCH", "AvgH"), f("AvgCD", "AvgD"), f("AvgCA", "AvgA")
        mh, md, ma = f("MaxCH", "MaxH"), f("MaxCD", "MaxD"), f("MaxCA", "MaxA")
        oo, ou, mo, mu = f("AvgC>2.5", "Avg>2.5"), f("AvgC<2.5", "Avg<2.5"), f("MaxC>2.5", "Max>2.5"), f("MaxC<2.5", "Max<2.5")
        hg, ag = pd.to_numeric(raw.FTHG, errors="coerce"), pd.to_numeric(raw.FTAG, errors="coerce")
        for i in range(len(raw)):
            rows.append({"div": div, "s": code, "h": hg[i] > ag[i], "d": hg[i] == ag[i], "a": hg[i] < ag[i], "o": hg[i] + ag[i] > 2.5,
                         "oh": oh[i], "od": od[i], "oa": oa[i], "oo": oo[i], "ou": ou[i],
                         "mh": mh[i], "md": md[i], "ma": ma[i], "mo": mo[i], "mu": mu[i]})
X = pd.DataFrame(rows).dropna(subset=["oh", "od", "oa"])
fav = np.where(X.oh <= X.oa, "h", "a")
STR = {"Victoire domicile": ("h", "oh", "mh"), "Match nul": ("d", "od", "md"), "Victoire extérieur": ("a", "oa", "ma"),
       "Plus de 2,5 buts": ("o", "oo", "mo"), "Moins de 2,5 buts": ("!o", "ou", "mu")}
def ret(win, odds):
    return np.where(win, odds - 1, -1.0)
res = {}
for name, (w, o, m) in STR.items():
    win = ~X["o"] if w == "!o" else X[w]
    for kind, col in (("moy", o), ("max", m)):
        r = ret(win, X[col]); ok = ~np.isnan(X[col].values)
        res[(name, kind)] = (r, ok)
wf = np.where(fav == "h", X.h, X.a); wo = np.where(fav == "h", X.a, X.h)
res[("Favori du bookmaker", "moy")] = (ret(wf, np.where(fav == "h", X.oh, X.oa)), np.ones(len(X), bool))
res[("Outsider du bookmaker", "moy")] = (ret(wo, np.where(fav == "h", X.oa, X.oh)), np.ones(len(X), bool))
res[("Favori du bookmaker", "max")] = (ret(wf, np.where(fav == "h", X.mh, X.ma)), ~np.isnan(np.where(fav == "h", X.mh, X.ma)))
for (name, kind), (r, ok) in res.items():
    out = {"pari": name, "cote": kind, "n": int(ok.sum()), "roi": round(float(r[ok].mean()), 4), "gain_5e": round(float(5 * r[ok].sum()), 0)}
    out["par_saison"] = {c: round(float(r[ok & (X.s.values == c)].mean()), 4) for c in ("2122", "2223", "2324", "2425", "2526")}
    out["par_ligue"] = {d: round(float(r[ok & (X["div"].values == d)].mean()), 4) for d in ("E0", "SP1", "I1", "D1", "F1")}
    print("¢" + json.dumps(out, ensure_ascii=False, default=float))
# meilleure combinaison ligue x pari, stable sur 5 saisons
for (name, kind), (r, ok) in res.items():
    for d in ("E0", "SP1", "I1", "D1", "F1"):
        mk_ = ok & (X["div"].values == d)
        ps = [float(r[mk_ & (X.s.values == c)].mean()) for c in ("2122", "2223", "2324", "2425", "2526")]
        print("¢" + json.dumps({"combo": f"{name} · {d}", "cote": kind, "n": int(mk_.sum()), "roi": round(float(r[mk_].mean()), 4),
                                "saisons_positives": int(sum(p > 0 for p in ps)), "par_saison": [round(p, 3) for p in ps]}, ensure_ascii=False))
# règles du modèle sur chaque match (backtest, 2 saisons)
for nm, pick in (("Le plus probable selon le modèle (1N2)", lambda i: max(("1", "N", "2"), key=lambda k: df.at[i, "p_" + k])),
                 ("Le plus probable selon le modèle (+/-2,5 buts)", lambda i: max(("o25", "u25"), key=lambda k: df.at[i, "p_" + k]))):
    for kind in ("cl", "max"):
        r = []
        for i in range(N):
            k = pick(i); o = df.at[i, f"{kind}_{k}"]
            if o == o:
                r.append(o - 1 if WIN[k][i] else -1.0)
        r = np.array(r)
        print("¢" + json.dumps({"pari": nm, "cote": kind, "n": len(r), "roi": round(float(r.mean()), 4), "gain_5e": round(float(5 * r.sum()), 0)}, ensure_ascii=False))


# ---------- S0c : saison en cours, nuls par championnat et cote nécessaire
for div in ("E0", "SP1", "I1", "D1", "F1"):
    try:
        raw = sources._read_csv(sources._get(f"https://www.football-data.co.uk/mmz4281/2627/{div}.csv", 6))
        raw = raw.dropna(subset=["FTR"])
        d = raw.FTR == "D"
        out = {"div": div, "matchs": int(len(raw)), "nuls": int(d.sum()), "dernier": str(raw.Date.iloc[-1])}
        for col in ("AvgCD", "AvgD", "B365CD", "B365D", "MaxCD"):
            if col in raw:
                o = pd.to_numeric(raw[col], errors="coerce")
                out[col] = {"cote_moy_tous": round(float(o.mean()), 2), "cote_moy_nuls": round(float(o[d].mean()), 2),
                            "gain_5e": round(float(np.where(d, 5 * (o - 1), -5.0)[o.notna()].sum()), 1)}
        sc = (pd.to_numeric(raw.FTHG) == 0) & d
        out["nuls_0_0"] = int(sc.sum())
        print("ⓝ" + json.dumps(out, default=float))
    except Exception as ex:
        print("ⓝ" + json.dumps({"div": div, "erreur": str(ex)}))

# ---------- S4 : recherche large, apprise sur 2025, vérifiée sur 2026 (hors échantillon)
from itertools import product  # noqa: E402
SA = df.saison.values
q = {}
s1 = sum(1 / df["cl_" + k] for k in ("1", "N", "2"))
for k in ("1", "N", "2"):
    q[k] = (1 / df["cl_" + k] / s1).values
s2 = 1 / df["cl_o25"] + 1 / df["cl_u25"]
for k in ("o25", "u25"):
    q[k] = (1 / df["cl_" + k] / s2).values
PB = [(0, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, 1), (0, 1)]
OB = [(1, 1.5), (1.5, 2), (2, 3), (3, 5), (5, 99), (1, 99)]
EB = [None, (-1, -.05), (-.05, 0), (0, .05), (.05, 1), (0, 1)]
LG = ["all"] + sorted(df["div"].unique())
found = []
for kind in ("cl", "max"):
    for k, pb, ob, eb, lg in product(MK, PB, OB, EB, LG):
        odds = df[f"{kind}_{k}"].values
        p = df["p_" + k].values
        m = (p >= pb[0]) & (p < pb[1]) & (odds >= ob[0]) & (odds < ob[1]) & ~np.isnan(odds)
        if eb:
            ed = p - q[k]
            m &= (ed >= eb[0]) & (ed < eb[1])
        if lg != "all":
            m &= (df["div"].values == lg)
        r = np.where(WIN[k], odds - 1, -1.0)
        a, b = m & (SA == 2025), m & (SA == 2026)
        if a.sum() < 60 or b.sum() < 25:
            continue
        found.append({"kind": kind, "k": k, "p": pb, "cote": ob, "ecart": eb, "ligue": lg,
                      "n25": int(a.sum()), "roi25": round(float(r[a].mean()), 4),
                      "n26": int(b.sum()), "roi26": round(float(r[b].mean()), 4),
                      "se26": round(float(r[b].std() / np.sqrt(b.sum())), 4),
                      "n": int(m.sum()), "roi": round(float(r[m].mean()), 4), "se": round(float(r[m].std() / np.sqrt(m.sum())), 4)})
print("£" + json.dumps({"nb_testees": len(found)}))
top25 = sorted(found, key=lambda x: -x["roi25"])[:40]
for x in top25:
    print("£" + json.dumps(dict(x, liste="top2025"), default=float))
both = sorted([x for x in found if x["roi25"] > 0 and x["roi26"] > 0 and x["n"] >= 150], key=lambda x: -min(x["roi25"], x["roi26"]))[:40]
for x in both:
    print("£" + json.dumps(dict(x, liste="deux_saisons"), default=float))
oos = [x["roi26"] for x in top25]
print("£" + json.dumps({"moy_2026_des_top2025": round(float(np.mean(oos)), 4), "part_positives": round(float(np.mean(np.array(oos) > 0)), 3)}))

S = [s for s in S if s]
S.sort(key=lambda s: -s["gain_10e"])
res = {"matchs": N, "periode": [df.date.min(), df.date.max()], "saisons": sorted(df.saison.unique().tolist()),
       "par_ligue_matchs": df["div"].value_counts().to_dict(), "strategies": S}
Path("analyse.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "strategies"}, default=float))
for s in S:
    print("§" + json.dumps(s, ensure_ascii=False, default=float))
