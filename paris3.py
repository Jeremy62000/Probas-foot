"""Les 3 paris 12e Algo de chaque match : Prudent, Équilibré, Risqué.

Tout part de la grille des scores du modèle (Poisson + Dixon-Coles) : chaque pari est
jouable chez les bookmakers français et se juge sur le score final.

  🛡️ Prudent   : très probable (≥ 68 %), cote ≥ 1,20 ;
  ⚖️ Équilibré : cote ≥ 1,50 (jusqu'à 2,15), le plus probable dans cette zone ;
  🔥 Risqué    : cote 2,30 à 4,50, de préférence un pari combiné (résultat + buts…).

Les 3 paris d'un match sont toujours de familles différentes (résultat, double chance,
buts, les deux marquent, buts d'une équipe, combiné) et « 2 buts ou plus » est pénalisé
pour ne pas revenir à chaque match.
Les cotes sont celles de Parions Sport point de vente (pdv.py), jamais estimées : un pari que la FDJ ne
propose pas n'est pas proposé. (choose() et ses cotes estimées ne servent plus qu'à reconstituer
d'anciens matchs de l'archive.)
Analyse sur 2 saisons (analyse.py) : aucun type de pari à cote ≥ 1,50 n'a été rentable de
façon fiable — ce sont des aides à la lecture du match, pas des gains garantis.
"""
import numpy as np
from scipy.optimize import minimize

import marches
from models import score_matrix

ODDS = {"1": "h", "N": "d", "2": "a", "o25": "o25", "u25": "u25"}
LEVELS = {
    "prudent": {"pmin": 0.68, "cmin": 1.20, "cmax": 9, "bonus": {}},
    "equilibre": {"pmin": 0.0, "cmin": 1.50, "cmax": 2.15, "bonus": {}},
    "risque": {"pmin": 0.0, "cmin": 2.30, "cmax": 4.50, "bonus": {"combo": 0.04}},
}
PENALTY = {"12": 0.03, "o15": 0.10, "o05": 1, "u05": 1, "u15": 0.03, "u45": 0.06, "u55": 1, "u35": 0.02}


def _markets(g):
    """{clé: (proba, famille, libellé, règle(h, a) -> 1 gagné / 0 perdu / None remboursé)}"""
    i, j = np.indices(g.shape)
    tot = i + j
    S = lambda mask: float(g[mask].sum())
    W, N, L = i > j, i == j, i < j
    M = {}

    def add(k, mask, fam, lab, rule, p=None):
        M[k] = (S(mask) if p is None else p, fam, lab, rule)

    add("1", W, "res", "Victoire {d}", lambda h, a: h > a)
    add("N", N, "res", "Match nul", lambda h, a: h == a)
    add("2", L, "res", "Victoire {e}", lambda h, a: h < a)
    p1, p2 = S(W), S(L)
    add("dnb1", W, "res", "{d} gagne (remboursé si nul)", lambda h, a: None if h == a else h > a, p1 / (p1 + p2))
    add("dnb2", L, "res", "{e} gagne (remboursé si nul)", lambda h, a: None if h == a else h < a, p2 / (p1 + p2))
    add("1N", W | N, "dc", "{d} gagne ou nul", lambda h, a: h >= a)
    add("N2", L | N, "dc", "{e} gagne ou nul", lambda h, a: h <= a)
    add("12", ~N, "dc", "Pas de match nul", lambda h, a: h != a)
    for l in (0.5, 1.5, 2.5, 3.5, 4.5):
        k = str(l).replace(".", "")
        n = int(l + 0.5)
        add("o" + k, tot > l, "tot", f"{n} but{'s' if n > 1 else ''} ou plus dans le match", lambda h, a, l=l: h + a > l)
        add("u" + k, tot < l, "tot", f"{n - 1} but{'s' if n - 1 > 1 else ''} ou moins dans le match", lambda h, a, l=l: h + a < l)
    add("btts_oui", (i > 0) & (j > 0), "btts", "Les deux équipes marquent", lambda h, a: h > 0 and a > 0)
    add("btts_non", (i == 0) | (j == 0), "btts", "Au moins une équipe ne marque pas", lambda h, a: h == 0 or a == 0)
    add("dom_o05", i > 0, "team", "{d} marque au moins 1 but", lambda h, a: h > 0)
    add("ext_o05", j > 0, "team", "{e} marque au moins 1 but", lambda h, a: a > 0)
    add("dom_o15", i > 1, "team", "{d} marque 2 buts ou plus", lambda h, a: h > 1)
    add("ext_o15", j > 1, "team", "{e} marque 2 buts ou plus", lambda h, a: a > 1)
    add("dom_u15", i < 2, "team", "{d} marque 1 but au plus", lambda h, a: h < 2)
    add("ext_u15", j < 2, "team", "{e} marque 1 but au plus", lambda h, a: a < 2)
    add("cs_dom", j == 0, "cs", "{e} ne marque pas", lambda h, a: a == 0)
    add("cs_ext", i == 0, "cs", "{d} ne marque pas", lambda h, a: h == 0)
    # combinés
    for r, mk, lab, rr in (("1", W, "Victoire {d}", lambda h, a: h > a), ("2", L, "Victoire {e}", lambda h, a: h < a),
                           ("N", N, "Match nul", lambda h, a: h == a)):
        if r != "N":
            add(f"{r}_o15", mk & (tot > 1.5), "combo", lab + " et 2 buts ou plus", lambda h, a, rr=rr: rr(h, a) and h + a > 1.5)
            add(f"{r}_o25", mk & (tot > 2.5), "combo", lab + " et 3 buts ou plus", lambda h, a, rr=rr: rr(h, a) and h + a > 2.5)
            add(f"{r}_btts", mk & (i > 0) & (j > 0), "combo", lab + " et les deux équipes marquent",
                lambda h, a, rr=rr: rr(h, a) and h > 0 and a > 0)
            add(f"{r}_cs", mk & ((i == 0) | (j == 0)), "combo", lab + " sans encaisser",
                lambda h, a, rr=rr: rr(h, a) and (h == 0 or a == 0))
        add(f"{r}_u35", mk & (tot < 3.5), "combo", lab + " et 3 buts ou moins", lambda h, a, rr=rr: rr(h, a) and h + a < 3.5)
        add(f"{r}_u25", mk & (tot < 2.5), "combo", lab + " et 2 buts ou moins", lambda h, a, rr=rr: rr(h, a) and h + a < 2.5)
    add("1N_o15", (W | N) & (tot > 1.5), "combo", "{d} ou nul et 2 buts ou plus", lambda h, a: h >= a and h + a > 1.5)
    add("N2_o15", (L | N) & (tot > 1.5), "combo", "{e} ou nul et 2 buts ou plus", lambda h, a: h <= a and h + a > 1.5)
    add("1N_u35", (W | N) & (tot < 3.5), "combo", "{d} ou nul et 3 buts ou moins", lambda h, a: h >= a and h + a < 3.5)
    add("N2_u35", (L | N) & (tot < 3.5), "combo", "{e} ou nul et 3 buts ou moins", lambda h, a: h <= a and h + a < 3.5)
    add("12_o25", ~N & (tot > 2.5), "combo", "Un vainqueur et 3 buts ou plus", lambda h, a: h != a and h + a > 2.5)
    add("btts_o25", (i > 0) & (j > 0) & (tot > 2.5), "combo", "Les deux marquent et 3 buts ou plus",
        lambda h, a: h > 0 and a > 0 and h + a > 2.5)
    return M


RULES = marches.RULES  # toutes les clés, anciennes et nouvelles


def choose_pdv(m):
    """Les 3 paris du match, choisis parmi les paris réellement proposés par Parions Sport (cotes réelles)."""
    P = m.get("pdv") or {}
    C = {}
    for g in P.get("mk") or []:
        if g.get("ht"):
            continue  # mi-temps : on ne peut pas les noter avec le seul score final
        for r in g["rows"]:
            for o in r["o"]:
                fam = marches.fam_of(o[0])
                if fam and o[0] not in C:
                    C[o[0]] = (o[3], fam, o[2])
    out, used = {}, set()
    for lvl in ("prudent", "equilibre", "risque"):
        cfg = LEVELS[lvl]
        best = None
        for k, (p, fam, c) in C.items():
            if p <= 0.02 or fam in used or p < cfg["pmin"] or not (cfg["cmin"] <= c <= cfg["cmax"]):
                continue
            score = p - PENALTY.get(k, 0) + cfg["bonus"].get(fam, 0)
            if best is None or score > best[0]:
                best = (score, k, p, fam, c)
        if best is None:  # rien dans la fenêtre : le plus proche de la cote visée, parmi les paris proposés
            target = {"prudent": 1.30, "equilibre": 1.70, "risque": 2.80}[lvl]
            cand = [(abs(c - target), k, p, f, c) for k, (p, f, c) in C.items()
                    if f not in used and p > 0.05 and PENALTY.get(k, 0) < 1]
            if not cand:
                continue
            _, k, p, fam, c = min(cand)
            best = (0, k, p, fam, c)
        _, k, p, fam, c = best
        used.add(fam)
        out[lvl] = {"k": k, "lab": marches.label(k, m["dom"], m["ext"]), "p": round(p, 4), "cote": round(c, 2), "est": False}
    return out or None


def choose(lh, la, rho, cotes=None, dom="", ext=""):
    g = score_matrix(lh, la, rho, 10)
    M = _markets(g)
    cotes = cotes or {}
    out, used = {}, set()

    def odd(k, p, fam):
        real = cotes.get(ODDS.get(k, ""))
        if real and real > 1:
            return round(float(real), 2), False
        return round((0.92 if fam == "combo" else 0.95) / p, 2), True

    for lvl in ("prudent", "equilibre", "risque"):
        cfg = LEVELS[lvl]
        best = None
        for k, (p, fam, lab, _) in M.items():
            if p <= 0.02 or fam in used or p < cfg["pmin"]:
                continue
            c, est = odd(k, p, fam)
            if not (cfg["cmin"] <= c <= cfg["cmax"]):
                continue
            score = p - PENALTY.get(k, 0) + cfg["bonus"].get(fam, 0)
            if best is None or score > best[0]:
                best = (score, k, p, fam, lab, c, est)
        if best is None:  # rien dans la fenêtre : le plus proche de la cote visée
            target = {"prudent": 1.30, "equilibre": 1.70, "risque": 2.80}[lvl]
            cand = [(abs(odd(k, p, f)[0] - target), k, p, f, lab) for k, (p, f, lab, _) in M.items()
                    if f not in used and p > 0.05 and PENALTY.get(k, 0) < 1]
            _, k, p, fam, lab = min(cand)
            c, est = odd(k, p, fam)
            best = (0, k, p, fam, lab, c, est)
        _, k, p, fam, lab, c, est = best
        used.add(fam)
        out[lvl] = {"k": k, "lab": lab.replace("{d}", dom).replace("{e}", ext), "p": round(p, 4), "cote": c, "est": est}
    return {k: out[k] for k in ("prudent", "equilibre", "risque")}


def test_nul(m):
    """Pari test : match nul en Premier League quand le modèle le voit plus probable que le bookmaker.
    Sur 2 saisons de tests (analyse.py, S4) : +16,7 % sur 290 paris, positif les deux saisons — à confirmer.
    Cote et probabilité du bookmaker : Parions Sport point de vente."""
    try:
        if m.get("comp") != "E0":
            return None
        r = next((r for r in (m.get("pdv") or {}).get("paris", []) if r["mk"] == "1N2" and r["k"] == "N"), None)
        p = m["p"]["N"]
        if r and r.get("q") and r["cote"] > 1 and p > r["q"]:
            return {"p": round(p, 4), "q": round(r["q"], 4), "cote": round(float(r["cote"]), 2)}
    except (KeyError, TypeError, IndexError):
        pass
    return None


def fit_lambdas(p1, p2, rho=0.0):
    """Retrouve (lh, la) à partir des probabilités 1 et 2 (vieilles entrées de l'archive)."""
    def loss(x):
        g = score_matrix(np.exp(x[0]), np.exp(x[1]), rho, 10)
        i, j = np.indices(g.shape)
        return (g[i > j].sum() - p1) ** 2 + (g[i < j].sum() - p2) ** 2
    r = minimize(loss, [np.log(1.4), np.log(1.1)], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-9})
    return float(np.exp(r.x[0])), float(np.exp(r.x[1]))


def grade(k, h, a):
    """1 gagné, 0 perdu, None remboursé."""
    return marches.grade(k, h, a)
