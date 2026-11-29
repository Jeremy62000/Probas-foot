"""Modèles statistiques : Poisson / Dixon-Coles, marchés, simulation Monte-Carlo.
Aucune IA : uniquement des maths sur les données historiques.
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

from config import HALF_LIFE_DAYS, MAX_GOALS, REG_STRENGTH, PROMOTED_PRIOR, TEAM_HOME_REG


# ---------------------------------------------------------------- grille des scores
def score_matrix(lh: float, la: float, rho: float = 0.0, n: int = MAX_GOALS) -> np.ndarray:
    g = np.arange(n + 1)
    m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    # correction Dixon-Coles des petits scores (0-0, 1-0, 0-1, 1-1)
    m[0, 0] *= max(1 - lh * la * rho, 1e-9)
    m[0, 1] *= max(1 + lh * rho, 1e-9)
    m[1, 0] *= max(1 + la * rho, 1e-9)
    m[1, 1] *= max(1 - rho, 1e-9)
    return m / m.sum()


def markets(m: np.ndarray) -> dict:
    n = m.shape[0]
    i, j = np.indices(m.shape)
    tot = i + j
    p = {
        "1": m[i > j].sum(), "N": m[i == j].sum(), "2": m[i < j].sum(),
    }
    p["1N"], p["N2"], p["12"] = p["1"] + p["N"], p["N"] + p["2"], p["1"] + p["2"]
    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        k = str(line).replace(".", "")
        p[f"o{k}"] = m[tot > line].sum()
        p[f"u{k}"] = 1 - p[f"o{k}"]
    p["btts_oui"] = m[(i > 0) & (j > 0)].sum()
    p["btts_non"] = 1 - p["btts_oui"]
    p["dom_o05"] = m[i > 0].sum(); p["dom_o15"] = m[i > 1].sum()
    p["ext_o05"] = m[j > 0].sum(); p["ext_o15"] = m[j > 1].sum()
    p["cs_dom"] = m[j == 0].sum(); p["cs_ext"] = m[i == 0].sum()
    p["1_et_o15"] = m[(i > j) & (tot > 1.5)].sum()
    p["2_et_o15"] = m[(i < j) & (tot > 1.5)].sum()
    p = {k: round(float(v), 4) for k, v in p.items()}
    flat = [(int(a), int(b), float(m[a, b])) for a in range(n) for b in range(n)]
    flat.sort(key=lambda x: -x[2])
    p["scores"] = [[a, b, round(v, 4)] for a, b, v in flat[:6]]
    return p


# ---------------------------------------------------------------- modèle clubs
def fit_strengths(home, away, yh, ya, days_ago, teams, priors):
    """Ajuste μ, avantage domicile (général + propre à chaque équipe), attaque et défense.

    log λ_dom = μ + dom + dom_équipe[dom] + att[dom] + def[ext]
    log λ_ext = μ                        + att[ext] + def[dom]
    Les matchs récents pèsent plus (demi-vie HALF_LIFE_DAYS).
    """
    idx = {t: k for k, t in enumerate(teams)}
    hi = np.array([idx[t] for t in home]); ai = np.array([idx[t] for t in away])
    w = 0.5 ** (np.asarray(days_ago, float) / HALF_LIFE_DAYS)
    yh = np.asarray(yh, float); ya = np.asarray(ya, float)
    n = len(teams)
    pa = np.array([priors.get(t, (0, 0))[0] for t in teams])
    pd_ = np.array([priors.get(t, (0, 0))[1] for t in teams])

    def f(x):
        mu, h = x[0], x[1]
        att, de, th = x[2:2 + n], x[2 + n:2 + 2 * n], x[2 + 2 * n:]
        llh = mu + h + th[hi] + att[hi] + de[ai]
        lla = mu + att[ai] + de[hi]
        lh, la = np.exp(llh), np.exp(lla)
        loss = np.sum(w * (lh - yh * llh)) + np.sum(w * (la - ya * lla))
        loss += REG_STRENGTH * (np.sum((att - pa) ** 2) + np.sum((de - pd_) ** 2)) + TEAM_HOME_REG * np.sum(th ** 2)
        rh, ra = w * (lh - yh), w * (la - ya)
        g = np.zeros_like(x)
        g[0] = rh.sum() + ra.sum()
        g[1] = rh.sum()
        g[2:2 + n] = np.bincount(hi, rh, n) + np.bincount(ai, ra, n) + 2 * REG_STRENGTH * (att - pa)
        g[2 + n:2 + 2 * n] = np.bincount(ai, rh, n) + np.bincount(hi, ra, n) + 2 * REG_STRENGTH * (de - pd_)
        g[2 + 2 * n:] = np.bincount(hi, rh, n) + 2 * TEAM_HOME_REG * th
        return loss, g

    x0 = np.zeros(2 + 3 * n); x0[0] = np.log(max(np.average(np.r_[yh, ya]), 0.3)); x0[1] = 0.2
    x = minimize(f, x0, jac=True, method="L-BFGS-B").x
    return {"mu": float(x[0]), "home": float(x[1]),
            "att": {t: float(x[2 + k]) for k, t in enumerate(teams)},
            "def": {t: float(x[2 + n + k]) for k, t in enumerate(teams)},
            "th": {t: float(x[2 + 2 * n + k]) for k, t in enumerate(teams)}}


def lambdas(params, home, away):
    th = params.get("th", {}).get(home, 0.0)
    lh = np.exp(params["mu"] + params["home"] + th + params["att"][home] + params["def"][away])
    la = np.exp(params["mu"] + params["att"][away] + params["def"][home])
    return float(lh), float(la)


def fit_rho(lh, la, hg, ag, w):
    """Paramètre Dixon-Coles estimé sur les vrais scores."""
    lh, la, hg, ag, w = map(lambda a: np.asarray(a, float), (lh, la, hg, ag, w))

    def nll(rho):
        t = np.ones_like(lh)
        t = np.where((hg == 0) & (ag == 0), 1 - lh * la * rho, t)
        t = np.where((hg == 0) & (ag == 1), 1 + lh * rho, t)
        t = np.where((hg == 1) & (ag == 0), 1 + la * rho, t)
        t = np.where((hg == 1) & (ag == 1), 1 - rho, t)
        return -np.sum(w * np.log(np.clip(t, 1e-9, None)))

    return float(minimize_scalar(nll, bounds=(-0.2, 0.2), method="bounded").x)


def build_priors(teams, previous_teams):
    """Promus (absents de la saison précédente) : a priori plus faibles."""
    return {t: (PROMOTED_PRIOR if previous_teams and t not in previous_teams else (0.0, 0.0))
            for t in teams}


# ---------------------------------------------------------------- simulation saison
def simulate_season(teams, table, remaining, n_sims, ldc, releg, seed=42):
    """Monte-Carlo de la fin de saison.

    table     : {équipe: (points, buts pour, buts contre)} actuels
    remaining : liste (dom, ext, λdom, λext) des matchs restants
    """
    rng = np.random.default_rng(seed)
    idx = {t: k for k, t in enumerate(teams)}
    n = len(teams)
    pts = np.tile(np.array([table[t][0] for t in teams], float), (n_sims, 1))
    gf = np.tile(np.array([table[t][1] for t in teams], float), (n_sims, 1))
    ga = np.tile(np.array([table[t][2] for t in teams], float), (n_sims, 1))
    if remaining:
        hi = np.array([idx[r[0]] for r in remaining]); ai = np.array([idx[r[1]] for r in remaining])
        gh = rng.poisson(np.array([r[2] for r in remaining]), (n_sims, len(remaining)))
        gaw = rng.poisson(np.array([r[3] for r in remaining]), (n_sims, len(remaining)))
        ph = np.where(gh > gaw, 3, np.where(gh == gaw, 1, 0))
        pa = np.where(gaw > gh, 3, np.where(gh == gaw, 1, 0))
        for k in range(len(remaining)):
            pts[:, hi[k]] += ph[:, k]; pts[:, ai[k]] += pa[:, k]
            gf[:, hi[k]] += gh[:, k]; ga[:, hi[k]] += gaw[:, k]
            gf[:, ai[k]] += gaw[:, k]; ga[:, ai[k]] += gh[:, k]
    key = pts * 1e6 + (gf - ga) * 1e3 + gf + rng.random(pts.shape)
    order = np.argsort(-key, axis=1)
    rank = np.empty_like(order)
    rows = np.arange(n_sims)[:, None]
    rank[rows, order] = np.arange(n)
    out = []
    for t in teams:
        k = idx[t]
        r = rank[:, k]
        out.append({
            "equipe": t, "pts": int(table[t][0]),
            "xpts": round(float(pts[:, k].mean()), 1),
            "titre": round(float((r == 0).mean()), 4),
            "ldc": round(float((r < ldc).mean()), 4),
            "releg": round(float((r >= n - releg).mean()), 4),
            "pos_moy": round(float(r.mean() + 1), 1),
            "positions": [round(float((r == p).mean()), 3) for p in range(n)],
        })
    out.sort(key=lambda x: (-x["xpts"], x["pos_moy"]))
    return out


# ---------------------------------------------------------------- cotes
def implied(odds: list):
    """Probabilités implicites sans la marge du bookmaker (normalisation proportionnelle)."""
    if any(o is None or not np.isfinite(o) or o <= 1 for o in odds):
        return None
    inv = np.array([1 / o for o in odds])
    return [round(float(v), 4) for v in inv / inv.sum()], round(float(inv.sum() - 1), 4)
