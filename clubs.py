"""Clubs : chargement des 5 championnats, ajustement du modèle, prédictions, simulation, backtest."""
import logging
from datetime import datetime, timedelta, time as dtime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import context
import sources
from config import (LEAGUES, N_SEASONS, XG_WEIGHT, N_SIMULATIONS, UPCOMING_DAYS,
                    HALF_LIFE_DAYS, season_start_year, fd_code, of_code)
from models import (fit_strengths, lambdas, fit_rho, build_priors, score_matrix, markets,
                    simulate_season, implied)
from names import match_to_set

log = logging.getLogger("clubs")


# ---------------------------------------------------------------- chargement
def load_league(div: str, today):
    cfg = LEAGUES[div]
    cur = season_start_year(today)
    frames, used = [], {}
    of_upcoming = pd.DataFrame()
    for s in range(cur - N_SEASONS + 1, cur + 1):
        is_cur = s == cur
        df, src = None, None
        attempts = [("football-data.co.uk", lambda: sources.fd_season(div, fd_code(s), is_cur)),
                    ("miroir GitHub", lambda: sources.mirror_season(cfg["mirror"], fd_code(s))),
                    ("openfootball", lambda: sources.openfootball(cfg["openfootball"], of_code(s))[0])]
        for name, fn in attempts:
            try:
                df = fn()
                if df is not None and len(df):
                    src = name
                    break
            except Exception as e:
                log.info("%s %s %s indisponible : %s", div, s, name, e)
        if is_cur:
            try:
                played_of, of_upcoming = sources.openfootball(cfg["openfootball"], of_code(s))
                if df is None or not len(df):
                    df, src = played_of, "openfootball"
            except Exception as e:
                log.info("openfootball calendrier indisponible : %s", e)
        if df is None or not len(df):
            continue
        df = df.copy()
        df["season"] = s
        # xG Understat (un même couple dom/ext n'existe qu'une fois par saison)
        df["xg_h"] = np.nan; df["xg_a"] = np.nan
        try:
            xg = sources.understat_xg(cfg["understat"], s, is_cur)
            teams = set(df.home) | set(df.away)
            xg["home"] = xg.home_u.map(lambda n: match_to_set(n, teams))
            xg["away"] = xg.away_u.map(lambda n: match_to_set(n, teams))
            xg = xg.dropna(subset=["home", "away"]).drop_duplicates(["home", "away"])
            df = df.drop(columns=["xg_h", "xg_a"]).merge(
                xg[["home", "away", "xg_h", "xg_a"]], on=["home", "away"], how="left")
            src += " + xG Understat"
        except Exception as e:
            log.info("%s %s xG indisponibles : %s", div, s, e)
        used[s] = src
        frames.append(df)
    data = pd.concat(frames, ignore_index=True).sort_values("date") if frames else pd.DataFrame()
    return data, used, of_upcoming


# ---------------------------------------------------------------- ajustement
def _season_teams(data, s):
    d = data[data.season == s]
    return set(d.home) | set(d.away)


def fit_at(data, cutoff, current_season, extra_teams=()):
    """Ajuste le modèle avec tous les matchs avant `cutoff`."""
    train = data[data.date < cutoff]
    if len(train) < 50:
        return None
    teams = sorted(set(train.home) | set(train.away) | set(extra_teams))
    prev = _season_teams(data, current_season - 1)
    cur_teams = _season_teams(data, current_season) | set(extra_teams)
    priors = build_priors(cur_teams, prev)
    gh, ga = train.hg.values.astype(float), train.ag.values.astype(float)
    xh, xa = train.xg_h.values, train.xg_a.values
    has = ~np.isnan(xh) & ~np.isnan(xa)
    yh = np.where(has, XG_WEIGHT * np.nan_to_num(xh) + (1 - XG_WEIGHT) * gh, gh)
    ya = np.where(has, XG_WEIGHT * np.nan_to_num(xa) + (1 - XG_WEIGHT) * ga, ga)
    days = (cutoff - train.date).dt.days.values
    p = fit_strengths(train.home.values, train.away.values, yh, ya, days, teams, priors)
    lh = np.exp(p["mu"] + p["home"] + np.array([p["att"][t] + p["th"][t] for t in train.home]) +
                np.array([p["def"][t] for t in train.away]))
    la = np.exp(p["mu"] + np.array([p["att"][t] for t in train.away]) +
                np.array([p["def"][t] for t in train.home]))
    p["rho"] = fit_rho(lh, la, gh, ga, 0.5 ** (days / HALF_LIFE_DAYS))
    p["xg_share"] = float(has.mean())
    return p


# ---------------------------------------------------------------- forme récente
def form(data, team, before, n=5):
    d = data[((data.home == team) | (data.away == team)) & (data.date < before)].tail(n)
    out = []
    for _, r in d.iterrows():
        home = r.home == team
        gf, ga = (r.hg, r.ag) if home else (r.ag, r.hg)
        out.append({"res": "V" if gf > ga else ("N" if gf == ga else "D"),
                    "score": f"{int(gf)}-{int(ga)}", "adv": r.away if home else r.home,
                    "dom": bool(home), "date": r.date.strftime("%d/%m")})
    return out


# ---------------------------------------------------------------- matchs à venir
def predict_match(p, home, away):
    lh, la = lambdas(p, home, away)
    return lh, la, markets(score_matrix(lh, la, p["rho"]))


def _f(x):
    return None if x is None or pd.isna(x) else float(x)


LONDON, PARIS = ZoneInfo("Europe/London"), ZoneInfo("Europe/Paris")


def _to_paris(day, hour):
    """Les horaires de football-data sont à l'heure anglaise : conversion en heure de Paris."""
    try:
        h = str(hour or "").strip()[:5]
        if not h or ":" not in h:
            return day, ""
        dt = datetime.combine(pd.Timestamp(day).date(), dtime.fromisoformat(h.zfill(5)), LONDON).astimezone(PARIS)
        return pd.Timestamp(dt.date()), dt.strftime("%H:%M")
    except Exception:
        return day, ""


def upcoming_matches(div, data, p, fixtures, of_upcoming, today, espn_up=None):
    cur = season_start_year(today)
    teams = _season_teams(data, cur) or (set(of_upcoming.home) if len(of_upcoming) else set())
    horizon = pd.Timestamp(today) + timedelta(days=UPCOMING_DAYS)
    start = pd.Timestamp(today)
    rows = []
    if fixtures is not None and len(fixtures):
        f = fixtures[(fixtures["div"] == div) & (fixtures.date >= start) & (fixtures.date <= horizon)]
        rows += f.to_dict("records")
    played = set(zip(data[data.season == cur].home, data[data.season == cur].away))
    seen = {(r["home"], r["away"]) for r in rows}
    if len(of_upcoming):
        f = of_upcoming[(of_upcoming.date >= start) & (of_upcoming.date <= horizon)]
        for r in f.to_dict("records"):
            if (r["home"], r["away"]) not in seen | played:
                rows.append(r)
    # Calendrier ESPN (noms déjà convertis, heure de Paris) : rattrape les matchs absents de football-data
    for d, hr, h, a, _ in espn_up or []:
        dt = pd.Timestamp(d)
        if start <= dt <= horizon and (h, a) not in played:
            rows.append({"date": dt, "time": hr, "home": h, "away": a, "_paris": True})
    out, done = [], set()
    esp = {(h, a): (d, hr) for d, hr, h, a, _ in espn_up or []}
    for r in rows:
        r = dict(r)
        if not r.pop("_paris", False):
            r["date"], r["time"] = _to_paris(r["date"], r.get("time"))
        h, a = match_to_set(r["home"], teams), match_to_set(r["away"], teams)
        if not h or not a or h not in p["att"] or a not in p["att"] or (h, a) in done:
            continue
        done.add((h, a))
        x = esp.get((h, a))  # ESPN fait foi pour la date et l'heure (les autres sources ont parfois la journée entière)
        if x and abs((pd.Timestamp(x[0]) - pd.Timestamp(r["date"])).days) <= 7:
            r["date"], r["time"] = pd.Timestamp(x[0]), x[1] or r["time"]
        lh, la, mk = predict_match(p, h, a)
        m1 = implied([_f(r.get("odds_h")), _f(r.get("odds_d")), _f(r.get("odds_a"))])
        m2 = implied([_f(r.get("odds_o25")), _f(r.get("odds_u25"))])
        best = {k: _f(r.get(f"max_{k}")) or _f(r.get(f"odds_{k}"))
                for k in ("h", "d", "a", "o25", "u25")}
        out.append({
            "id": f"{div}-{r['date']:%Y%m%d}-{h}-{a}".replace(" ", "_"),
            "comp": div, "date": r["date"].strftime("%Y-%m-%d"),
            "heure": r["time"], "dom": h, "ext": a,
            "lh": round(lh, 2), "la": round(la, 2), "p": mk,
            "marche": {"1N2": m1[0] if m1 else None, "marge": m1[1] if m1 else None,
                       "o25": m2[0][0] if m2 else None},
            "cotes": {k: v for k, v in best.items() if v},
            "forme_dom": form(data, h, r["date"]), "forme_ext": form(data, a, r["date"]),
            "ctx": context.build(data, h, a, r["date"], data[data.season == cur].date.min()),
            "qualite": _quality(data, cur, h, a),
        })
    out.sort(key=lambda x: (x["date"], x["heure"]))
    return out


def _quality(data, cur, h, a):
    """Fiabilité des données du match : « solide » si les deux équipes ont assez joué cette saison."""
    d = data[data.season == cur]
    n = min(((d.home == t) | (d.away == t)).sum() for t in (h, a))
    return "solide" if n >= 5 else "limitee"


def team_cards(data, teams, today):
    """Fiche de chaque équipe : forme, bilans domicile / extérieur de la saison, séries."""
    cur = season_start_year(today)
    d = data[data.season == cur]
    end = pd.Timestamp(today) + timedelta(days=1)
    out = {}
    for t in teams:
        allr = context._results(d, t, end)
        out[t] = {"forme": form(data, t, end),
                  "dom": context.record(context._results(d, t, end, "dom")),
                  "ext": context.record(context._results(d, t, end, "ext")),
                  "series": context.streaks(context._results(data, t, end)),
                  "total": context.record(allr), "stats": _goal_stats(d, t)}
    return out


def _goal_stats(d, t):
    """Moyennes de buts et pourcentages utiles aux paris, sur la saison en cours."""
    m = d[(d.home == t) | (d.away == t)]
    n = len(m)
    if not n:
        return {"j": 0}
    home = (m.home == t).values
    gf = np.where(home, m.hg, m.ag).astype(float)
    ga = np.where(home, m.ag, m.hg).astype(float)
    tot = gf + ga
    out = {"j": n, "bp": round(gf.mean(), 2), "bc": round(ga.mean(), 2),
           "o15": round(float((tot > 1.5).mean()), 3), "o25": round(float((tot > 2.5).mean()), 3),
           "btts": round(float(((gf > 0) & (ga > 0)).mean()), 3), "cs": round(float((ga == 0).mean()), 3),
           "sans_marquer": round(float((gf == 0).mean()), 3)}
    if "hthg" in m:
        ht = m[m.hthg.notna()]
        if len(ht) >= 3:
            hh = (ht.home == t).values
            f1 = np.where(hh, ht.hthg, ht.htag).astype(float); a1 = np.where(hh, ht.htag, ht.hthg).astype(float)
            ff = np.where(hh, ht.hg, ht.ag).astype(float); aa = np.where(hh, ht.ag, ht.hg).astype(float)
            out.update({"bp1": round(f1.mean(), 2), "bp2": round((ff - f1).mean(), 2),
                        "bc1": round(a1.mean(), 2), "bc2": round((aa - a1).mean(), 2),
                        "plus_2mt": round(float(((ff + aa - f1 - a1) > (f1 + a1)).mean()), 3),
                        "but_2mt": round(float((((f1 + a1) > 0) & ((ff + aa - f1 - a1) > 0)).mean()), 3)})
    if "xg_h" in m and m.xg_h.notna().sum() >= max(3, n // 2):
        xf = np.where(home, m.xg_h, m.xg_a).astype(float)
        xa = np.where(home, m.xg_a, m.xg_h).astype(float)
        out["xg"], out["xga"] = round(float(np.nanmean(xf)), 2), round(float(np.nanmean(xa)), 2)
    return out


# ---------------------------------------------------------------- classement + simulation
def season_projection(div, data, p, of_upcoming, today):
    cfg = LEAGUES[div]
    cur = season_start_year(today)
    d = data[data.season == cur]
    teams = sorted(set(d.home) | set(d.away))
    if len(of_upcoming):
        teams = sorted(set(teams) | set(of_upcoming.home) | set(of_upcoming.away))
    teams = [t for t in teams if t in p["att"]]
    table = {t: [0, 0, 0, 0, 0, 0, 0] for t in teams}  # pts, bp, bc, j, v, n, d
    for r in d.itertuples():
        if r.home not in table or r.away not in table:
            continue
        for t, gf, ga in ((r.home, r.hg, r.ag), (r.away, r.ag, r.hg)):
            s = table[t]
            s[1] += gf; s[2] += ga; s[3] += 1
            if gf > ga: s[0] += 3; s[4] += 1
            elif gf == ga: s[0] += 1; s[5] += 1
            else: s[6] += 1
    played = set(zip(d.home, d.away))
    remaining = []
    for h in teams:
        for a in teams:
            if h != a and (h, a) not in played:
                lh, la = lambdas(p, h, a)
                remaining.append((h, a, lh, la))
    sim = simulate_season(teams, {t: v[:3] for t, v in table.items()}, remaining,
                          N_SIMULATIONS, cfg["ldc"], cfg["relegation"])
    for row in sim:
        s = table[row["equipe"]]
        row.update(j=int(s[3]), v=int(s[4]), n=int(s[5]), d=int(s[6]),
                   bp=int(s[1]), bc=int(s[2]))
    return sim, len(remaining)


# ---------------------------------------------------------------- backtest
def backtest(div, data, today, step_days=7):
    """Validation honnête : à chaque date, on ne connaît que le passé."""
    cur = season_start_year(today)
    first = data[data.season == cur - 1].date.min()
    if pd.isna(first):
        first = data[data.season == cur].date.min() + timedelta(days=28)
    recs = []
    c = first
    end = pd.Timestamp(today)
    while c < end:
        nxt = c + timedelta(days=step_days)
        test = data[(data.date >= c) & (data.date < nxt)]
        if len(test):
            s = int(test.season.iloc[0])
            p = fit_at(data, c, s)
            if p:
                for r in test.itertuples():
                    if r.home not in p["att"] or r.away not in p["att"]:
                        continue
                    lh, la, mk = predict_match(p, r.home, r.away)
                    m1 = implied([_f(r.odds_h), _f(r.odds_d), _f(r.odds_a)])
                    m2 = implied([_f(r.odds_o25), _f(r.odds_u25)])
                    recs.append({"comp": div, "date": r.date.strftime("%Y-%m-%d"), "dom": r.home, "ext": r.away,
                                 "hg": int(r.hg), "ag": int(r.ag), "p": mk,
                                 "lh": round(float(lh), 4), "la": round(float(la), 4), "rho": round(float(p["rho"]), 4),
                                 "m1": m1[0] if m1 else None, "m2": m2[0] if m2 else None,
                                 "cotes": [_f(r.odds_h), _f(r.odds_d), _f(r.odds_a),
                                           _f(r.odds_o25), _f(r.odds_u25)]})
        c = nxt
    return recs
