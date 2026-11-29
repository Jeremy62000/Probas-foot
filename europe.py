"""Coupes d'Europe : Ligue des champions, Ligue Europa, Ligue Conférence.

Principe (aucune IA) :
1. Un classement Elo commun à tous les clubs européens, calculé match après match sur
   3 saisons : championnats nationaux (football-data.co.uk) + matchs européens (ESPN).
   Les matchs européens relient les championnats entre eux.
2. L'écart d'Elo est converti en buts attendus par une régression de Poisson ajustée
   sur les matchs européens passés, puis en probabilités pour chaque pari.
"""
import json
import re
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import difflib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import context
import sources
from config import ROOT, UPCOMING_DAYS, season_start_year, fd_code
from models import score_matrix, markets, fit_rho, implied
from names import canonical, normalize

log = logging.getLogger("europe")
PARIS = ZoneInfo("Europe/Paris")
CACHE = ROOT / "data" / "raw" / "espn_v2"

COMPS = {  # slug ESPN -> (code site, nom, Elo de départ d'un club inconnu)
    "uefa.champions": ("UCL", "Ligue des champions", 1560),
    "uefa.europa": ("UEL", "Ligue Europa", 1500),
    "uefa.europa.conf": ("UECL", "Ligue Conférence", 1440),
    "uefa.champions_qual": ("UCL", "Ligue des champions · qualifications", 1460),
    "uefa.europa_qual": ("UEL", "Ligue Europa · qualifications", 1420),
    "uefa.europa.conf_qual": ("UECL", "Ligue Conférence · qualifications", 1380),
}
# championnats nationaux utilisés pour l'Elo : code football-data -> (pays ESPN, Elo de départ)
LEAGUES = {
    "E0": ("England", 1720), "SP1": ("Spain", 1690), "I1": ("Italy", 1680), "D1": ("Germany", 1670),
    "F1": ("France", 1640), "P1": ("Portugal", 1600), "N1": ("Netherlands", 1590), "B1": ("Belgium", 1560),
    "T1": ("Turkey", 1550), "G1": ("Greece", 1520), "SC0": ("Scotland", 1500),
    "AUT": ("Austria", 1520), "SWZ": ("Switzerland", 1510), "DNK": ("Denmark", 1500), "NOR": ("Norway", 1480),
    "SWE": ("Sweden", 1460), "POL": ("Poland", 1460), "ROU": ("Romania", 1440),
}
NEW_LEAGUES = {"AUT", "SWZ", "DNK", "NOR", "SWE", "POL", "ROU"}
COUNTRY_FIX = {"Türkiye": "Turkey", "Turkiye": "Turkey"}
ALIASES = {  # nom ESPN normalisé -> nom football-data
    "sporting cp": "Sp Lisbon", "sporting": "Sp Lisbon", "braga": "Sp Braga", "sporting braga": "Sp Braga",
    "olympiacos": "Olympiakos", "paok salonika": "PAOK", "paok": "PAOK", "aek athens": "AEK",
    "union st gilloise": "St. Gilloise", "union saint gilloise": "St. Gilloise", "royale union sg": "St. Gilloise",
    "gent": "Gent", "kaa gent": "Gent", "red bull salzburg": "Salzburg", "salzburg": "Salzburg",
    "deportivo": "La Coruna", "deportivo la coruna": "La Coruna",
    "ajax amsterdam": "Ajax", "feyenoord rotterdam": "Feyenoord", "twente": "Twente",
}
K_DOM, K_EUR, HFA = 20.0, 30.0, 65.0


# ---------------------------------------------------------------- ESPN
def _espn_day(slug: str, d: date, today: date, cache=None):
    f = (cache or CACHE) / slug / f"{d:%Y%m%d}.json"
    fresh = d < today - timedelta(days=3)
    if f.exists() and (fresh or time.time() - f.stat().st_mtime < 6 * 3600):
        return json.loads(f.read_text())
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={d:%Y%m%d}"
    events = []
    try:
        r = sources.SESSION.get(url, timeout=20)
        if r.status_code == 200:
            events = [_parse(e, slug) for e in r.json().get("events", [])]
            events = [e for e in events if e]
        elif r.status_code not in (400, 404):
            raise RuntimeError(r.status_code)
    except Exception as e:
        log.debug("ESPN %s %s : %s", slug, d, e)
        if f.exists():
            return json.loads(f.read_text())
        return []
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(events))
    return events


def _american(o):
    try:
        o = float(str(o).replace("+", ""))
        return round(1 + (o / 100 if o > 0 else 100 / -o), 3)
    except Exception:
        return None


def _col(team):
    """Couleur principale du club (#rrggbb) ; la couleur secondaire si la principale est blanche."""
    for k in ("color", "alternateColor"):
        c = str(team.get(k) or "").lower()
        if len(c) == 6 and c not in ("ffffff", "000000"):
            return "#" + c
    return ""


STATS = {"possessionPct": "poss", "totalShots": "tirs", "shotsOnTarget": "cadres",
         "wonCorners": "corners", "foulsCommitted": "fautes"}


def _stats(comp, c, tid):
    """Statistiques d'équipe d'un match terminé (possession, tirs, corners, fautes, cartons)."""
    raw = {x.get("name"): x.get("displayValue") for x in comp.get("statistics") or []}
    out = {}
    for k, v in STATS.items():
        try:
            out[v] = float(raw[k])
        except (KeyError, TypeError, ValueError):
            pass
    det = [d for d in c.get("details") or [] if (d.get("team") or {}).get("id") == tid]
    if out:
        out["jaunes"] = sum(bool(d.get("yellowCard")) for d in det)
        out["rouges"] = sum(bool(d.get("redCard")) for d in det)
    return out


def _minutes(c, tid):
    """Minutes des buts d'une équipe (temps additionnel compté à 45 ou 90)."""
    out = []
    for d in c.get("details") or []:
        if d.get("scoringPlay") and not d.get("shootout") and (d.get("team") or {}).get("id") == tid:
            ck = d.get("clock") or {}
            mt = re.match(r"\s*(\d+)", str(ck.get("displayValue") or ""))
            try:  # « 45'+2' » compte à 45 (1re mi-temps), « 90'+4' » à 90
                v = int(mt.group(1)) if mt else int(round(float(ck.get("value", 0)) / 60))
                out.append(min(120, max(1, v)))
            except (TypeError, ValueError):
                pass
    return out


def _parse(e, slug):
    try:
        c = e["competitions"][0]
        teams = {x["homeAway"]: x for x in c["competitors"]}
        h, a = teams["home"], teams["away"]
        when = datetime.fromisoformat(e["date"].replace("Z", "+00:00")).astimezone(PARIS)
        done = c["status"]["type"].get("completed", False)
        out = {"id": e["id"], "slug": slug, "date": when.strftime("%Y-%m-%d"), "heure": when.strftime("%H:%M"),
               "done": done, "etape": (e.get("season") or {}).get("slug", ""),
               "neutre": bool(c.get("neutralSite")),
               "pays": COUNTRY_FIX.get(((c.get("venue") or {}).get("address") or {}).get("country", ""),
                                       ((c.get("venue") or {}).get("address") or {}).get("country", "")),
               "h_id": h["team"]["id"], "h_nom": h["team"]["displayName"], "h_logo": h["team"].get("logo", ""),
               "a_id": a["team"]["id"], "a_nom": a["team"]["displayName"], "a_logo": a["team"].get("logo", ""),
               "h_col": _col(h["team"]), "a_col": _col(a["team"]),
               "h_court": h["team"].get("shortDisplayName", ""), "a_court": a["team"].get("shortDisplayName", ""),
               "hg": int(h["score"]) if done else None, "ag": int(a["score"]) if done else None}
        if done:
            out["h_st"], out["a_st"] = _stats(h, c, h["team"]["id"]), _stats(a, c, a["team"]["id"])
            out["h_min"], out["a_min"] = _minutes(c, h["team"]["id"]), _minutes(c, a["team"]["id"])
        odds = (c.get("odds") or [None])[0] or {}
        ml = odds.get("moneyline") or {}
        get = lambda side: _american(((ml.get(side) or {}).get("close") or {}).get("odds"))
        out["cotes"] = {"h": get("home"), "d": get("draw"), "a": get("away")}
        tot = odds.get("total") or {}
        over = (tot.get("over") or {}).get("close") or {}
        under = (tot.get("under") or {}).get("close") or {}
        if str(over.get("line", "")).endswith("2.5"):
            out["cotes"].update(o25=_american(over.get("odds")), u25=_american(under.get("odds")))
        return out
    except Exception:
        return None


def espn_events(today: date):
    cur = season_start_year(today)
    start, end = date(cur - 2, 7, 1), today + timedelta(days=UPCOMING_DAYS)
    jobs, d = [], start
    while d <= end:
        upcoming = d >= today
        for slug in COMPS:
            qual = slug.endswith("_qual")
            if upcoming:
                ok = d.month in (6, 7, 8) if qual else d.month not in (6, 7)
            elif qual:
                ok = d.month in (6, 7, 8) and d.weekday() in (1, 2, 3)
            else:
                ok = (d.month not in (6, 7) and d.weekday() in (1, 2, 3)) or \
                     (d.month in (5, 6) and d.weekday() == 5)  # finale de LDC le samedi
            if ok:
                jobs.append((slug, d))
        d += timedelta(days=1)
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda j: _espn_day(j[0], j[1], today), jobs))
    events = {e["id"]: e for day in res for e in day}
    log.info("ESPN : %d jours interrogés, %d matchs européens", len(jobs), len(events))
    return list(events.values())


# ---------------------------------------------------------------- championnats nationaux
def _new_league(code, start):
    df = sources._read_csv(sources._get(f"https://www.football-data.co.uk/new/{code}.csv", 12))
    h = "Home" if "Home" in df.columns else "HomeTeam"
    a = "Away" if "Away" in df.columns else "AwayTeam"
    hg = "HG" if "HG" in df.columns else "FTHG"
    ag = "AG" if "AG" in df.columns else "FTAG"
    out = pd.DataFrame({"date": pd.to_datetime(df["Date"], dayfirst=True, errors="coerce"),
                        "home": df[h].astype(str).str.strip(), "away": df[a].astype(str).str.strip(),
                        "hg": pd.to_numeric(df[hg], errors="coerce"), "ag": pd.to_numeric(df[ag], errors="coerce")})
    return out.dropna().query("date >= @start")


def domestic(big5: dict, today: date):
    """Matchs nationaux des 3 dernières saisons. big5 = données déjà chargées par clubs.py."""
    cur = season_start_year(today)
    start = pd.Timestamp(date(cur - 2, 7, 1))
    frames = []
    for code in LEAGUES:
        try:
            if code in big5:
                df = big5[code][["date", "home", "away", "hg", "ag"]].copy()
            elif code in NEW_LEAGUES:
                df = _new_league(code, start)
            else:
                df = pd.concat([sources.fd_season(code, fd_code(s), s == cur)[["date", "home", "away", "hg", "ag"]]
                                for s in range(cur - 2, cur + 1)])
            df = df[df.date >= start].copy()
            df["league"] = code
            frames.append(df)
        except Exception as e:
            log.info("championnat %s indisponible : %s", code, e)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------- correspondance des noms
def team_keys(events, dom: pd.DataFrame):
    """Identifiant ESPN -> nom de l'équipe dans les championnats nationaux (si trouvée)."""
    pools = {}
    for code, (pays, _) in LEAGUES.items():
        d = dom[dom.league == code]
        pools[pays] = set(d.home) | set(d.away)
    country = {}
    for e in events:
        if not e["neutre"] and e["pays"]:
            country.setdefault(e["h_id"], e["pays"])
    keys, names, logos = {}, {}, {}
    for e in events:
        for side in ("h", "a"):
            tid, nom = e[f"{side}_id"], e[f"{side}_nom"]
            names[tid], logos[tid] = nom, e[f"{side}_logo"]
            if tid in keys:
                continue
            pool = pools.get(country.get(tid, ""), set())
            keys[tid] = _match(nom, pool) or f"espn:{tid}"
    return keys, names, logos


def _match(nom, pool):
    if not pool:
        return None
    c = canonical(nom)
    if c in pool:
        return c
    n = normalize(nom)
    if ALIASES.get(n) in pool:
        return ALIASES[n]
    norm = {normalize(x): x for x in pool}
    if n in norm:
        return norm[n]
    best = difflib.get_close_matches(n, list(norm), n=1, cutoff=0.75)
    if best:
        return norm[best[0]]
    for k, v in norm.items():  # « fc porto » / « porto », « psv » / « psv eindhoven »
        if len(k) >= 4 and (k in n.split() or n in k.split() or k == n.replace(" ", "")):
            return v
    return None


# ---------------------------------------------------------------- Elo
def elo_history(matches: pd.DataFrame, first_season_end):
    elo, pre_h, pre_a, post_h, post_a = {}, [], [], [], []
    for r in matches.itertuples():
        for t, prior in ((r.home, r.prior_h), (r.away, r.prior_a)):
            if t not in elo:
                elo[t] = prior - (80 if r.kind == "dom" and r.date > first_season_end else 0)
        eh, ea = elo[r.home], elo[r.away]
        pre_h.append(eh); pre_a.append(ea)
        dr = eh - ea + (0 if r.neutre else HFA)
        we = 1 / (10 ** (-dr / 400) + 1)
        gd = abs(r.hg - r.ag)
        g = 1 if gd <= 1 else (1.5 if gd == 2 else 1.75 + (gd - 3) / 8)
        w = 1.0 if r.hg > r.ag else (0.5 if r.hg == r.ag else 0.0)
        delta = (K_EUR if r.kind == "eur" else K_DOM) * g * (w - we)
        elo[r.home] = eh + delta
        elo[r.away] = ea - delta
        post_h.append(elo[r.home]); post_a.append(elo[r.away])
    return elo, matches.assign(elo_h=pre_h, elo_a=pre_a, post_h=post_h, post_a=post_a)


def fit_goals(m: pd.DataFrame):
    """log λ_dom = a_dom + b·écart ; log λ_ext = a_ext − b·écart (écart = Elo dom − Elo ext, /400)."""
    d = ((m.elo_h - m.elo_a) / 400).values
    yh, ya = m.hg.values.astype(float), m.ag.values.astype(float)

    def f(p):
        lh, la = p[0] + p[2] * d, p[1] - p[2] * d
        eh, ea = np.exp(lh), np.exp(la)
        return (np.sum(eh - yh * lh) + np.sum(ea - ya * la),
                np.array([np.sum(eh - yh), np.sum(ea - ya), np.sum((eh - yh) * d) - np.sum((ea - ya) * d)]))

    ah, aa, b = minimize(f, [0.3, 0.1, 0.6], jac=True, method="L-BFGS-B").x
    rho = fit_rho(np.exp(ah + b * d), np.exp(aa - b * d), yh, ya, np.ones(len(m)))
    return {"a_dom": float(ah), "a_ext": float(aa), "b": float(b), "rho": float(rho)}


MAX_GAP = 350  # au-delà, l'écart d'Elo n'augmente plus les chances (évite des 98 % irréalistes)


def predict(gm, eh, ea, neutre=False):
    d = max(-MAX_GAP, min(MAX_GAP, eh - ea)) / 400
    ah, aa = (gm["a_dom"], gm["a_ext"]) if not neutre else ((gm["a_dom"] + gm["a_ext"]) / 2,) * 2
    lh, la = np.exp(ah + gm["b"] * d), np.exp(aa - gm["b"] * d)
    return float(lh), float(la), markets(score_matrix(lh, la, gm["rho"]))


# ---------------------------------------------------------------- assemblage
def build(big5: dict, today):
    today_d = pd.Timestamp(today).date()
    events = espn_events(today_d)
    if not events:
        raise RuntimeError("aucun match européen récupéré")
    dom = domestic(big5, today_d)
    keys, names, logos = team_keys(events, dom)

    prior_of = {}
    for r in dom.itertuples():
        prior_of.setdefault(r.home, LEAGUES[r.league][1]); prior_of.setdefault(r.away, LEAGUES[r.league][1])
    rows = []
    for r in dom.itertuples():
        rows.append((r.date, r.home, r.away, r.hg, r.ag, "dom", False, prior_of[r.home], prior_of[r.away], r.league))
    played = [e for e in events if e["done"] and e["hg"] is not None]
    for e in played:
        p = COMPS[e["slug"]][2]
        kh, ka = keys[e["h_id"]], keys[e["a_id"]]
        rows.append((pd.Timestamp(e["date"]), kh, ka, e["hg"], e["ag"],
                     "eur", e["neutre"], prior_of.get(kh, p), prior_of.get(ka, p), e["slug"]))
    M = pd.DataFrame(rows, columns=["date", "home", "away", "hg", "ag", "kind", "neutre", "prior_h", "prior_a", "comp"])
    M = M.sort_values("date").reset_index(drop=True)
    first_end = pd.Timestamp(date(season_start_year(today_d) - 1, 7, 1))
    elo, M = elo_history(M, first_end)
    log.info("Elo européen : %d clubs, %d matchs (dont %d européens)", len(elo), len(M), (M.kind == "eur").sum())

    eur = M[M.kind == "eur"]
    split = pd.Timestamp(today_d) - timedelta(days=365)
    train = eur[eur.date < split]
    gm = fit_goals(train if len(train) >= 300 else eur)
    disp = lambda k: names.get(k[5:], k) if k.startswith("espn:") else k
    recs = []
    by_id = {(pd.Timestamp(e["date"]), keys[e["h_id"]], keys[e["a_id"]]): e for e in played}
    for r in eur[eur.date >= split].itertuples():
        _, _, mk = predict(gm, r.elo_h, r.elo_a, r.neutre)
        c = by_id.get((r.date, r.home, r.away), {}).get("cotes", {}) or {}
        m1 = implied([c.get("h"), c.get("d"), c.get("a")])
        m2 = implied([c.get("o25"), c.get("u25")])
        ev = by_id.get((r.date, r.home, r.away), {})
        recs.append({"comp": "EUR", "code": COMPS.get(r.comp, ("EUR",))[0], "date": r.date.strftime("%Y-%m-%d"),
                     "dom": disp(r.home), "ext": disp(r.away), "logo_dom": ev.get("h_logo", ""),
                     "logo_ext": ev.get("a_logo", ""), "hg": int(r.hg), "ag": int(r.ag), "p": mk,
                     "m1": m1[0] if m1 else None, "m2": m2[0] if m2 else None,
                     "cotes": [c.get("h"), c.get("d"), c.get("a"), c.get("o25"), c.get("u25")]})
    gm = fit_goals(eur)

    logo_of = {}
    for tid, k in keys.items():
        logo_of.setdefault(disp(k), logos.get(tid, ""))
    ctx_df = M.assign(home=M.home.map(disp), away=M.away.map(disp))
    season_start = pd.Timestamp(date(season_start_year(today_d), 7, 1))

    upcoming = []
    for e in events:
        if e["done"] or not (str(today_d) <= e["date"] <= str(today_d + timedelta(days=UPCOMING_DAYS))):
            continue
        kh, ka = keys[e["h_id"]], keys[e["a_id"]]
        eh, ea = elo.get(kh, COMPS[e["slug"]][2]), elo.get(ka, COMPS[e["slug"]][2])
        lh, la, mk = predict(gm, eh, ea, e["neutre"])
        h, a = disp(kh), disp(ka)
        m1 = implied([e["cotes"].get("h"), e["cotes"].get("d"), e["cotes"].get("a")])
        m2 = implied([e["cotes"].get("o25"), e["cotes"].get("u25")])
        when = pd.Timestamp(e["date"])
        upcoming.append({
            "id": f"{COMPS[e['slug']][0]}-{e['id']}", "comp": COMPS[e["slug"]][0], "tournoi": COMPS[e["slug"]][1],
            "date": e["date"], "heure": e["heure"], "dom": h, "ext": a, "neutre": e["neutre"],
            "logo_dom": e["h_logo"], "logo_ext": e["a_logo"], "elo_dom": round(eh), "elo_ext": round(ea),
            "lh": round(lh, 2), "la": round(la, 2), "p": mk,
            "marche": {"1N2": m1[0] if m1 else None, "marge": m1[1] if m1 else None, "o25": m2[0][0] if m2 else None},
            "cotes": {k: v for k, v in e["cotes"].items() if v},
            "forme_dom": _form(ctx_df, h, when), "forme_ext": _form(ctx_df, a, when),
            "ctx": context.build(ctx_df, h, a, when, season_start),
            "col_dom": e.get("h_col", ""), "col_ext": e.get("a_col", ""),
            # « moyenne » : l'Elo relie bien les championnats suivis ; « limitée » : club d'un championnat non suivi
            "qualite": "limitee" if kh.startswith("espn:") or ka.startswith("espn:") else "moyenne",
        })
    upcoming.sort(key=lambda x: (x["date"], x["heure"]))

    # classement Elo des clubs ayant joué en Europe sur la période
    seen = set(eur.home) | set(eur.away)
    ranking = sorted(((disp(k), round(v)) for k, v in elo.items() if k in seen), key=lambda x: -x[1])[:80]
    elo_out = {disp(k): round(v) for k, v in elo.items() if k in seen or not k.startswith("espn:")}
    # courbe de niveau de la saison : Elo après chaque match (championnat + Europe)
    cs = M[M.date >= season_start]
    courbes = {}
    for r in cs.itertuples():
        for k, pre, post in ((r.home, r.elo_h, r.post_h), (r.away, r.elo_a, r.post_a)):
            n = disp(k)
            if n not in courbes:
                courbes[n] = [[(season_start).strftime("%Y-%m-%d"), round(pre)]]
            courbes[n].append([r.date.strftime("%Y-%m-%d"), round(post)])
    return {"a_venir": upcoming, "modele": gm, "elo": elo_out, "courbes": courbes,
            "classement": [{"rang": i + 1, "equipe": n, "elo": v, "logo": logo_of.get(n, "")}
                           for i, (n, v) in enumerate(ranking)]}, recs


def _form(df, team, before, n=5):
    d = df[((df.home == team) | (df.away == team)) & (df.date < before)].tail(n)
    out = []
    for r in d.itertuples():
        home = r.home == team
        gf, ga = (r.hg, r.ag) if home else (r.ag, r.hg)
        out.append({"res": "V" if gf > ga else ("N" if gf == ga else "D"), "score": f"{int(gf)}-{int(ga)}",
                    "adv": r.away if home else r.home, "dom": bool(home), "date": r.date.strftime("%d/%m")})
    return out


# ---------------------------------------------------------------- logos des compétitions
COMP_SLUGS = {"eng.1": "E0", "esp.1": "SP1", "ita.1": "I1", "ger.1": "D1", "fra.1": "F1",
              "uefa.champions": "UCL", "uefa.europa": "UEL", "uefa.europa.conf": "UECL"}


def comp_logos():
    """URL des logos officiels de chaque compétition (version normale et version pour fond sombre)."""
    out = {}
    for slug, code in COMP_SLUGS.items():
        try:
            raw = sources._get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard", 24 * 7)
            lg = (json.loads(raw).get("leagues") or [{}])[0]
            for lo in lg.get("logos") or []:
                rel = lo.get("rel") or []
                key = code + ("-dark" if "dark" in rel else "")
                if lo.get("href") and key not in out:
                    out[key] = lo["href"]
        except Exception as e:
            log.debug("logo %s indisponible : %s", slug, e)
    return out
