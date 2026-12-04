"""Cotes Parions Sport point de vente (FDJ) : toutes les cotes affichées par le site viennent d'ici.

Source : la base de l'offre que la FDJ publie pour son application (un fichier SQLite compressé) :
tous les marchés de chaque match (1N2, double chance, buts, les deux marquent, combinés, mi-temps,
scores exacts…) avec leurs cotes réelles. Si ce fichier est indisponible, on se rabat sur la liste
PDF imprimable (1N2, handicap et mi-temps seulement). Aucune cote n'est jamais estimée.
Les cotes sont comparées aux probabilités du modèle (marches.py) pour repérer les paris où la cote
paie plus que le risque estimé (« valeur »).
"""
import difflib
import io
import logging
import re
import sqlite3
import subprocess
import sys
import tempfile
import zipfile
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import poisson

import marches
import models
from names import normalize
from sources import SESSION

log = logging.getLogger("pdv")
URL = "https://www.pointdevente.parionssport.fdj.fr/generated/game/sportpdvpdf/Liste_A4_offre.pdf"
DB_URL = "https://www.pointdevente.parionssport.fdj.fr/service-sport-pointdevente-bff/v1/files/spdv_mobile_offre.sqlite.zip"
PARIS = ZoneInfo("Europe/Paris")
# compétitions de la base FDJ (identifiants) -> codes du site
COMP_IDS = {45452: "F1", 45399: "D1", 45402: "I1", 45456: "SP1", 45457: "E0", 45461: "UCL", 45460: "UEL", 46231: "UECL"}
# marchés lus (identifiants « pari_type » de la FDJ), voir marches.read_markets
PT = (1, 2, 3, 4, 5, 6, 7, 17, 23, 34, 36, 37, 38, 46, 54, 63, 78, 84, 87, 89, 91, 152, 263, 277)

# compétitions de la liste -> codes du site
COMPS = {"l1 mcdonalds": "F1", "ligue 1": "F1", "bundesliga": "D1", "premier league": "E0", "laliga": "SP1", "serie a": "I1",
         "bundesliga 1": "D1", "ligue des champions": "UCL", "champions league": "UCL",
         "ligue europa": "UEL", "europa league": "UEL", "conference league": "UECL",
         "ligue conference": "UECL", "ligue europa conference": "UECL"}
MOIS = {m: i + 1 for i, m in enumerate(["janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet",
                                         "aout", "septembre", "octobre", "novembre", "decembre"])}
JOURS = "lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche"
ODD = r"(?:\d+,\d+|nd)"
LINE = re.compile(rf"^\s*(?:(?P<comp>[^\d\s][^:]*?)\s+)?(?P<hr>\d\d:\d\d)\s+(?P<m>\S.*?)\s+(?P<n>\d{{1,4}})\s+"
                  rf"(?P<o1>{ODD})\s+(?P<oN>{ODD})\s+(?P<o2>{ODD})(?P<rest>.*)$")
HCP = re.compile(rf"^\s*(?P<n>\d{{1,4}})\s*\[(?P<h>\d+):(?P<a>\d+)\]\s*(?P<o1>{ODD})\s+(?P<oN>{ODD})\s+(?P<o2>{ODD})(?P<rest>.*)$")
TRI = re.compile(rf"^\s*(?P<n>\d{{1,4}})\s+(?P<o1>{ODD})\s+(?P<oN>{ODD})\s+(?P<o2>{ODD})")

# règle de sélection du « meilleur pari Parions Sport » d'un match
EV_MIN = 0.10      # la marge FDJ (≈ 12-13 %) et l'erreur du modèle imposent un écart net
P_MIN = 0.30       # pas de paris trop improbables
COTE = (1.40, 6.0)
ECART_MAX = 0.15  # points de probabilité au-delà desquels on se méfie du modèle


def _div(comp):
    if not comp:
        return None
    if comp in COMPS:
        return COMPS[comp]
    t = comp.split()
    if "f" in t or "u19" in t or "u21" in t:  # féminines, jeunes
        return None
    if "champions" in t:
        return "UCL"
    if "conference" in t or "conf" in t:
        return "UECL"
    if "europa" in t:
        return "UEL"
    return None


def _f(x):
    return None if x == "nd" else float(x.replace(",", "."))


def fetch():
    r = SESSION.get(URL, timeout=60)
    r.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(r.content)
        f.flush()
        return subprocess.run(["pdftotext", "-layout", f.name, "-"], capture_output=True, text=True,
                              check=True).stdout


def parse(text, today: date):
    """Liste des matchs de football des compétitions suivies, avec leurs cotes."""
    out, seen, day, comp = [], set(), None, None
    for raw in text.splitlines():
        l = raw.replace("ﬁ", "fi").replace("ﬂ", "fl")
        h = re.match(rf"^\s*({JOURS})\s+(\d{{1,2}})\s+(\w+)\s*$", normalize(l)) if len(l.strip()) < 40 else None
        if h and h.group(3) in MOIS:
            mo, d = MOIS[h.group(3)], int(h.group(2))
            y = today.year + (1 if mo < today.month - 6 else 0) - (1 if mo > today.month + 6 else 0)
            day, comp = date(y, mo, d), None
            continue
        m = LINE.match(l)
        if not m or not day:
            continue
        if m.group("comp"):
            comp = normalize(m.group("comp"))
        div = _div(comp)
        if not div:
            continue
        e = {"date": str(day), "fin": m.group("hr"), "comp": div, "match": m.group("m").strip(),
             "n": int(m.group("n")), "1": _f(m.group("o1")), "N": _f(m.group("oN")), "2": _f(m.group("o2"))}
        rest = m.group("rest")
        k = HCP.match(rest)
        if k:
            e["hcp"] = {"n": int(k.group("n")), "h": int(k.group("h")), "a": int(k.group("a")),
                        "1": _f(k.group("o1")), "N": _f(k.group("oN")), "2": _f(k.group("o2"))}
            rest = k.group("rest")
        t = TRI.match(rest)
        if t:
            e["mt"] = {"n": int(t.group("n")), "1": _f(t.group("o1")), "N": _f(t.group("oN")), "2": _f(t.group("o2"))}
        if (e["date"], e["n"]) not in seen:  # la « sélection » en tête de liste répète certains matchs
            seen.add((e["date"], e["n"]))
            out.append(e)
    return out


def fetch_db():
    """Télécharge et ouvre la base de l'offre FDJ (SQLite dans un zip). Renvoie (connexion, répertoire temporaire)."""
    r = SESSION.get(DB_URL, timeout=120)
    r.raise_for_status()
    tmp = tempfile.mkdtemp(prefix="fdj")
    zipfile.ZipFile(io.BytesIO(r.content)).extractall(tmp)
    path = next(p for p in __import__("pathlib").Path(tmp).iterdir() if p.suffix == ".sqlite")
    return sqlite3.connect(str(path)), path


def read_db(db):
    """Matchs de football de la base : [{id, match, cid, comp, ts, fin, m: [{pt, lib, hand, il, b: [[lib, cote, pos, team]]}]}]."""
    db.row_factory = sqlite3.Row
    ev = {}
    for e in db.execute("select o.event_id, o.match, o.start_ts, o.fin_ts, c.comp_id, c.comp from offer_1n2 o "
                        "join comp c on c.comp_id = o.comp_ref where c.sport_ref = 100"):
        ev[e["event_id"]] = {"id": e["event_id"], "match": e["match"], "cid": e["comp_id"], "comp": e["comp"],
                             "ts": e["start_ts"], "fin": e["fin_ts"], "m": []}
    mk = {}
    q = ("select m.event_id, m.market_id, m.lib, m.handicap, m.pari_type_ref, m.index_list, b.lib as bl, b.cote, b.pos, b.team "
         "from market m join buttons b on b.market_id = m.market_id "
         f"where m.pari_type_ref in ({','.join(map(str, PT))}) order by m.event_id, m.sort_order, m.market_id, b.pos")
    for r in db.execute(q):
        if r["event_id"] not in ev:
            continue
        x = mk.get(r["market_id"])
        if x is None:
            x = mk[r["market_id"]] = {"pt": r["pari_type_ref"], "lib": r["lib"], "hand": r["handicap"], "il": r["index_list"], "b": []}
            ev[r["event_id"]]["m"].append(x)
        x["b"].append([r["bl"], r["cote"], r["pos"], r["team"]])
    try:
        maj = db.execute("select created_ts from info").fetchone()[0]
    except Exception:
        maj = None
    return list(ev.values()), maj


def _code(e):
    c = COMP_IDS.get(e["cid"])
    if c:
        return c
    n = normalize(e["comp"])
    if re.search(r"monde|nations|euro 20|qualif|amicaux", n) and not re.search(r"\bf\b|\(f\)|femin", n) and "(F)" not in e["comp"]:
        return "NAT"
    return None


def offer_from_events(events):
    """Met la base FDJ au format de la liste PDF (1N2 + handicap + mi-temps) et garde les marchés bruts."""
    out = []
    for e in events:
        div = _code(e)
        if not div:
            continue
        by = {}
        for m in e["m"]:
            by.setdefault(m["pt"], []).append(m)
        m1 = (by.get(1) or [None])[0]
        if not m1 or len(m1["b"]) < 3:
            continue
        b = m1["b"]
        t0 = datetime.fromtimestamp(e["ts"], PARIS)
        t1 = datetime.fromtimestamp(e["fin"], PARIS)
        o = {"date": str(t0.date()), "fin": t1.strftime("%H:%M"), "comp": div, "match": e["match"], "n": m1["il"],
             "1": _c(b[0][1]), "N": _c(b[1][1]), "2": _c(b[2][1]), "teams": (b[0][3] or "", b[2][3] or ""), "rows": e["m"],
             "start": t0.strftime("%H:%M")}
        hs = []
        for h in by.get(3, []):
            k = re.match(r"\[(\d+):(\d+)\]", h["hand"] or "")
            if k and len(h["b"]) == 3:
                hs.append((max(1 / _c(x[1]) for x in h["b"] if _c(x[1])) if all(_c(x[1]) for x in h["b"]) else 9,
                           {"n": h["il"], "h": int(k.group(1)), "a": int(k.group(2)), "1": _c(h["b"][0][1]),
                            "N": _c(h["b"][1][1]), "2": _c(h["b"][2][1])}))
        if hs:
            o["hcp"] = min(hs, key=lambda x: x[0])[1]  # le handicap le plus équilibré
        t = (by.get(2) or [None])[0]
        if t and len(t["b"]) == 3:
            o["mt"] = {"n": t["il"], "1": _c(t["b"][0][1]), "N": _c(t["b"][1][1]), "2": _c(t["b"][2][1])}
        out.append(o)
    return out


def _c(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if x > 1 else None


def _sim(a, b):
    a, b = normalize(a), normalize(b)
    if not a or not b:
        return 0.0
    r = difflib.SequenceMatcher(None, a, b).ratio()
    ta, tb = set(a.split()), set(b.split())
    if ta & tb:
        r = max(r, 0.75)
    if a[:4] == b[:4]:
        r = max(r, 0.7)
    return r


def _pair_score(label, dom, ext):
    """Le libellé « Dom-Ext » peut contenir d'autres tirets : on teste chaque coupure."""
    best = 0.0
    for i, c in enumerate(label):
        if c == "-":
            best = max(best, (_sim(label[:i], dom) + _sim(label[i + 1:], ext)) / 2)
    return best


def attach(matchs, offer):
    """Rattache chaque cote FDJ au match du site (même jour, même compétition, noms proches)."""
    cand = []
    for i, m in enumerate(matchs):
        for j, o in enumerate(offer):
            if o["comp"] != m["comp"] or o["date"] != m["date"]:
                continue
            s = _pair_score(o["match"], m["dom"], m["ext"])
            if m.get("heure") and o["fin"]:
                hm = int(m["heure"][:2]) * 60 + int(m["heure"][3:5])
                ho = int(o["fin"][:2]) * 60 + int(o["fin"][3:5])
                if 0 <= hm - ho <= 20:
                    s += 0.15
            if s >= 0.55:
                cand.append((s, i, j))
    used_m, used_o, n = set(), set(), 0
    for s, i, j in sorted(cand, reverse=True):
        if i in used_m or j in used_o:
            continue
        used_m.add(i); used_o.add(j)
        o = offer[j]
        matchs[i]["pdv"] = {k: o[k] for k in ("n", "1", "N", "2", "hcp", "mt", "match") if k in o}
        if o.get("rows"):
            matchs[i]["_pdv"] = o
        n += 1
    return n


def _res3(g, dh=0, da=0):
    n = g.shape[0]
    i, j = np.indices(g.shape)
    d = (i + dh) - (j + da)
    return {"1": float(g[d > 0].sum()), "N": float(g[d == 0].sum()), "2": float(g[d < 0].sum())}


hcp_label = marches.hcp_label


def evaluate(m, rho, sh):
    """Probabilités du modèle pour chaque cote FDJ, valeur (EV) et meilleur pari du match."""
    P = m.get("pdv")
    if not P or not m.get("lh"):
        return None
    g = models.score_matrix(m["lh"], m["la"], rho, 10)
    g = g / g.sum()
    rows = []

    def add(mk, k, lab, p, c, n):
        if c:
            rows.append({"mk": mk, "k": k, "lab": lab, "n": n, "cote": c, "p": round(p, 4), "ev": round(p * c - 1, 4)})

    base = _res3(g)
    for k, lab in (("1", m["dom"]), ("N", "Nul"), ("2", m["ext"])):
        add("1N2", k, lab, base[k], P.get(k), P["n"])
    H = P.get("hcp")
    if H:
        r = _res3(g, H["h"], H["a"])
        for k in ("1", "N", "2"):
            add("hcp", k, hcp_label(k, m["dom"], m["ext"], H["h"], H["a"]), r[k], H.get(k), H["n"])
    T = P.get("mt")
    if T:
        x = np.arange(9)
        gh = np.outer(poisson.pmf(x, m["lh"] * sh), poisson.pmf(x, m["la"] * sh))
        r = _res3(gh / gh.sum())
        for k, lab in (("1", m["dom"]), ("N", "Nul"), ("2", m["ext"])):
            add("mt", k, f"{lab} à la mi-temps", r[k], T.get(k), T["n"])
    # probabilité « juste » du bookmaker (marge retirée), marché par marché
    for mk in ("1N2", "hcp", "mt"):
        R = [r for r in rows if r["mk"] == mk]
        s = sum(1 / r["cote"] for r in R)
        for r in R:
            r["q"] = round(1 / r["cote"] / s, 4) if len(R) == 3 and s else None
    # un écart énorme avec le bookmaker signale presque toujours une info que le modèle n'a pas
    best = [r for r in rows if r["mk"] != "mt" and r["p"] >= P_MIN and COTE[0] <= r["cote"] <= COTE[1]
            and r["ev"] >= EV_MIN and r["q"] is not None and r["p"] - r["q"] <= ECART_MAX]
    best.sort(key=lambda r: -r["ev"])
    ev = m.pop("_pdv", None)
    if ev:  # tous les autres marchés de la FDJ, avec la probabilité du modèle pour chaque issue
        try:
            mk = marches.read_markets(ev["rows"], ev["teams"][0], ev["teams"][1], m["dom"], m["ext"])
            P["mk"] = marches.evaluate(mk, marches.Ctx(m["lh"], m["la"], rho, sh), (m["dom"], m["ext"]))
        except Exception as e:  # un marché mal formé ne doit pas bloquer les autres matchs
            log.warning("marchés %s : %s", m.get("id"), e)
    P["paris"] = rows
    P["marge"] = round(sum(1 / P[k] for k in "1N2" if P.get(k)) - 1, 4) if all(P.get(k) for k in "1N2") else None
    P["pick"] = best[0] if best else None
    return P["pick"]


def grade(pick, h, a):
    """Résultat d'un pari 1N2 ou handicap à partir du score final."""
    if pick["mk"] == "mt":
        return None
    dh, da = (pick.get("h", 0), pick.get("a", 0)) if pick["mk"] == "hcp" else (0, 0)
    d = (h + dh) - (a + da)
    real = "1" if d > 0 else "N" if d == 0 else "2"
    return real == pick["k"]


INFO = {}


def run(matchs, rhos, shares, today):
    """Rattache l'offre FDJ aux matchs, calcule la valeur de chaque pari. Renvoie (matchs rattachés, paris avec valeur)."""
    offer, src, maj = [], None, None
    try:
        db, path = fetch_db()
        events, maj = read_db(db)
        offer, src = offer_from_events(events), "base"
        log.info("base FDJ lue : %d matchs de football", len(events))
    except Exception as e:
        log.warning("base FDJ indisponible (%s) : on lit la liste PDF", e)
        try:
            offer, src = parse(fetch(), today), "pdf"
        except Exception as e2:
            log.warning("Parions Sport point de vente indisponible : %s", e2)
            return 0, 0
    n = attach(matchs, offer)
    picks = 0
    for m in matchs:
        if m.get("pdv"):
            pk = evaluate(m, rhos.get(m["comp"], 0.0), shares.get(m["comp"], 0.45))
            if pk:
                if pk["mk"] == "hcp":
                    pk["h"], pk["a"] = m["pdv"]["hcp"]["h"], m["pdv"]["hcp"]["a"]
                picks += 1
        m.pop("_pdv", None)
    INFO.update({"source": src, "maj": maj, "offre": len(offer), "matchs": n,
                 "marches": sum(len(g["rows"]) for m in matchs for g in (m.get("pdv") or {}).get("mk", []))})
    log.info("Parions Sport point de vente (%s) : %d matchs dans l'offre, %d rattachés, %d paris avec valeur",
             src, len(offer), n, picks)
    return n, picks


if __name__ == "__main__":
    t = fetch()
    for e in parse(t, date.today()):
        print("PDV|", e)
