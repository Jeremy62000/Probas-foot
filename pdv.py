"""Cotes Parions Sport point de vente (FDJ).

Source : la liste officielle de l'offre au format PDF, publiée par la FDJ pour être imprimée
(https://www.pointdevente.parionssport.fdj.fr/generated/game/sportpdvpdf/Liste_A4_offre.pdf).
On y lit, pour chaque match : le numéro de pari et les cotes 1N2, handicap et mi-temps.
Les cotes sont comparées aux probabilités du modèle pour repérer les paris où la cote paie
plus que le risque estimé (« valeur »).
"""
import difflib
import logging
import re
import subprocess
import sys
import tempfile
from datetime import date

import numpy as np
from scipy.stats import poisson

import models
from names import normalize
from sources import SESSION

log = logging.getLogger("pdv")
URL = "https://www.pointdevente.parionssport.fdj.fr/generated/game/sportpdvpdf/Liste_A4_offre.pdf"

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
        n += 1
    return n


def _res3(g, dh=0, da=0):
    n = g.shape[0]
    i, j = np.indices(g.shape)
    d = (i + dh) - (j + da)
    return {"1": float(g[d > 0].sum()), "N": float(g[d == 0].sum()), "2": float(g[d < 0].sum())}


def hcp_label(k, dom, ext, h, a):
    """Pari handicap [h:a] dit en clair (h buts ajoutés à dom, a buts à ext)."""
    x, plus, moins = (a, ext, dom) if a else (h, dom, ext)
    tag = f" (handicap {h}:{a})"
    if not x:
        return {"1": dom, "N": "Nul", "2": ext}[k] + tag
    pk = {"1": dom, "2": ext}.get(k)
    if k == "N":
        return f"{moins} gagne par {x} but{'s' if x > 1 else ''} d'écart" + tag
    if pk == plus:
        return (f"{plus} gagne ou fait nul" if x == 1 else
                f"{plus} ne perd pas de plus de {x - 1} but{'s' if x > 2 else ''}") + tag
    return f"{moins} gagne par {x + 1} buts d'écart ou plus" + tag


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


def run(matchs, rhos, shares, today):
    try:
        offer = parse(fetch(), today)
    except Exception as e:
        log.warning("Parions Sport point de vente indisponible : %s", e)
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
    log.info("Parions Sport point de vente : %d cotes lues, %d matchs rattachés, %d paris avec valeur",
             len(offer), n, picks)
    return n, picks


if __name__ == "__main__":
    t = fetch()
    for e in parse(t, date.today()):
        print("PDV|", e)
