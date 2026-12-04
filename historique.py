"""Archive des pronostics d'avant-match et des résultats (rien n'est jamais effacé).

À chaque mise à jour :
  1. chaque match pas encore commencé est (ré)enregistré avec le pronostic du moment :
     on garde donc le dernier pronostic calculé avant le coup d'envoi ;
  2. les matchs terminés reçoivent leur score réel ;
  3. le site reçoit les 14 derniers jours en détail + un bilan global de toute l'archive.

Les 3 paris 12e Algo (prudent / équilibré / risqué, mise fixe 10 € chacun) : voir paris3.py.
L'ancien « pari 12e Algo » unique (choose_bet) reste archivé pour mémoire.
Cote du bookmaker quand on l'a (1N2, ±2,5 buts), sinon cote juste moins 5 % de marge (cote estimée).
"""
import json
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import paris3
import pdv
from config import SITE

log = logging.getLogger("historique")
FILE = SITE / "historique.json"
PARIS = ZoneInfo("Europe/Paris")
SAFE = ["1", "2", "1N", "N2", "12", "o15", "o25", "u25", "u35", "btts_oui", "btts_non"]
ODDS = {"1": "h", "N": "d", "2": "a", "o25": "o25", "u25": "u25"}
P_MIN, COTE_MIN, MARGE, MISE, JOURS = 0.75, 1.10, 0.95, 10.0, 14
WIN = {
    "1": lambda h, a: h > a, "N": lambda h, a: h == a, "2": lambda h, a: h < a,
    "1N": lambda h, a: h >= a, "N2": lambda h, a: h <= a, "12": lambda h, a: h != a,
    "o15": lambda h, a: h + a > 1.5, "o25": lambda h, a: h + a > 2.5,
    "u25": lambda h, a: h + a < 2.5, "u35": lambda h, a: h + a < 3.5,
    "btts_oui": lambda h, a: h > 0 and a > 0, "btts_non": lambda h, a: h == 0 or a == 0,
}


def load():
    try:
        return json.loads(FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save(h):
    FILE.write_text(json.dumps(h, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def choose_bet(p, cotes):
    """Le « pari 12e Algo » : toujours un pari par match, choisi selon ce qui a le mieux tenu
    sur les 2 saisons testées (voir analyse.py) :
      1. victoire à domicile si le modèle l'annonce à 60 % ou plus ;
      2. sinon +2,5 buts si annoncé à 75 % ou plus ;
      3. sinon le pari simple le plus probable au-dessus de 75 % ;
      4. sinon le pari simple le plus probable (moins sûr, signalé comme tel).
    Cote d'au moins 1,10 dans tous les cas."""
    def odd(k):
        real = (cotes or {}).get(ODDS.get(k, ""))
        return (round(float(real), 2), False) if real and real > 1 else (round(MARGE / p[k], 2), True)
    groups = []
    if p.get("1", 0) >= 0.60:
        groups.append(["1"])
    if p.get("o25", 0) >= 0.75:
        groups.append(["o25"])
    groups.append(sorted((k for k in SAFE if p.get(k, 0) > P_MIN), key=lambda k: -p[k]))
    groups.append(sorted((k for k in SAFE if k in p), key=lambda k: -p[k]))
    for g in groups:
        for k in g:
            c, est = odd(k)
            if c >= COTE_MIN:
                return {"k": k, "p": round(p[k], 4), "cote": c, "est": est}
    return None


def _entry(m, src):
    p = m["p"]
    sc = (p.get("scores") or [[1, 1, 0]])[0]
    e = {"id": m["id"], "comp": m["comp"], "date": m["date"], "heure": m.get("heure", ""),
         "dom": m["dom"], "ext": m["ext"], "p": [round(p["1"], 4), round(p["N"], 4), round(p["2"], 4)],
         "sc": [int(sc[0]), int(sc[1])], "sp": round(float(sc[2]), 4),
         "pari": choose_bet(p, m.get("cotes")), "src": src}
    if m.get("paris3"):
        e["paris3"] = m["paris3"]
    if m.get("test_nul"):
        e["test_nul"] = m["test_nul"]
    if (m.get("pdv") or {}).get("pick"):
        e["pdv"] = m["pdv"]["pick"]
    if m.get("lh"):
        e["lh"], e["la"] = round(m["lh"], 3), round(m["la"], 3)
    for k in ("tournoi", "code_dom", "code_ext", "logo_dom", "logo_ext"):
        if m.get(k):
            e[k] = m[k]
    return e


def _near(a, b, days=3):
    return abs((datetime.fromisoformat(a) - datetime.fromisoformat(b)).days) <= days


def snapshot(h, matchs, now=None):
    """Enregistre le pronostic des matchs pas encore commencés (écrase le précédent)."""
    now = now or datetime.now(PARIS)
    open_ = {(e["comp"], e["dom"], e["ext"]): e for e in h if "hg" not in e}
    n = 0
    for m in matchs:
        if m["heure"]:
            start = datetime.fromisoformat(f'{m["date"]}T{m["heure"]}').replace(tzinfo=PARIS)
        else:
            start = datetime.fromisoformat(m["date"]).replace(tzinfo=PARIS)  # heure inconnue : on fige la veille
        if start <= now:
            continue
        new = _entry(m, "direct")
        old = open_.get((m["comp"], m["dom"], m["ext"]))
        if old and _near(old["date"], m["date"]):
            old.clear(); old.update(new)
        else:
            h.append(new); open_[(m["comp"], m["dom"], m["ext"])] = new
        n += 1
    return n


def backfill(h, recs, today, logos_map):
    """Premier lancement : les 14 derniers jours sont reconstitués à partir de la validation."""
    if any(e["src"] == "direct" and "hg" in e for e in h) or any(e["src"] == "reconstitue" for e in h):
        return 0
    start = str((today - timedelta(days=JOURS)).date())
    have = {(e["dom"], e["ext"], e["date"]) for e in h}
    n = 0
    for r in recs:
        d = r.get("date")
        if not d or d < start or (r["dom"], r["ext"], d) in have:
            continue
        c = r.get("cotes") or []
        cotes = dict(zip(["h", "d", "a", "o25", "u25"], c)) if isinstance(c, list) else (c or {})
        cotes = {k: v for k, v in cotes.items() if v}
        m = {"id": f'{r.get("code") or r["comp"]}-{d}-{r["dom"]}-{r["ext"]}'.replace(" ", "_"),
             "comp": r.get("code") or r["comp"], "date": d, "heure": "", "dom": r["dom"], "ext": r["ext"],
             "p": r["p"], "cotes": cotes}
        for k in ("tournoi", "code_dom", "code_ext"):
            if r.get(k):
                m[k] = r[k]
        lg = logos_map.get(r["dom"]) or r.get("logo_dom")
        if lg:
            m["logo_dom"] = lg
        lg = logos_map.get(r["ext"]) or r.get("logo_ext")
        if lg:
            m["logo_ext"] = lg
        e = _entry(m, "reconstitue")
        e["hg"], e["ag"] = int(r["hg"]), int(r["ag"])
        h.append(e); n += 1
    return n


def upgrade(h, rhos, rho_eu):
    """Entrées d'avant les 3 niveaux : on retrouve les buts attendus à partir des probabilités 1N2
    enregistrées, puis on calcule les 3 paris qu'on aurait proposés (cotes estimées)."""
    n = 0
    for e in h:
        if "paris3" in e:
            continue
        rho = rhos.get(e["comp"], rho_eu)
        try:
            lh, la = (e["lh"], e["la"]) if e.get("lh") else paris3.fit_lambdas(e["p"][0], e["p"][2], rho)
            e["paris3"] = paris3.choose(lh, la, rho, {}, e["dom"], e["ext"])
            e["lh"], e["la"], e["p3_src"] = round(lh, 3), round(la, 3), "reconstitue"
            n += 1
        except Exception as ex:
            log.warning("upgrade %s : %s", e.get("id"), ex)
    return n


def fill(h, results):
    """results : [(date, dom, ext, hg, ag)] — score réel des matchs terminés."""
    idx = {}
    for d, dom, ext, hg, ag in results:
        idx.setdefault((dom, ext), []).append((d, int(hg), int(ag)))
    n = 0
    for e in h:
        if "hg" in e:
            continue
        for d, hg, ag in idx.get((e["dom"], e["ext"]), []):
            if _near(d, e["date"], 2):
                e["hg"], e["ag"] = hg, ag
                n += 1
                break
    return n


def _score(e):
    h, a, p = e["hg"], e["ag"], e["p"]
    fav = ["1", "N", "2"][max(range(3), key=lambda i: p[i])]
    real = "1" if h > a else ("N" if h == a else "2")
    out = dict(e, fav=fav, reel=real, fav_ok=fav == real, sc_ok=e["sc"] == [h, a])
    b = e.get("pari")
    if b:
        ok = WIN[b["k"]](h, a)
        out["pari"] = dict(b, ok=ok, gain=round(MISE * (b["cote"] - 1) if ok else -MISE, 2))
    if e.get("paris3"):
        P = {}
        for lvl, b in e["paris3"].items():
            ok = paris3.grade(b["k"], h, a)
            P[lvl] = dict(b, ok=ok, gain=0.0 if ok is None else round(MISE * (b["cote"] - 1) if ok else -MISE, 2))
        out["paris3"] = P
    if e.get("test_nul"):
        t = e["test_nul"]
        out["test_nul"] = dict(t, ok=h == a, gain=round(MISE * (t["cote"] - 1) if h == a else -MISE, 2))
    if e.get("pdv"):
        t = e["pdv"]
        ok = pdv.grade(t, h, a)
        out["pdv"] = dict(t, ok=ok, gain=0.0 if ok is None else round(MISE * (t["cote"] - 1) if ok else -MISE, 2))
    return out


def summary(h, today):
    done = sorted((_score(e) for e in h if "hg" in e), key=lambda e: (e["date"], e.get("heure", "")), reverse=True)
    start = str((today - timedelta(days=JOURS)).date())
    recent = [e for e in done if e["date"] >= start]

    def agg(L):
        bets = [e["pari"] for e in L if e.get("pari")]
        out = {"n": len(L), "fav_ok": sum(e["fav_ok"] for e in L), "sc_ok": sum(e["sc_ok"] for e in L),
               "paris": len(bets), "gagnes": sum(b["ok"] for b in bets),
               "mise": MISE * len(bets), "gain": round(sum(b["gain"] for b in bets), 2)}
        for lvl in paris3.LEVELS:
            B = [e["paris3"][lvl] for e in L if e.get("paris3") and lvl in e["paris3"]]
            joues = [b for b in B if b["ok"] is not None]
            out[lvl] = {"paris": len(joues), "gagnes": sum(b["ok"] for b in joues), "rembourses": len(B) - len(joues),
                        "mise": MISE * len(joues), "gain": round(sum(b["gain"] for b in B), 2),
                        "cote_moy": round(sum(b["cote"] for b in joues) / len(joues), 2) if joues else None}
        T = [e["test_nul"] for e in L if e.get("test_nul")]
        out["test_nul"] = {"paris": len(T), "gagnes": sum(t["ok"] for t in T), "mise": MISE * len(T),
                           "gain": round(sum(t["gain"] for t in T), 2)}
        V = [e["pdv"] for e in L if e.get("pdv") and e["pdv"]["ok"] is not None]
        out["pdv"] = {"paris": len(V), "gagnes": sum(t["ok"] for t in V), "mise": MISE * len(V),
                      "gain": round(sum(t["gain"] for t in V), 2)}
        return out
    return {"jours": JOURS, "regle": {"p_min": P_MIN, "cote_min": COTE_MIN, "mise": MISE, "marge": 1 - MARGE},
            "matchs": recent, "total_14j": agg(recent),
            "global": dict(agg(done), debut=done[-1]["date"] if done else None)}
