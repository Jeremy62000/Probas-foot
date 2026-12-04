"""Paris Parions Sport point de vente (football) : catalogue, règles de jeu et probabilités du modèle.

Chaque marché lu dans la base de la FDJ est traduit en « issues » : une clé stable (k), un libellé court,
la cote réelle et une règle qui dit si l'issue gagne d'après le score. La probabilité du modèle de chaque
issue est la somme de la grille de scores (Poisson + Dixon-Coles) sur les scores qui la font gagner.

Les clés servent aussi à noter les paris après le match (rule_of) : elles ne changent pas.
"""
import re

import numpy as np
from scipy.stats import poisson

import models

# ---------------------------------------------------------------- clés -> règle de jeu, libellé, famille
RES = {"1": lambda h, a: h > a, "N": lambda h, a: h == a, "2": lambda h, a: h < a}
DC = {"1N": lambda h, a: h >= a, "N2": lambda h, a: h <= a, "12": lambda h, a: h != a}
_AND = lambda f, g: (lambda h, a: f(h, a) & g(h, a))
_TOT = lambda s, l: (lambda h, a: (h + a > l) if s == "o" else (h + a < l))
_BTTS = lambda y: (lambda h, a: ((h > 0) & (a > 0)) if y else ((h == 0) | (a == 0)))
_KEY = re.compile(r"^(?:(1N|N2|12|1|N|2)|(btts|nbtts))_(?:(o|u)(\d\d)|(btts|nbtts))$")


def _line(code):
    return int(code) / 10


def _grp(code):  # 'dom' | 'ext' | 'x' -> pour les libellés
    return code


def rule_of(k):
    """Règle de jeu d'une clé : (h, a) -> vrai / faux / None (remboursé). Sert à noter les paris."""
    if k in RES:
        return RES[k]
    if k in DC:
        return DC[k]
    if k in ("dnb1", "dnb2"):
        s = 1 if k == "dnb1" else -1
        return lambda h, a: None if h == a else (h - a) * s > 0
    m = re.fullmatch(r"(o|u)(\d\d)", k)
    if m:
        return _TOT(m.group(1), _line(m.group(2)))
    m = re.fullmatch(r"(dom|ext)_(o|u)(\d\d)", k)
    if m:
        l, s = _line(m.group(3)), m.group(2)
        return (lambda h, a: (h > l) if s == "o" else (h < l)) if m.group(1) == "dom" else \
               (lambda h, a: (a > l) if s == "o" else (a < l))
    if k == "btts_oui":
        return _BTTS(True)
    if k == "btts_non":
        return _BTTS(False)
    if k == "cs_dom":  # ancien nom : « {ext} ne marque pas »
        return lambda h, a: a == 0
    if k == "cs_ext":
        return lambda h, a: h == 0
    m = re.fullmatch(r"(1N|N2|12|1|N|2)_(btts|nbtts)", k)
    if m:
        return _AND((RES.get(m.group(1)) or DC[m.group(1)]), _BTTS(m.group(2) == "btts"))
    m = re.fullmatch(r"(1N|N2|12|1|N|2)_(o|u)(\d\d)", k)
    if m:
        return _AND((RES.get(m.group(1)) or DC[m.group(1)]), _TOT(m.group(2), _line(m.group(3))))
    m = re.fullmatch(r"(btts|nbtts)_(o|u)(\d\d)", k)
    if m:
        return _AND(_BTTS(m.group(1) == "btts"), _TOT(m.group(2), _line(m.group(3))))
    m = re.fullmatch(r"([12])_cs", k)  # ancien : victoire sans encaisser
    if m:
        return _AND(RES[m.group(1)], lambda h, a: (h == 0) | (a == 0))
    m = re.fullmatch(r"hcp_(\d+)_(\d+)_(1|N|2)", k)
    if m:
        dh, da, r = int(m.group(1)), int(m.group(2)), m.group(3)
        return lambda h, a: RES[r](h + dh, a + da)
    m = re.fullmatch(r"sc_(\d+)_(\d+)", k)
    if m:
        x, y = int(m.group(1)), int(m.group(2))
        return lambda h, a: (h == x) & (a == y)
    m = re.fullmatch(r"wcs_(dom|ext)_(oui|non)", k)
    if m:
        w = (lambda h, a: (h > a) & (a == 0)) if m.group(1) == "dom" else (lambda h, a: (a > h) & (h == 0))
        return w if m.group(2) == "oui" else (lambda h, a: np.logical_not(w(h, a)))
    m = re.fullmatch(r"fh_(dom|ext)_([pm])(\d+)", k)
    if m:
        x = int(m.group(3)) / 10 * (1 if m.group(2) == "p" else -1)
        return (lambda h, a: (h - a + x) > 0) if m.group(1) == "dom" else (lambda h, a: (a - h + x) > 0)
    m = re.fullmatch(r"ec_(n|[de][123])", k)
    if m:
        c = m.group(1)
        if c == "n":
            return lambda h, a: h == a
        s, n = (1 if c[0] == "d" else -1), int(c[1])
        return (lambda h, a: (h - a) * s >= n) if n == 3 else (lambda h, a: (h - a) * s == n)
    m = re.fullmatch(r"tr_(\d+)_(\d+|p)", k)
    if m:
        lo, hi = int(m.group(1)), m.group(2)
        return (lambda h, a: h + a >= lo) if hi == "p" else (lambda h, a, hi=int(hi): (h + a >= lo) & (h + a <= hi))
    m = re.fullmatch(r"qm_(none|dom|ext|both)", k)
    if m:
        c = m.group(1)
        return {"none": lambda h, a: (h == 0) & (a == 0), "dom": lambda h, a: (h > 0) & (a == 0),
                "ext": lambda h, a: (h == 0) & (a > 0), "both": lambda h, a: (h > 0) & (a > 0)}[c]
    m = re.fullmatch(r"(dom|ext)_x(\d)(p?)", k)
    if m:
        n, plus = int(m.group(2)), bool(m.group(3))
        g = (lambda h, a: h) if m.group(1) == "dom" else (lambda h, a: a)
        return (lambda h, a: g(h, a) >= n) if plus else (lambda h, a: g(h, a) == n)
    raise KeyError(k)


class _Rules(dict):
    """paris3.RULES[k] : accepte toutes les clés, anciennes ou nouvelles."""

    def __missing__(self, k):
        r = rule_of(k)
        self[k] = r
        return r


RULES = _Rules()


def grade(k, h, a):
    """1 gagné, 0 perdu, None remboursé."""
    r = rule_of(k)(h, a)
    return None if r is None else int(bool(r))


def fam_of(k):
    """Famille d'un pari : les 3 paris d'un match sont toujours de familles différentes. None = jamais proposé."""
    if k in ("1", "N", "2", "dnb1", "dnb2"):
        return "res"
    if k in ("1N", "N2", "12"):
        return "dc"
    if re.fullmatch(r"[ou]\d\d", k):
        return "tot"
    if k in ("btts_oui", "btts_non"):
        return "btts"
    if re.fullmatch(r"(dom|ext)_u05", k) or k in ("cs_dom", "cs_ext"):
        return "cs"
    if re.fullmatch(r"(dom|ext)_[ou]\d\d", k):
        return "team"
    if _KEY.match(k) or re.fullmatch(r"[12]_cs", k):
        return "combo"
    return None


def _n(l, plus):
    n = int(l + 0.5) if plus else int(l - 0.5)
    return n


def _buts(n):
    return f"{n} but{'s' if n > 1 else ''}"


def label(k, d, e):
    """Libellé clair d'une clé, avec les noms des équipes."""
    sub = {"1": f"Victoire {d}", "N": "Match nul", "2": f"Victoire {e}",
           "1N": f"{d} gagne ou nul", "N2": f"{e} gagne ou nul", "12": "Pas de match nul"}
    if k in sub:
        return sub[k]
    if k == "dnb1":
        return f"{d} gagne (remboursé si nul)"
    if k == "dnb2":
        return f"{e} gagne (remboursé si nul)"
    m = re.fullmatch(r"([ou])(\d\d)", k)
    if m:
        l = _line(m.group(2))
        if m.group(1) == "o":
            return f"{_buts(_n(l, True))} ou plus dans le match"
        n = _n(l, False)
        return "Aucun but dans le match" if n == 0 else f"{_buts(n)} ou moins dans le match"
    m = re.fullmatch(r"(dom|ext)_([ou])(\d\d)", k)
    if m:
        t, l = (d if m.group(1) == "dom" else e), _line(m.group(3))
        if m.group(2) == "o":
            n = _n(l, True)
            return f"{t} marque au moins 1 but" if n == 1 else f"{t} marque {n} buts ou plus"
        n = _n(l, False)
        return f"{t} ne marque pas" if n == 0 else f"{t} marque {_buts(n)} au plus"
    if k == "btts_oui":
        return "Les deux équipes marquent"
    if k == "btts_non":
        return "Au moins une équipe ne marque pas"
    if k == "cs_dom":
        return f"{e} ne marque pas"
    if k == "cs_ext":
        return f"{d} ne marque pas"
    m = re.fullmatch(r"(1N|N2|12|1|N|2)_(btts|nbtts)", k)
    if m:
        return f"{sub[m.group(1)]} et " + ("les deux équipes marquent" if m.group(2) == "btts" else "une équipe ne marque pas")
    m = re.fullmatch(r"(1N|N2|12|1|N|2)_([ou])(\d\d)", k)
    if m:
        l = _line(m.group(3))
        t = f"{_buts(_n(l, True))} ou plus" if m.group(2) == "o" else (
            f"{_buts(_n(l, False))} ou moins" if _n(l, False) else "aucun but")
        return f"{sub[m.group(1)]} et {t}"
    m = re.fullmatch(r"(btts|nbtts)_([ou])(\d\d)", k)
    if m:
        l = _line(m.group(3))
        t = f"{_buts(_n(l, True))} ou plus" if m.group(2) == "o" else f"{_buts(_n(l, False))} ou moins"
        return ("Les deux marquent" if m.group(1) == "btts" else "Une équipe ne marque pas") + f" et {t}"
    m = re.fullmatch(r"([12])_cs", k)
    if m:
        return f"{sub[m.group(1)]} sans encaisser"
    m = re.fullmatch(r"hcp_(\d+)_(\d+)_(1|N|2)", k)
    if m:
        return hcp_label(m.group(3), d, e, int(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r"sc_(\d+)_(\d+)", k)
    if m:
        return f"Score exact {m.group(1)}-{m.group(2)}"
    return k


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


def hcp_short(k, dom, ext, h, a):
    """Libellé clair d'une case handicap (le « +1 » seul prête à confusion) :
    « Toulouse +1 (gagne ou nul) », « Paris SG gagne de 1 but », « Paris SG gagne de 2 buts ou + »."""
    x = h - a
    if x == 0:
        return {"1": dom, "N": "Nul", "2": ext}[k]
    rec, giv = (dom, ext) if x > 0 else (ext, dom)      # équipe qui reçoit les buts / équipe qui les donne
    n = abs(x)
    recoit = "1" if x > 0 else "2"
    if k == recoit:
        return f"{rec} +{n} (gagne ou nul)" if n == 1 else f"{rec} +{n} (perd de {n - 1} but{'s' if n > 2 else ''} max)"
    if k == "N":
        return f"{giv} gagne de {n} but{'s' if n > 1 else ''}"
    return f"{giv} gagne de {n + 1} buts ou +"


def fh_label(team, txt, v):
    """Face à face handicap (±x,5) : libellé clair."""
    n = int(abs(v) + 0.5)                                  # 0,5 -> 1 ; 1,5 -> 2 ; 3,5 -> 4
    if v > 0:
        if n == 1:
            return f"{team} {txt} (gagne ou nul)"
        return f"{team} {txt} (perd de {n - 1} but{'s' if n > 2 else ''} max)"
    return f"{team} {txt} (gagne le match)" if n == 1 else f"{team} {txt} (gagne de {n} buts ou +)"


# ---------------------------------------------------------------- lecture des marchés de la FDJ
def _num(s):
    m = re.search(r"(\d+(?:[.,]\d+)?)", s or "")
    return float(m.group(1).replace(",", ".")) if m else None


def _kl(l):
    return f"{l:.1f}".replace(".", "")  # 2.5 -> '25'


def _fl(l):
    return f"{l:.1f}".replace(".", ",")  # 2.5 -> '2,5'


def _norm(s):
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


# familles : (catégorie, titre, ordre). {d} et {e} = équipes. Les lignes d'une même famille se regroupent.
CAT = ["res", "buts", "combo", "mt", "score"]
FAM = {
    "res": ("res", "Résultat du match (1N2)", 0), "dc": ("res", "Double chance", 1), "dnb": ("res", "Remboursé si match nul", 2),
    "ec": ("res", "Écart au score", 3), "hcp": ("res", "Handicap", 4), "fh": ("res", "Face à face handicap", 5),
    "tot": ("buts", "Nombre de buts dans le match", 10), "btts": ("buts", "Les deux équipes marquent", 11),
    "tot_d": ("buts", "Buts de {d}", 12), "tot_e": ("buts", "Buts de {e}", 13), "qm": ("buts", "Quelle équipe marque ?", 14),
    "tr": ("buts", "Tranche de buts dans le match", 15), "x_d": ("buts", "Nombre de buts de {d}", 16),
    "x_e": ("buts", "Nombre de buts de {e}", 17),
    "r_tot": ("combo", "Résultat et nombre de buts", 20), "r_btts": ("combo", "Résultat et les deux équipes marquent", 21),
    "dc_tot": ("combo", "Double chance et nombre de buts", 22), "dc_btts": ("combo", "Double chance et les deux marquent", 23),
    "b_tot": ("combo", "Les deux marquent et nombre de buts", 24), "wcs_d": ("combo", "{d} gagne sans prendre de but", 25),
    "wcs_e": ("combo", "{e} gagne sans prendre de but", 26),
    "mt_res": ("mt", "Résultat à la mi-temps", 30), "mt_tot": ("mt", "Buts en 1re mi-temps", 31),
    "h2_tot": ("mt", "Buts en 2e mi-temps", 32), "mt_best": ("mt", "Mi-temps avec le plus de buts", 33),
    "htft": ("mt", "Mi-temps / fin de match", 34),
    "score": ("score", "Score exact", 40), "scm": ("score", "Score exact par groupes", 41),
}
EXACT_SUM = {"res": 1, "dc": 2, "ec": 1, "hcp": 1, "fh": 1, "tot": 1, "btts": 1, "tot_d": 1, "tot_e": 1, "qm": 1, "tr": 1,
             "x_d": 1, "x_e": 1, "r_tot": 1, "r_btts": 1, "dc_tot": 2, "dc_btts": 2, "b_tot": 1, "wcs_d": 1, "wcs_e": 1,
             "mt_res": 1, "mt_tot": 1, "h2_tot": 1, "mt_best": 1, "htft": 1, "score": 1, "scm": 1}


def _cote(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if x > 1.0 else None


def read_markets(rows, dm, em, d, e):
    """rows : marchés d'un match [{pt, lib, hand, il, b: [[lib, cote, pos, team, ...]]}] ; dm, em : équipes selon la FDJ
    (pour reconnaître les libellés) ; d, e : équipes selon le site (pour les afficher).
    Renvoie [{fam, row, n, o: [{k, s, cote, f, kind}]}] ; f = règle (h, a) ou (a1, b1, a2, b2) pour kind « ht »."""
    D, E = _norm(dm), _norm(em)
    out = []

    def mk(fam, row, n, o, kind="ft", extra=None):
        o = [x for x in o if x["cote"]]
        if o:
            out.append({"fam": fam, "row": row, "n": n, "o": o, "kind": kind, **(extra or {})})

    def side(t):
        t = _norm(t)
        return "d" if t == D else "e" if t == E else None

    def res_of(t):  # « Chelsea » / « Match nul » / « N » -> 1 N 2
        t = _norm(t)
        return "1" if t == D else "2" if t == E else "N" if t in ("n", "nul", "match nul") else None

    def O(k, s, c, f=None):
        return {"k": k, "s": s, "cote": _cote(c), "f": f or rule_of(k)}

    for r in rows:
        pt, lib, hand, il, B = r["pt"], r.get("lib") or "", r.get("hand") or "", r.get("il"), r["b"]
        by = {b[2]: b for b in B}  # par position
        txt = lambda b: b[0] or ""
        try:
            if pt == 1:
                mk("res", "", il, [O("1", d, B[0][1]), O("N", "Nul", B[1][1]), O("2", e, B[2][1])])
            elif pt == 6:
                mk("dc", "", None, [O({"1/N": "1N", "N/2": "N2", "1/2": "12"}[txt(b)], {"1/N": f"{d} ou nul", "N/2": f"Nul ou {e}",
                                      "1/2": "Pas de nul"}[txt(b)], b[1]) for b in B])
            elif pt == 37:
                mk("dnb", "", None, [O("dnb1" if side(txt(b)) == "d" else "dnb2", txt(b), b[1]) for b in B if side(txt(b))])
            elif pt == 36:
                names = {"Nul": ("ec_n", "Nul")}
                o = []
                for b in B:
                    t = txt(b)
                    if t == "Nul":
                        o.append(O("ec_n", "Match nul", b[1]))
                        continue
                    who = "d" if t.startswith("E1") else "e" if t.startswith("E2") else None
                    n = re.search(r"exactement (\d)", t)
                    n = int(n.group(1)) if n else 3 if re.search(r"au - 3", t) else None
                    if who and n:
                        o.append(O(f"ec_{who}{n}", f"{d if who == 'd' else e} de {n}{' ou +' if n == 3 else ''}", b[1]))
                mk("ec", "", None, o)
            elif pt == 3:
                m = re.match(r"\[(\d+):(\d+)\]", hand)
                if m:
                    h, a = int(m.group(1)), int(m.group(2))
                    mk("hcp", f"[{h}:{a}]", il, [O(f"hcp_{h}_{a}_{k}", hcp_short(k, d, e, h, a), by[p][1])
                                                  for p, k in ((1, "1"), (2, "N"), (3, "2")) if p in by], extra={"hcp": [h, a]})
            elif pt == 277:
                o = []
                for b in B:
                    m = re.match(r"(.+?) \[([+-]\d+(?:,\d+)?)\]", txt(b))
                    s = side(m.group(1)) if m else None
                    if s:
                        v = float(m.group(2).replace(",", "."))
                        o.append(O(f"fh_{'dom' if s == 'd' else 'ext'}_{'p' if v > 0 else 'm'}{int(round(abs(v) * 10))}",
                                   fh_label(d if s == 'd' else e, m.group(2), v), b[1]))
                mk("fh", "", None, o)
            elif pt == 7:
                l = _num(hand)
                if l is None:
                    continue
                who = None
                if lib != "Plus/Moins":
                    who = side(lib.replace("Plus/Moins", "").strip())
                    if not who:
                        continue
                o = []
                for b in B:
                    s = "o" if txt(b).startswith("Plus") else "u" if txt(b).startswith("Moins") else None
                    if s:
                        o.append(O(f"{s}{_kl(l)}" if not who else f"{'dom' if who == 'd' else 'ext'}_{s}{_kl(l)}",
                                   f"{'Plus' if s == 'o' else 'Moins'} de {_fl(l)}", b[1]))
                mk("tot" if not who else f"tot_{who}", _fl(l), None, o, extra={"line": l})
            elif pt == 34:
                mk("btts", "", None, [O("btts_oui" if txt(b) == "Oui" else "btts_non", txt(b), b[1]) for b in B if txt(b) in ("Oui", "Non")])
            elif pt == 23:
                l = _num(hand)
                o = []
                for b in B:
                    m = re.match(r"(.+?) et (plus|moins)", txt(b), re.I)
                    rr = res_of(m.group(1)) if m else None
                    if rr and l is not None:
                        s = "o" if m.group(2).lower() == "plus" else "u"
                        o.append(O(f"{rr}_{s}{_kl(l)}", f"{ {'1': d, 'N': 'Nul', '2': e}[rr] } et {'plus' if s == 'o' else 'moins'}", b[1]))
                mk("r_tot", _fl(l) if l else "", None, o, extra={"line": l})
            elif pt == 38:
                o = []
                for b in B:
                    m = re.match(r"(.+?) / (Oui|Non)$", txt(b))
                    rr = res_of(m.group(1)) if m else None
                    if rr:
                        o.append(O(f"{rr}_{'btts' if m.group(2) == 'Oui' else 'nbtts'}",
                                   f"{ {'1': d, 'N': 'Nul', '2': e}[rr] } · {'les 2 marquent' if m.group(2) == 'Oui' else 'une ne marque pas'}", b[1]))
                mk("r_btts", "", None, o)
            elif pt == 78:
                o = []
                for b in B:
                    m = re.match(r"(1 / Nul|1 / 2|Nul / 2) et (Oui|Non)$", txt(b))
                    if m:
                        dc = {"1 / Nul": "1N", "1 / 2": "12", "Nul / 2": "N2"}[m.group(1)]
                        nm = {"1N": f"{d} ou nul", "12": "Pas de nul", "N2": f"Nul ou {e}"}[dc]
                        o.append(O(f"{dc}_{'btts' if m.group(2) == 'Oui' else 'nbtts'}",
                                   f"{nm} · {'les 2 marquent' if m.group(2) == 'Oui' else 'une ne marque pas'}", b[1]))
                mk("dc_btts", "", None, o)
            elif pt == 152:
                l = _num(hand)
                o = []
                for b in B:
                    m = re.match(r"(Equipe1/N|Equipe1/Equipe2|Nul/Equipe2) et ([+-])", txt(b))
                    if m and l is not None:
                        dc = {"Equipe1/N": "1N", "Equipe1/Equipe2": "12", "Nul/Equipe2": "N2"}[m.group(1)]
                        nm = {"1N": f"{d} ou nul", "12": "Pas de nul", "N2": f"Nul ou {e}"}[dc]
                        s = "o" if m.group(2) == "+" else "u"
                        o.append(O(f"{dc}_{s}{_kl(l)}", f"{nm} · {'plus' if s == 'o' else 'moins'}", b[1]))
                mk("dc_tot", _fl(l) if l else "", None, o, extra={"line": l})
            elif pt == 87:
                o = []
                for b in B:
                    m = re.match(r"(Oui|Non) et (Plus|Moins) de (\d+[.,]\d)", txt(b))
                    if m:
                        l = float(m.group(3).replace(",", "."))
                        o.append(O(f"{'btts' if m.group(1) == 'Oui' else 'nbtts'}_{'o' if m.group(2) == 'Plus' else 'u'}{_kl(l)}",
                                   f"{'Les 2 marquent' if m.group(1) == 'Oui' else 'Une ne marque pas'} · {m.group(2).lower()} de {_fl(l)}", b[1]))
                mk("b_tot", "", None, o)
            elif pt == 91:
                who = side(lib.replace(" gagne sans prendre de but", ""))
                if who:
                    kk = "dom" if who == "d" else "ext"
                    mk(f"wcs_{who}", "", None, [O(f"wcs_{kk}_{'oui' if txt(b) == 'Oui' else 'non'}", txt(b), b[1]) for b in B if txt(b) in ("Oui", "Non")])
            elif pt == 89:
                mp = {"Pas de but": ("qm_none", "Aucun but")}
                o = []
                for b in B:
                    t = txt(b)
                    if t == "Pas de but":
                        o.append(O("qm_none", "Aucun but", b[1]))
                    elif t == "Les 2 équipes marquent":
                        o.append(O("qm_both", "Les deux marquent", b[1]))
                    elif t.endswith(" seulement"):
                        s = side(t[:-len(" seulement")])
                        if s:
                            o.append(O("qm_dom" if s == "d" else "qm_ext", f"{d if s == 'd' else e} seul", b[1]))
                mk("qm", "", None, o)
            elif pt == 263:
                o = []
                for b in B:
                    m = re.match(r"(\d+)-(\d+)$", txt(b))
                    if m:
                        o.append(O(f"tr_{m.group(1)}_{m.group(2)}", f"{m.group(1)} à {m.group(2)} buts", b[1]))
                    elif re.match(r"(\d+) et plus", txt(b)):
                        n = re.match(r"(\d+)", txt(b)).group(1)
                        o.append(O(f"tr_{n}_p", f"{n} buts ou plus", b[1]))
                mk("tr", "", None, o)
            elif pt == 63:
                who = side(lib.replace("Nombre de buts", "").strip())
                if who:
                    kk = "dom" if who == "d" else "ext"
                    o = []
                    for b in B:
                        m = re.match(r"Exactement (\d)$", txt(b))
                        if m:
                            o.append(O(f"{kk}_x{m.group(1)}", f"{m.group(1)} but{'s' if m.group(1) != '1' else ''}", b[1]))
                        else:
                            m = re.match(r"(\d) et Plus", txt(b))
                            if m:
                                o.append(O(f"{kk}_x{m.group(1)}p", f"{m.group(1)} buts ou plus", b[1]))
                    mk(f"x_{who}", "", None, o)
            elif pt == 4:
                o, seen = [], []
                for b in B:
                    m = re.match(r"(\d+) - (\d+)$", txt(b))
                    if m:
                        x, y = int(m.group(1)), int(m.group(2))
                        seen.append(x * 100 + y)
                        o.append(O(f"sc_{x}_{y}", f"{x}-{y}", b[1]))
                for b in B:
                    if txt(b) == "Autres":
                        codes = list(seen)
                        o.append({"k": "sc_autres", "s": "Autres scores", "cote": _cote(b[1]),
                                  "f": lambda h, a, codes=codes: np.logical_not(np.isin(h * 100 + a, codes))})
                mk("score", "", None, o)
            elif pt == 84:
                o, allsc = [], []
                for b in B:
                    for x, y in re.findall(r"(\d):(\d)", txt(b)):
                        allsc.append(int(x) * 100 + int(y))
                for b in B:
                    t = txt(b)
                    sc = [int(x) * 100 + int(y) for x, y in re.findall(r"(\d):(\d)", t)]
                    if sc:
                        o.append({"k": f"scm_{b[2]}", "s": t.replace(":", "-").replace(" ou ", " · ").replace(", ", " · "),
                                  "cote": _cote(b[1]), "f": lambda h, a, sc=sc: np.isin(h * 100 + a, sc)})
                    elif t.startswith("E1 gagne"):
                        o.append({"k": f"scm_{b[2]}", "s": f"{d} gagne, autre score", "cote": _cote(b[1]),
                                  "f": lambda h, a, allsc=allsc: (h > a) & np.logical_not(np.isin(h * 100 + a, allsc))})
                    elif t.startswith("E2 gagne"):
                        o.append({"k": f"scm_{b[2]}", "s": f"{e} gagne, autre score", "cote": _cote(b[1]),
                                  "f": lambda h, a, allsc=allsc: (h < a) & np.logical_not(np.isin(h * 100 + a, allsc))})
                    elif t == "Match nul":
                        o.append({"k": f"scm_{b[2]}", "s": "Match nul", "cote": _cote(b[1]), "f": lambda h, a: h == a})
                mk("scm", "", None, o)
            # ---- mi-temps : règles sur (buts 1re MT dom, ext, buts 2e MT dom, ext)
            elif pt == 2:
                o = [{"k": f"mt_{x}", "s": s, "cote": _cote(by[p][1]), "kind": "ht",
                      "f": {"1": lambda a1, b1, a2, b2: a1 > b1, "N": lambda a1, b1, a2, b2: a1 == b1,
                            "2": lambda a1, b1, a2, b2: a1 < b1}[x]}
                     for p, x, s in ((1, "1", d), (2, "N", "Nul"), (3, "2", e)) if p in by]
                mk("mt_res", "", il, o, kind="ht")
            elif pt in (17, 54):
                l = _num(hand)
                if l is None:
                    continue
                pre = "mt" if pt == 17 else "h2"
                o = []
                for b in B:
                    s = "o" if txt(b).startswith("Plus") else "u" if txt(b).startswith("Moins") else None
                    if s:
                        f = (lambda a1, b1, a2, b2, s=s, l=l: ((a1 + b1) > l) if s == "o" else ((a1 + b1) < l)) if pt == 17 else \
                            (lambda a1, b1, a2, b2, s=s, l=l: ((a2 + b2) > l) if s == "o" else ((a2 + b2) < l))
                        o.append({"k": f"{pre}_{s}{_kl(l)}", "s": f"{'Plus' if s == 'o' else 'Moins'} de {_fl(l)}",
                                  "cote": _cote(b[1]), "f": f, "kind": "ht"})
                mk(f"{pre}_tot", _fl(l), None, o, kind="ht", extra={"line": l})
            elif pt == 46:
                m3 = {"1ère mi-temps": ("1re mi-temps", lambda a1, b1, a2, b2: (a1 + b1) > (a2 + b2)),
                      "2nde mi-temps": ("2e mi-temps", lambda a1, b1, a2, b2: (a1 + b1) < (a2 + b2)),
                      "Egalité": ("Égalité", lambda a1, b1, a2, b2: (a1 + b1) == (a2 + b2))}
                o = [{"k": f"mtb_{i}", "s": m3[txt(b)][0], "cote": _cote(b[1]), "f": m3[txt(b)][1], "kind": "ht"}
                     for i, b in enumerate(B) if txt(b) in m3]
                mk("mt_best", "", None, o, kind="ht")
            elif pt == 5:
                o = []
                for b in B:
                    m = re.match(r"([1N2])/([1N2])$", txt(b))
                    if m:
                        x, y = m.groups()
                        def f(a1, b1, a2, b2, x=x, y=y):
                            ht = np.where(a1 > b1, 1, np.where(a1 == b1, 0, 2))
                            ft = np.where(a1 + a2 > b1 + b2, 1, np.where(a1 + a2 == b1 + b2, 0, 2))
                            code = {"1": 1, "N": 0, "2": 2}
                            return (ht == code[x]) & (ft == code[y])
                        nm = lambda z: {"1": d, "N": "Nul", "2": e}[z]
                        o.append({"k": f"htft_{x}{y}", "s": f"{nm(x)} / {nm(y)}", "cote": _cote(b[1]), "f": f, "kind": "ht"})
                mk("htft", "", None, o, kind="ht")
        except (KeyError, IndexError, ValueError, TypeError):
            continue
    return out


class Ctx:
    """Grilles de probabilités d'un match : score final (Dixon-Coles) et buts par mi-temps (Poisson)."""

    def __init__(self, lh, la, rho, share):
        g = models.score_matrix(lh, la, rho, 10)
        self.g = g / g.sum()
        self.ii, self.jj = np.indices(self.g.shape)
        x = np.arange(9)
        sh = float(share)
        H = np.einsum("a,b,c,d->abcd", poisson.pmf(x, lh * sh), poisson.pmf(x, la * sh),
                      poisson.pmf(x, lh * (1 - sh)), poisson.pmf(x, la * (1 - sh)))
        self.H = H / H.sum()
        self.q = np.indices(self.H.shape)

    def p(self, o):
        """(proba de gagner, proba de remboursement) d'une issue."""
        if o.get("kind") == "ht":
            r = np.asarray(o["f"](*self.q), dtype=bool)
            return float(self.H[r].sum()), 0.0
        if o["k"] in ("dnb1", "dnb2"):
            s = 1 if o["k"] == "dnb1" else -1
            return float(self.g[(self.ii - self.jj) * s > 0].sum()), float(self.g[self.ii == self.jj].sum())
        r = np.asarray(o["f"](self.ii, self.jj), dtype=bool)
        return float(self.g[r].sum()), 0.0


def evaluate(markets, ctx, names):
    """Ajoute à chaque issue la probabilité du modèle (p), la probabilité du bookmaker sans marge (q)
    et la valeur (ev = gain moyen par euro misé si le modèle a raison). Regroupe les lignes par famille."""
    d, e = names
    fams = {}
    for mkt in markets:
        P = [ctx.p(o) for o in mkt["o"]]
        ssum = sum(p for p, _ in P)
        S = round(ssum)
        inv = sum(1 / o["cote"] for o in mkt["o"])
        exact = abs(ssum - S) < 0.03 and S >= 1 and not any(r for _, r in P)
        for o, (p, r) in zip(mkt["o"], P):
            o["p"] = round(p, 4)
            o["ev"] = round(p * o["cote"] + r - 1, 4)
            o["q"] = round(1 / o["cote"] / inv * S, 4) if exact and mkt["fam"] in EXACT_SUM else None
            if r:
                o["r"] = round(r, 4)
        mkt["marge"] = round(inv / S - 1, 4) if exact else None
        fams.setdefault(mkt["fam"], []).append(mkt)
    groups = []
    for fam, L in fams.items():
        cat, title, order = FAM[fam]
        if fam in ("tot", "tot_d", "tot_e", "r_tot", "dc_tot", "mt_tot", "h2_tot"):
            L.sort(key=lambda m: m.get("line") or 0)
        if fam == "hcp":
            L.sort(key=lambda m: max(1 / o["cote"] for o in m["o"]))  # le plus équilibré d'abord
        groups.append({"g": CAT.index(cat), "o": order, "t": title.replace("{d}", d).replace("{e}", e), "fam": fam,
                       "ht": 1 if L[0]["kind"] == "ht" else 0,
                       "rows": [{"l": m["row"], "n": m["n"], "mg": m["marge"],
                                 "o": [[x["k"], x["s"], round(x["cote"], 2), x["p"], x["q"], x["ev"]] + ([x["r"]] if "r" in x else [])
                                       for x in m["o"]]} for m in L]})
        for g in groups[-1:]:  # on retire les issues quasi impossibles : cote énorme et probabilité infime
            for r in g["rows"]:
                r["o"] = [o for o in r["o"] if not (o[2] > 200 and o[3] < 0.002)]
            g["rows"] = [r for r in g["rows"] if r["o"]]
        if not groups[-1]["rows"]:
            groups.pop()
    groups.sort(key=lambda g: g["o"])
    return groups
