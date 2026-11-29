"""Contexte d'un match en clair : séries en cours, bilan à domicile / à l'extérieur, confrontations.

Ces informations sont affichées sur le site. Elles n'entrent pas dans le calcul des probabilités :
la validation sur la saison 2025-26 montre qu'elles n'améliorent pas les prévisions
(la force de long terme et l'avantage du terrain propre à chaque équipe, eux, sont intégrés).
"""
import pandas as pd


def _results(df: pd.DataFrame, team: str, before, venue=None):
    """Résultats de `team` du plus récent au plus ancien : liste de (res, buts pour, buts contre, ligne)."""
    d = df[df.date < before]
    if venue == "dom":
        d = d[d.home == team]
    elif venue == "ext":
        d = d[d.away == team]
    else:
        d = d[(d.home == team) | (d.away == team)]
    out = []
    for r in d.sort_values("date", ascending=False).itertuples():
        home = r.home == team
        gf, ga = (int(r.hg), int(r.ag)) if home else (int(r.ag), int(r.hg))
        out.append(("V" if gf > ga else "N" if gf == ga else "D", gf, ga, r))
    return out


def _run(res, ok):
    n = 0
    for x in res:
        if not ok(x):
            break
        n += 1
    return n


def streaks(res):
    return {
        "victoires": _run(res, lambda x: x[0] == "V"),
        "defaites": _run(res, lambda x: x[0] == "D"),
        "invaincu": _run(res, lambda x: x[0] != "D"),
        "sans_victoire": _run(res, lambda x: x[0] != "V"),
        "marque": _run(res, lambda x: x[1] > 0),
        "sans_encaisser": _run(res, lambda x: x[2] == 0),
    }


def record(res):
    return {"j": len(res), "v": sum(x[0] == "V" for x in res), "n": sum(x[0] == "N" for x in res),
            "d": sum(x[0] == "D" for x in res), "bp": sum(x[1] for x in res), "bc": sum(x[2] for x in res)}


def _streak_sentence(team, s, where=""):
    """La série la plus marquante d'une équipe, en une phrase (ou None)."""
    lieu = f" {where}" if where else ""
    if s["victoires"] >= 3:
        return f"{team} a gagné ses {s['victoires']} derniers matchs{lieu}"
    if s["defaites"] >= 3:
        return f"{team} a perdu ses {s['defaites']} derniers matchs{lieu}"
    if s["invaincu"] >= 5:
        return f"{team} est invaincu depuis {s['invaincu']} matchs{lieu}"
    if s["sans_victoire"] >= 4:
        return f"{team} n'a plus gagné depuis {s['sans_victoire']} matchs{lieu}"
    if s["sans_encaisser"] >= 3:
        return f"{team} n'a pas encaissé de but depuis {s['sans_encaisser']} matchs{lieu}"
    if s["marque"] >= 8:
        return f"{team} a marqué lors de ses {s['marque']} derniers matchs{lieu}"
    return None


def build(df: pd.DataFrame, h: str, a: str, before, season_start=None):
    """Contexte complet d'un match `h` (domicile) contre `a` (extérieur)."""
    all_h, all_a = _results(df, h, before), _results(df, a, before)
    dom_h, ext_a = _results(df, h, before, "dom"), _results(df, a, before, "ext")
    if season_start is not None:
        dom_h_s = [x for x in dom_h if x[3].date >= season_start]
        ext_a_s = [x for x in ext_a if x[3].date >= season_start]
    else:
        dom_h_s, ext_a_s = dom_h[:10], ext_a[:10]

    # confrontations directes (toutes compétitions présentes dans les données)
    d = df[(df.date < before) & (((df.home == h) & (df.away == a)) | ((df.home == a) & (df.away == h)))]
    d = d.sort_values("date", ascending=False).head(6)
    h2h = [{"date": r.date.strftime("%d/%m/%Y"), "dom": r.home, "ext": r.away,
            "score": f"{int(r.hg)}-{int(r.ag)}"} for r in d.itertuples()]
    wh = sum((x["dom"] == h and int(x["score"].split("-")[0]) > int(x["score"].split("-")[1])) or
             (x["ext"] == h and int(x["score"].split("-")[1]) > int(x["score"].split("-")[0])) for x in h2h)
    wa = sum((x["dom"] == a and int(x["score"].split("-")[0]) > int(x["score"].split("-")[1])) or
             (x["ext"] == a and int(x["score"].split("-")[1]) > int(x["score"].split("-")[0])) for x in h2h)
    nul = len(h2h) - wh - wa

    s_all_h, s_all_a = streaks(all_h), streaks(all_a)
    s_dom_h, s_ext_a = streaks(dom_h), streaks(ext_a)
    faits = []
    # une seule série par équipe : celle du lieu du match en priorité, sinon toutes rencontres
    rec_h, rec_a = record(dom_h_s), record(ext_a_s)

    def bilan(team, rec, lieu):
        if rec["j"] < 5:
            return None
        if rec["v"] / rec["j"] >= 0.7:
            return f"{team} a gagné {rec['v']} de ses {rec['j']} matchs {lieu} cette saison"
        if rec["d"] / rec["j"] >= 0.6:
            return f"{team} a perdu {rec['d']} de ses {rec['j']} matchs {lieu} cette saison"
        if rec["v"] / rec["j"] <= 0.15:
            return f"{team} n'a gagné que {rec['v']} de ses {rec['j']} matchs {lieu} cette saison"
        return None

    for sent in (_streak_sentence(h, s_dom_h, "à domicile") or bilan(h, rec_h, "à domicile") or _streak_sentence(h, s_all_h),
                 _streak_sentence(a, s_ext_a, "à l'extérieur") or bilan(a, rec_a, "à l'extérieur") or _streak_sentence(a, s_all_a)):
        if sent:
            faits.append(sent)
    if len(h2h) >= 3:
        if wh >= len(h2h) - 1 and wh >= 3:
            faits.append(f"{h} a gagné {wh} des {len(h2h)} dernières confrontations")
        elif wa >= len(h2h) - 1 and wa >= 3:
            faits.append(f"{a} a gagné {wa} des {len(h2h)} dernières confrontations")
        elif nul >= 3:
            faits.append(f"{nul} matchs nuls lors des {len(h2h)} dernières confrontations")
    return {
        "faits": faits[:4],
        "dom": {"forme": [x[0] for x in all_h[:5]][::-1], "domicile": record(dom_h_s), "series": s_dom_h},
        "ext": {"forme": [x[0] for x in all_a[:5]][::-1], "exterieur": record(ext_a_s), "series": s_ext_a},
        "h2h": {"matchs": h2h, "v_dom": wh, "n": nul, "v_ext": wa},
    }
