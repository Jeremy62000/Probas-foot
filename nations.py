"""Sélections nationales : Elo (méthode World Football Elo) + modèle de buts Poisson."""
from datetime import timedelta

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from config import NATIONS_HOME_ADV, NATIONS_ACTIVE_YEARS, UPCOMING_DAYS
from models import score_matrix, markets, fit_rho

# Nom anglais (source) -> (nom français, code pays pour le drapeau)
FR = {
    "France": ("France", "FR"), "Spain": ("Espagne", "ES"), "Germany": ("Allemagne", "DE"),
    "England": ("Angleterre", "GB-ENG"), "Scotland": ("Écosse", "GB-SCT"), "Wales": ("Pays de Galles", "GB-WLS"),
    "Northern Ireland": ("Irlande du Nord", "GB"), "Republic of Ireland": ("Irlande", "IE"),
    "Italy": ("Italie", "IT"), "Portugal": ("Portugal", "PT"), "Netherlands": ("Pays-Bas", "NL"),
    "Belgium": ("Belgique", "BE"), "Croatia": ("Croatie", "HR"), "Switzerland": ("Suisse", "CH"),
    "Austria": ("Autriche", "AT"), "Denmark": ("Danemark", "DK"), "Sweden": ("Suède", "SE"),
    "Norway": ("Norvège", "NO"), "Finland": ("Finlande", "FI"), "Iceland": ("Islande", "IS"),
    "Poland": ("Pologne", "PL"), "Czech Republic": ("Tchéquie", "CZ"), "Slovakia": ("Slovaquie", "SK"),
    "Hungary": ("Hongrie", "HU"), "Romania": ("Roumanie", "RO"), "Bulgaria": ("Bulgarie", "BG"),
    "Serbia": ("Serbie", "RS"), "Slovenia": ("Slovénie", "SI"), "Bosnia and Herzegovina": ("Bosnie", "BA"),
    "Montenegro": ("Monténégro", "ME"), "North Macedonia": ("Macédoine du Nord", "MK"),
    "Albania": ("Albanie", "AL"), "Kosovo": ("Kosovo", "XK"), "Greece": ("Grèce", "GR"),
    "Turkey": ("Turquie", "TR"), "Ukraine": ("Ukraine", "UA"), "Russia": ("Russie", "RU"),
    "Belarus": ("Biélorussie", "BY"), "Georgia": ("Géorgie", "GE"), "Armenia": ("Arménie", "AM"),
    "Azerbaijan": ("Azerbaïdjan", "AZ"), "Israel": ("Israël", "IL"), "Cyprus": ("Chypre", "CY"),
    "Luxembourg": ("Luxembourg", "LU"), "Estonia": ("Estonie", "EE"), "Latvia": ("Lettonie", "LV"),
    "Lithuania": ("Lituanie", "LT"), "Moldova": ("Moldavie", "MD"), "Kazakhstan": ("Kazakhstan", "KZ"),
    "Faroe Islands": ("Îles Féroé", "FO"), "Malta": ("Malte", "MT"), "Andorra": ("Andorre", "AD"),
    "San Marino": ("Saint-Marin", "SM"), "Liechtenstein": ("Liechtenstein", "LI"), "Gibraltar": ("Gibraltar", "GI"),
    "Brazil": ("Brésil", "BR"), "Argentina": ("Argentine", "AR"), "Uruguay": ("Uruguay", "UY"),
    "Colombia": ("Colombie", "CO"), "Ecuador": ("Équateur", "EC"), "Peru": ("Pérou", "PE"),
    "Chile": ("Chili", "CL"), "Paraguay": ("Paraguay", "PY"), "Venezuela": ("Venezuela", "VE"),
    "Bolivia": ("Bolivie", "BO"), "Mexico": ("Mexique", "MX"), "United States": ("États-Unis", "US"),
    "Canada": ("Canada", "CA"), "Costa Rica": ("Costa Rica", "CR"), "Panama": ("Panama", "PA"),
    "Jamaica": ("Jamaïque", "JM"), "Honduras": ("Honduras", "HN"), "El Salvador": ("Salvador", "SV"),
    "Guatemala": ("Guatemala", "GT"), "Haiti": ("Haïti", "HT"), "Curaçao": ("Curaçao", "CW"),
    "Trinidad and Tobago": ("Trinité-et-Tobago", "TT"), "Suriname": ("Suriname", "SR"),
    "Morocco": ("Maroc", "MA"), "Algeria": ("Algérie", "DZ"), "Tunisia": ("Tunisie", "TN"),
    "Egypt": ("Égypte", "EG"), "Senegal": ("Sénégal", "SN"), "Ivory Coast": ("Côte d'Ivoire", "CI"),
    "Nigeria": ("Nigeria", "NG"), "Cameroon": ("Cameroun", "CM"), "Ghana": ("Ghana", "GH"),
    "Mali": ("Mali", "ML"), "Burkina Faso": ("Burkina Faso", "BF"), "South Africa": ("Afrique du Sud", "ZA"),
    "DR Congo": ("RD Congo", "CD"), "Congo": ("Congo", "CG"), "Guinea": ("Guinée", "GN"),
    "Gabon": ("Gabon", "GA"), "Cape Verde": ("Cap-Vert", "CV"), "Benin": ("Bénin", "BJ"),
    "Togo": ("Togo", "TG"), "Zambia": ("Zambie", "ZM"), "Angola": ("Angola", "AO"),
    "Equatorial Guinea": ("Guinée équatoriale", "GQ"), "Mauritania": ("Mauritanie", "MR"),
    "Madagascar": ("Madagascar", "MG"), "Comoros": ("Comores", "KM"), "Libya": ("Libye", "LY"),
    "Kenya": ("Kenya", "KE"), "Uganda": ("Ouganda", "UG"), "Tanzania": ("Tanzanie", "TZ"),
    "Japan": ("Japon", "JP"), "South Korea": ("Corée du Sud", "KR"), "Australia": ("Australie", "AU"),
    "Iran": ("Iran", "IR"), "Saudi Arabia": ("Arabie saoudite", "SA"), "Qatar": ("Qatar", "QA"),
    "Iraq": ("Irak", "IQ"), "United Arab Emirates": ("Émirats arabes unis", "AE"), "Jordan": ("Jordanie", "JO"),
    "Uzbekistan": ("Ouzbékistan", "UZ"), "China PR": ("Chine", "CN"), "Oman": ("Oman", "OM"),
    "Bahrain": ("Bahreïn", "BH"), "Syria": ("Syrie", "SY"), "Palestine": ("Palestine", "PS"),
    "Lebanon": ("Liban", "LB"), "Thailand": ("Thaïlande", "TH"), "Vietnam": ("Viêt Nam", "VN"),
    "Indonesia": ("Indonésie", "ID"), "India": ("Inde", "IN"), "Kuwait": ("Koweït", "KW"),
    "North Korea": ("Corée du Nord", "KP"), "New Zealand": ("Nouvelle-Zélande", "NZ"),
}


def k_factor(tournament: str) -> float:
    t = tournament.lower()
    if t == "fifa world cup":
        return 60
    if "qualification" in t:
        return 40
    if t in ("uefa euro", "copa américa", "african cup of nations", "afc asian cup", "gold cup",
             "confederations cup", "concacaf championship", "oceania nations cup"):
        return 50
    if "nations league" in t:
        return 40
    if t == "friendly":
        return 20
    return 30


def compute_elo(df: pd.DataFrame):
    """Elo chronologique ; renvoie les Elo actuels et l'Elo avant chaque match."""
    elo, pre_h, pre_a = {}, [], []
    played = df.dropna(subset=["home_score", "away_score"]).sort_values("date")
    for r in played.itertuples():
        eh, ea = elo.get(r.home_team, 1500.0), elo.get(r.away_team, 1500.0)
        pre_h.append(eh); pre_a.append(ea)
        dr = eh - ea + (0 if r.neutral else NATIONS_HOME_ADV)
        we = 1 / (10 ** (-dr / 400) + 1)
        gd = abs(r.home_score - r.away_score)
        g = 1 if gd <= 1 else (1.5 if gd == 2 else 1.75 + (gd - 3) / 8)
        w = 1.0 if r.home_score > r.away_score else (0.5 if r.home_score == r.away_score else 0.0)
        delta = k_factor(r.tournament) * g * (w - we)
        elo[r.home_team] = eh + delta
        elo[r.away_team] = ea - delta
    played = played.assign(elo_h=pre_h, elo_a=pre_a)
    return elo, played


def fit_goal_model(m: pd.DataFrame):
    """log λ = a + b · (écart Elo / 400), écart incluant l'avantage du terrain."""
    adv = (m.elo_h - m.elo_a + np.where(m.neutral, 0, NATIONS_HOME_ADV)).values / 400
    x = np.r_[adv, -adv]
    y = np.r_[m.home_score.values, m.away_score.values].astype(float)

    def f(p):
        ll = p[0] + p[1] * x
        lam = np.exp(ll)
        return np.sum(lam - y * ll), np.array([np.sum(lam - y), np.sum((lam - y) * x)])

    a, b = minimize(f, [0.2, 0.5], jac=True, method="L-BFGS-B").x
    lh = np.exp(a + b * adv); la = np.exp(a - b * adv)
    rho = fit_rho(lh, la, m.home_score.values, m.away_score.values, np.ones(len(m)))
    return {"a": float(a), "b": float(b), "rho": float(rho), "dom": NATIONS_HOME_ADV}


def predict(gm, elo_h, elo_a, neutral):
    adv = (elo_h - elo_a + (0 if neutral else gm["dom"])) / 400
    lh, la = np.exp(gm["a"] + gm["b"] * adv), np.exp(gm["a"] - gm["b"] * adv)
    return float(lh), float(la), markets(score_matrix(lh, la, gm["rho"]))


def _label(name):
    fr, code = FR.get(name, (name, ""))
    return fr, code


def build(df: pd.DataFrame, today):
    today = pd.Timestamp(today)
    elo, played = compute_elo(df)
    # modèle de buts ajusté AVANT la fenêtre de test (validation honnête)
    split = today - timedelta(days=730)
    train = played[(played.date >= "2010-01-01") & (played.date < split)]
    gm = fit_goal_model(train)

    # backtest : 2 dernières années, Elo d'avant-match + modèle figé
    recs = []
    for r in played[played.date >= split].itertuples():
        _, _, mk = predict(gm, r.elo_h, r.elo_a, r.neutral)
        recs.append({"comp": "NAT", "date": r.date.strftime("%Y-%m-%d"), "tournoi": r.tournament,
                     "dom": _label(r.home_team)[0], "ext": _label(r.away_team)[0],
                     "code_dom": _label(r.home_team)[1], "code_ext": _label(r.away_team)[1],
                     "elo_dom": round(r.elo_h), "elo_ext": round(r.elo_a),
                     "hg": int(r.home_score), "ag": int(r.away_score), "p": mk,
                     "m1": None, "m2": None, "cotes": [None] * 5})
    # modèle final ajusté sur tout l'historique récent
    gm = fit_goal_model(played[played.date >= "2010-01-01"])

    active_since = today - timedelta(days=365 * NATIONS_ACTIVE_YEARS)
    recent = played[played.date >= active_since]
    active = set(recent.home_team) | set(recent.away_team)
    year_ago = today - timedelta(days=365)
    old = {}
    for r in played[played.date < year_ago].itertuples():
        old[r.home_team] = r.elo_h; old[r.away_team] = r.elo_a
    ranking = []
    for t in sorted(active, key=lambda t: -elo[t]):
        fr, code = _label(t)
        ranking.append({"equipe": t, "nom": fr, "code": code, "elo": round(elo[t]),
                        "evol": round(elo[t] - old.get(t, elo[t]))})
    for i, r in enumerate(ranking):
        r["rang"] = i + 1

    # matchs à venir (scores vides dans la source)
    fut = df[df.home_score.isna() & (df.date >= today) &
             (df.date <= today + timedelta(days=max(UPCOMING_DAYS, 30)))]
    two = played[played.date >= today - timedelta(days=730)]
    n_recent = pd.concat([two.home_team, two.away_team]).value_counts().to_dict()
    upcoming = []
    for r in fut.itertuples():
        eh, ea = elo.get(r.home_team, 1500), elo.get(r.away_team, 1500)
        lh, la, mk = predict(gm, eh, ea, r.neutral)
        upcoming.append({"id": f"NAT-{r.date:%Y%m%d}-{r.home_team}-{r.away_team}".replace(" ", "_"),
                         "comp": "NAT", "tournoi": r.tournament, "date": r.date.strftime("%Y-%m-%d"),
                         "heure": "", "dom": _label(r.home_team)[0], "ext": _label(r.away_team)[0],
                         "code_dom": _label(r.home_team)[1], "code_ext": _label(r.away_team)[1],
                         "neutre": bool(r.neutral), "lh": round(lh, 2), "la": round(la, 2), "p": mk,
                         "elo_dom": round(eh), "elo_ext": round(ea), "marche": {}, "cotes": {},
                         "qualite": "moyenne" if min(n_recent.get(r.home_team, 0),
                                                     n_recent.get(r.away_team, 0)) >= 6 else "limitee"})

    # derniers résultats des 60 meilleures sélections, avec le pronostic d'avant-match
    top = {r["equipe"] for r in ranking[:60]}
    last = played[(played.home_team.isin(top) | played.away_team.isin(top))].tail(30).iloc[::-1]
    results = []
    for r in last.itertuples():
        _, _, mk = predict(gm, r.elo_h, r.elo_a, r.neutral)
        results.append({"date": r.date.strftime("%Y-%m-%d"), "tournoi": r.tournament,
                        "dom": _label(r.home_team)[0], "ext": _label(r.away_team)[0],
                        "code_dom": _label(r.home_team)[1], "code_ext": _label(r.away_team)[1],
                        "score": f"{int(r.home_score)}-{int(r.away_score)}",
                        "p1": mk["1"], "pN": mk["N"], "p2": mk["2"]})
    return {"classement": ranking, "a_venir": upcoming, "resultats": results, "modele": gm}, recs
