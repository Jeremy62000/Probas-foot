# Probas Foot

Site d'analyse de matchs : probabilités de chaque pari, calculées uniquement avec des données
et des simulations (aucune IA). Couverture : Premier League, LaLiga, Serie A, Bundesliga, Ligue 1
et sélections nationales. Coût : 0 €, sans clé API.

## Nouveautés

- **Coupes d'Europe** (Ligue des champions, Ligue Europa, Ligue Conférence) : calendrier ESPN + classement Elo
  commun à 587 clubs européens (championnats nationaux + matchs européens sur 3 saisons). Les matchs
  apparaissent dès qu'ils sont à moins de 10 jours.
- **Avantage du terrain propre à chaque équipe** et mémoire plus longue (365 jours) : retenus parce qu'ils
  améliorent les prévisions sur la saison 2025-26 (log loss 0,9996 → 0,9967 sur 1 752 matchs).
- **Séries, bilans domicile/extérieur, confrontations** : affichés sur chaque match, mais pas utilisés dans le
  calcul. Testés sur 2025-26, ils dégradaient les prévisions (forme sur 5 matchs : 1,0024 ; confrontations : 1,0004).
- **Site simplifié** : chaque match est résumé en phrases (favori, buts attendus, pari le plus probable).

## Mise en ligne (10 minutes, une seule fois, depuis un ordinateur)

1. Crée un compte sur github.com, puis **New repository** : nom `probas-foot`, **Public**, coche « Add a README ».
2. Dézippe le projet sur ton ordinateur. Dans le dépôt : **Add file → Upload files**, glisse le **contenu** du dossier `foot-proba` (les dossiers `pipeline`, `site`, `.github`, et les fichiers), puis **Commit changes**.
   Le dossier `.github` est caché sur Mac/Windows : s'il n'est pas envoyé, fais **Add file → Create new file**, tape `.github/workflows/update.yml` comme nom, colle le contenu du fichier, puis **Commit**.
3. **Settings → Actions → General → Workflow permissions** : choisis **Read and write permissions**, **Save**.
4. **Settings → Pages → Build and deployment → Source : GitHub Actions**.
5. Onglet **Actions** → « Mise à jour des probabilités » → **Run workflow**. Ça dure 3 à 6 minutes.
6. Le site est en ligne sur `https://<ton-pseudo>.github.io/probas-foot/`.

Ensuite tout est automatique : calcul chaque nuit et chaque midi, données et logos enregistrés dans le dépôt.
Si une exécution échoue, ouvre-la dans l'onglet Actions : le message d'erreur est en clair.

## Logos

Les écussons des 96 clubs viennent du dépôt public `luukhopman/football-logos` (PNG, saison en cours).
Ils sont téléchargés une seule fois dans `site/logos/` par `pipeline/logos.py`. Si un logo manque,
le site affiche un rond aux couleurs du club avec ses initiales.
Les écussons sont des marques des clubs : usage personnel sans souci, mais à remplacer par les initiales
si le site devient commercial (supprimer le dossier `site/logos/` suffit).

## Lancer en local

```bash
pip install -r requirements.txt
python pipeline/build.py          # ~1 min, écrit site/data.json
cd site && python -m http.server  # puis ouvre http://localhost:8000
```
`--no-backtest` accélère le calcul en sautant la validation.

## D'où viennent les données

| Donnée | Source | Remarque |
|---|---|---|
| Résultats, tirs, cotes d'ouverture et de clôture | football-data.co.uk | source principale, mise à jour chaque semaine |
| Matchs à venir + cotes | football-data.co.uk/fixtures.csv | publié en début de semaine et le vendredi |
| xG par match | Understat | facultatif ; sans lui, le modèle utilise les buts |
| Calendrier complet | openfootball (GitHub) | secours si football-data est indisponible |
| Matchs internationaux depuis 1872 | martj42/international_results (GitHub) | |

Chaque source est interrogée au maximum deux fois par jour et mise en cache : pas de quota atteint.
Si une source tombe en panne, la dernière version connue est réutilisée.

## Les modèles

**Clubs : Poisson / Dixon-Coles.** Chaque équipe a une force d'attaque et une force de défense,
ajustées sur 3 saisons. Les matchs récents pèsent plus (poids divisé par 2 tous les 180 jours).
La cible mélange 60 % xG et 40 % buts réels. Les promus partent avec un handicap a priori.
Le modèle donne les buts attendus de chaque équipe, puis la grille de tous les scores (0-0 à 10-10).
Tous les paris en découlent : 1N2, double chance, plus/moins de buts, les deux équipes marquent,
score exact, etc.

**Fin de saison : Monte-Carlo.** Les matchs restants sont simulés 20 000 fois pour obtenir
les points attendus et les chances de titre, de top 4 et de relégation.

**Nations : Elo + Poisson.** Classement Elo (méthode World Football Elo : coefficient selon
la compétition, écart de buts, avantage du terrain). L'écart d'Elo est converti en buts attendus
par une régression de Poisson.

**Cotes.** Les cotes sont converties en probabilités, sans la marge du bookmaker. L'« écart »
compare la probabilité du modèle à la meilleure cote : probabilité × cote − 1.

## Onglet Fiabilité

Chaque semaine passée est prédite **sans connaître la suite** (validation semaine par semaine).
On mesure :
- la **calibration** : quand le modèle annonce 70 %, est-ce que ça passe vraiment 70 % du temps ?
- la **log loss** du modèle comparée à celle des bookmakers (cotes de clôture Pinnacle) ;
- le **rendement** qu'aurait donné chaque seuil de probabilité, joué à la cote de clôture.

Battre les cotes de clôture sur la durée est très difficile, même pour un modèle bien calibré.
Cet onglet sert à le vérifier avec les chiffres.

## Réglages (pipeline/config.py)

- `HALF_LIFE_DAYS` : vitesse d'oubli des vieux matchs
- `XG_WEIGHT` : part des xG dans la cible
- `REG_STRENGTH` : prudence du modèle (plus haut = probabilités moins extrêmes)
- `N_SIMULATIONS` : nombre de saisons simulées
- `UPCOMING_DAYS` : horizon des matchs affichés

## Structure

```
pipeline/
  config.py   réglages et championnats
  names.py    harmonisation des noms d'équipes entre sources
  sources.py  téléchargements + cache
  models.py   Poisson/Dixon-Coles, marchés, Monte-Carlo, cotes
  clubs.py    chargement, ajustement, prédictions, classement simulé, backtest
  nations.py  Elo, modèle de buts, classement, résultats
  build.py    point d'entrée -> site/data.json
site/
  index.html  le site (fichier unique, aucune dépendance)
.github/workflows/update.yml  mise à jour automatique + déploiement Pages
```
