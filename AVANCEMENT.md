# nkrisk — État d'avancement

**Dépôt** · github.com/Dissane-Abiou/nkrisk
**Dernière mise à jour** · 14 décembre 2026, après la séance 17

> Ce fichier est le journal de bord du projet : ce qui existe, ce que
> chaque séance a produit, ce qui ne marche pas encore, et ce qui vient
> ensuite. Il se lit de haut en bas quand on reprend après une pause.
>
> Il ne sert pas à vendre le projet : ici, on écrit aussi ce qui va
> mal. C'est un document **technique** — ce qui relève de son auteur
> plutôt que du code n'y figure pas.

---

## 1. L'état en un coup d'œil

| | |
|---|---|
| **Séances** | 17 |
| **Commits** | 21, du 23 août au 14 décembre 2026 |
| **Version** | 0.4.0 |
| **Modules** | 21 |
| **Lignes versionnées** | 29 199, dont 27 144 de Python et 2 055 de documentation |
| **Répartition** | 11 901 source · 9 275 tests · 5 968 démonstrations |
| **Tests** | 516 (490 rapides ~60 s · 26 Monte Carlo ~30 s) |
| **Couverture** | 90 % |
| **Analyse statique** | ruff propre · **`mypy --strict`** sans erreur (23 fichiers) |
| **CI** | GitHub Actions, 4 travaux, Python 3.11 / 3.12 / 3.13 |
| **Sécurité** | modèle de menace écrit, 40 tests d'attaque |
| **Licence** | MIT, avec `AUTEURS.md` et obligation d'attribution |
| **Démonstration** | dissane-abiou.github.io/nkrisk |

**Vérifié sur deux plateformes** : Linux / Python 3.11 (développement) et
Windows / Python 3.14 (machine de travail). Les démonstrations produisent
les mêmes chiffres au millième près sur les deux — c'est en partie ce que
paie la correction des signes propres de la séance 7.

La suite complète tourne en **89 s** sur la machine de développement et
en **289 s** sur la machine Windows. Le facteur 3,2 est stable d'une
séance à l'autre : c'est la machine, pas une régression. À noter parce
que le jour où la suite dépassera dix minutes, le réflexe sera
d'accuser le dernier module ajouté alors que ce sera l'accumulation.

---

## 1bis. Le premier verdict du moteur sur de vraies données

**8 décembre 2026** · 12 titres TSX et NYSE · 2 842 séances communes ·
2015-05-22 → 2026-12-04 · `docs/rapport-validation.html`
*(première exécution le 24 novembre, avec la forme gaussienne imposée)*

Le moteur rend une opinion complète sur un marché réel. Il se rejette
lui-même, et c'est le résultat qui compte.

| modèle | inventaire | protocole modèle | queue | **verdict** | contraint par |
|---|---|---|---|---|---|
| empirique | VALIDÉ | VALIDÉ | REJETÉ | **REJETÉ** | queue |
| Ledoit-Wolf | VALIDÉ | VALIDÉ | REJETÉ | **REJETÉ** | queue |
| EWMA λ=0,94 | REJETÉ | REJETÉ | REJETÉ | **REJETÉ** | inventaire |
| facteurs (Marchenko-Pastur) | VALIDÉ | VALIDÉ | REJETÉ | **REJETÉ** | queue |

### Le chiffre à retenir

```
calibration globale                        0,76
calibration hors des 11 % périodes agitées 1,01
part de la variance dans ces 11 %           50 %
→ écart CONCENTRÉ
```

La séance 9 avait trouvé 0,79 sur une fenêtre plus courte, sans pouvoir
dire d'où venait l'écart. Onze ans de données le disent : **sur les jours
normaux le modèle est exact — 1,01, on ne fait pas mieux.** La totalité
des 24 % manquants vient de 11 % de périodes qui portent la moitié de la
variance de la décennie.

Ce n'est donc pas un biais, c'est un RETARD : le modèle voit la tempête
une fois qu'elle est entrée dans sa fenêtre d'estimation. Aucun facteur
correctif ne répare cela — il faut un estimateur qui réagit. Et la
séance 11 avait déjà mesuré pourquoi la pondération exponentielle ne
suffit pas : son avantage est en temps, son coût est en dimension, et
ici elle est le seul modèle rejeté dès l'inventaire.

### Ce que la qualité des données a signalé, et qui conditionne tout

- **SHOP.TO** démarre 97 dates après les autres. En intersection, ce seul
  titre ampute l'univers entier de 97 séances. Le rapport suggère de
  l'exclure plutôt que de payer ce prix.
- **114 dates sur 2 949** ne sont pas communes aux deux places boursières
  (3,9 %). La séance 9 a mesuré que le choix d'alignement déplace alors
  la corrélation d'environ 10 % — donc le risque du portefeuille.

Le conflit de PÉRIMÈTRE s'est déclenché : tous les verdicts ci-dessus
sont conditionnels à des données que le moteur lui-même tient pour
suspectes, et les instruments en aval n'ont pas été restreints.

### La limite de la séance 14, et ce que la séance 16 en a vraiment fait

Le premier rapport rejetait les quatre modèles sur la queue **pour la
même raison, et cette raison n'était pas eux** : le protocole imposait à
chaque modèle une forme GAUSSIENNE, VaR = σ·1,96 et ES = VaR·1,193, là
où les résidus réalisés ont un rapport de **1,786**.

La séance 16 laisse chaque modèle ajuster sa forme. Voici ce que ça
donne sur ces données :

| modèle | ν̂ | annonce | réalisé | forme | niveau | dépassements |
|---|---|---|---|---|---|---|
| empirique | 4,0 | 1,447 | 1,811 | REJETÉ | REJETÉ | 87 pour 58 |
| Ledoit-Wolf | 4,1 | 1,429 | 1,797 | REJETÉ | REJETÉ | 89 pour 58 |
| EWMA λ=0,94 | 6,2 | 1,327 | 1,581 | REJETÉ | REJETÉ | 102 pour 58 |
| facteurs | 3,7 | 1,485 | 1,811 | REJETÉ | REJETÉ | 80 pour 58 |

**L'ajustement marche** — ν̂ entre 3,7 et 6,2, des queues franchement
lourdes, pas le plafond — **et ne suffit pas.** Il comble 40 % de
l'écart, et les quatre restent rejetés sur les deux composantes.

### ⚠️ Et c'est là que j'ai trouvé une erreur de ma part, et une limite de méthode

**L'erreur.** J'avais écrit ici, dans le README, dans la docstring de
`tailshape.py` et dans un message de commit poussé, que « sur un marché
réel le rapport ES/VaR réalisé vaut entre 1,29 et 1,37 ». Ce ne sont pas
des mesures : ce sont les rapports d'une Student ν=8 et ν=5, pris dans la
docstring de `shortfall.py` et présentés comme une observation. La vraie
valeur, **1,786**, était imprimée dans le rapport que j'avais sous les
yeux. Elle est reproductible : 1,788 un mois plus tard. Avec 1,30 pour
cible, un ν̂ annonçant 1,43 comblait l'écart ; avec 1,79, il n'en comble
que 40 %. Le chiffre inventé a donc justifié une conclusion fausse sur ce
que la séance pouvait réparer.

**La limite de méthode, et elle vaut plus que la séance 16 elle-même.**
L'écart restant n'est pas de la forme. La cause est que les résidus
z = r/σ̂ ne sont **pas homoscédastiques** quand σ̂ est en retard :

```
écart-type annuel de z (Ledoit-Wolf)
2017  0,90    2020  2,86    2023  0,78
2018  1,39    2021  0,75    2024  0,91
2019  0,74    2022  1,46    2025  1,28
```

Mettre onze ans d'un tel mélange en commun produit une queue épaisse
**par construction**, quelle que soit la queue conditionnelle. Deux
mesures le confirment :

- retirer les **cinq** pires résidus — tous de mars 2020 — fait tomber
  le rapport de 1,798 à 1,460, soit 92 % de l'écart pour 0,2 % des
  observations ;
- une restandardisation causale par la volatilité locale des résidus le
  ramène à **1,327**, pour une forme qui en annonce 1,317.

Donc **la composante FORME hérite du défaut de NIVEAU**, et les deux
composantes que la séance 14 a déclarées séparables ne le sont pas sur
un vrai marché. Les univers simulés ne l'ont pas montré parce que σ̂ y
suit la vérité de près — même classe d'angle mort qu'aux séances 12 et
14, la quatrième fois.

Le mécanisme est verrouillé par deux tests, la correction n'est pas
écrite : c'est le sujet de la séance 17.
→ `test_un_melange_dechelles_gaussiennes_a_une_queue_epaisse`,
`test_une_bouffee_de_volatilite_fait_rejeter_la_FORME`

**La causalité, elle, est propre** : écart maximal 0,0 sur trois sondes.

---

## 2. Les dix-sept séances

| # | Date | Sujet | Le résultat qui reste |
|---|---|---|---|
| 1 | 23 août | `Estimate`, rendements, volatilité | Aucune fonction ne retourne un nombre nu |
| 2 | 23 août | Covariance, Ledoit-Wolf | Levier 19,8 → 6,1 par contraction |
| 3 | 23 août | Euler, VaR, CVaR, Kupiec | Kupiec ne détecte un modèle faux que 42 % du temps |
| 4 | 17 nov. | Drawdown | Sans référence simulée, « −37 % » ne veut rien dire |
| 5 | 17 nov. | Scénarios de stress | La diversification est ce qu'une crise détruit |
| 6 | 17 nov. | Intégration continue, page de démo | Le patron du test à oracle vérifié |
| 7 | 19 nov. | Modèle à facteurs, Marchenko-Pastur | 400 actions sur 8 ans battent 15 actions sur 2 siècles |
| 8 | 19 nov. | Backtest, causalité, Sharpe dégonflé | Une avance d'un jour sur 8 ans est détectée |
| 9 | 19 nov. | Données réelles, qualité, alignement | Calibration 0,79 sur vraies actions contre 0,99 simulé |
| 10 | 19 nov. | Sécurité | Une CWE-22 trouvée dans mon propre code |
| 11 | 19 nov. | Pondération exponentielle | L'avantage est en temps, le coût est en dimension |
| 12 | 22 nov. | Validation de modèles | Un angle mort appartient au protocole, pas au modèle |
| 13 | 24 nov. | Backtest d'Expected Shortfall | La VaR se backteste sans rien supposer, l'ES non |
| 14 | 24 nov. | Rapport de validation | Le moteur forme une opinion, et nomme ses propres conflits |
| 15 | 25 nov. | Durcissement d'ingénierie | Ce qui rend un code consommable n'est pas dans le code |
| 16 | 7–8 déc. | La forme de la queue, déclarée par le modèle | Un test qui impose la même forme à tous ne juge aucun d'eux |
| 17 | 14 déc. | Valider le modèle de quelqu'un d'autre | Un diagnostic peut mesurer le marché et l'imputer au modèle |

### Le détail, pour les séances qui portent le plus

**Séance 7 — modèle à facteurs.** Sélection du nombre de facteurs par la
loi de Marchenko-Pastur, sans seuil arbitraire. Taux de faux positifs
mesuré sur 1 000 univers de bruit pur : 6,4 %. Volatilité réalisée hors
échantillon contre Ledoit-Wolf : −9 % à N/T = 0,2, −17 % à 0,4, −36 % à
N/T = 1,5 où la covariance empirique est singulière. Un modèle à k = 5
décrit 500 actifs avec 3 000 paramètres au lieu de 125 250.
→ `src/nkrisk/factors.py`, `examples/seance7.py`, 45 tests

**Séance 8 — backtest et causalité.** `history = returns.iloc[debut:t]`,
avec `t` exclu : toute la sécurité du moteur tient dans cette ligne.
L'audit `detect_lookahead` ne lit pas le code évalué : il corrompt le
futur, rejoue, et compare les décisions. Trois fuites sur trois
détectées, zéro fausse alerte sur trois stratégies honnêtes, y compris
une avance d'un seul jour sur huit ans (0,05 % de l'historique). Plus le
Deflated Sharpe : un Sharpe de 1,0 après 12 650 essais voit sa
probabilité d'être réel passer de 99,6 % à 10,3 %.
→ `src/nkrisk/backtest.py`, 38 tests

**Séance 9 — données réelles.** La confrontation aux vraies données a
produit le résultat le plus utile du projet : le modèle annonce **0,79
fois** le risque subi sur douze actions de Toronto et New York
(2015-2026), contre 0,99 en simulé. Le diagnostic intégré montre que
l'écart est *concentré* : 11 % des périodes portent 59 % de la variance,
et la pire fenêtre — 28 février 2020 — annonçait 7,3 % pour 98,4 %
réalisée. Deux lois mesurées sur l'alignement de calendriers : à 10 % de
séances non communes, reporter le dernier prix ne biaise pas les
volatilités (−0,2 %) mais sous-estime la corrélation de 10,2 %.
→ `src/nkrisk/data/quality.py`, `src/nkrisk/data/market.py`, 34 tests

**Séance 10 — sécurité.** Une traversée de répertoire (CWE-22) réelle
dans `CsvSource.fetch`, avec deux évasions vérifiées :
`fetch("../prive/secrets")`, et pire, `fetch("/etc/passwd")` — l'opérateur
`/` de pathlib abandonne son membre de gauche quand celui de droite est
absolu. Corrigée par liste blanche **et** confinement du chemin résolu ;
un test par couche montre que chacune attrape l'angle mort de l'autre.
→ `SECURITE.md`, `tests/test_securite.py`, 40 tests d'attaque

**Séance 12 — validation de modèles.** `ModelInventory` et `ModelCard` :
l'inventaire et la fiche que la ligne directrice E-23 exige, produits par
la mesure. Deux résultats. D'abord, la statistique de biais usuelle de la
profession, dont l'intervalle `|b−1| < 1,96/√(2T)` a une couverture réelle
de 43,3 % sur un marché réaliste au lieu des 95 % annoncés — elle rejette
un modèle correct six fois sur dix. Ensuite, et c'est la leçon qui
dépasse la finance : même modèle, mêmes données, deux protocoles,
verdicts opposés (biais 1,002 → VALIDÉ sur portefeuille fixe ; 1,959 →
REJETÉ sur le portefeuille que le modèle recommande).
→ `src/nkrisk/validation.py`, `examples/seance12.py`, 50 tests

**Séance 13 — backtest d'Expected Shortfall.** Bâle a remplacé la VaR à
99 % par l'ES à 97,5 % dans FRTB, parce que la séance 3 avait raison : la
VaR n'est pas cohérente. Cette séance mesure le prix du changement, et
produit quatre résultats. Le test 1 d'Acerbi-Székely a un **angle mort
béant** : un modèle qui dépasse deux fois trop souvent le passe sans
broncher. Le test 2 est **nettement plus puissant que Kupiec** à α et
niveau égaux — 84,5 % contre 69,4 % de détections pour une volatilité
sous-estimée de 10 %. La **loi nulle n'est pas libre** : le couple
(VaR, ES) fixe le rapport de queue, et le module refuse une nulle qui le
contredit. Et ma quatrième prédiction était fausse : j'annonçais que la
dépendance distributionnelle résiduelle démolirait le test, elle fait
passer les faux positifs de 5,0 % à 7,4 % au pire.
→ `src/nkrisk/shortfall.py`, `examples/seance13.py`, 64 tests

**Séance 14 — le rapport de validation.** Aucune mesure nouvelle, et
c'est assumé. Les treize séances précédentes savaient répondre à treize
questions séparément ; le moteur n'avait jamais formé une opinion. Ce
module réconcilie, sous une règle défendable — le verdict d'un modèle est
le PIRE des verdicts rendus sur lui, parce qu'une absence de preuve ne
compense pas une preuve — et expose `binding_instrument`, qui nomme
l'instrument contraignant, donc ce qu'il faut réparer. Cinq familles de
conflits, chacune avec son interprétation, et le périmètre en premier :
quand la qualité des données signale des anomalies que les autres
instruments ont ignorées, tous les verdicts deviennent conditionnels. Un
conflit qui vise tous les modèles est replié en constat de régime, parce
qu'il ne désigne plus personne. Sortie : un HTML autonome, lisible en
soixante secondes par quelqu'un qui ne lira jamais le code.
→ `src/nkrisk/report.py`, `examples/seance14.py`,
`examples/rapport_reel.py`, 37 tests

**Séance 15 — durcissement d'ingénierie.** Déclenchée par un retour
extérieur : « des codes de développeur intermédiaire ». L'audit a donné
raison au retour, mais pas sur les statistiques — sur **l'emballage**.
Un relecteur voit le paquet avant le contenu, et le paquet ne livrait
pas `py.typed`, donc les dix mille lignes d'annotations étaient
invisibles pour quiconque l'installait. `mypy` n'était pas en `strict`,
donc « mypy sans erreur » voulait dire beaucoup moins que ce que le
README laissait croire ; le passage a demandé quatorze corrections
réelles. Le générateur d'univers était recopié dans cinq fichiers, celui
du GARCH dans cinq aussi, avec des divergences déjà installées. Et le
profilage — jamais fait en quatorze séances — a trouvé un `np.quantile`
recalculé 24 021 fois sur le même tableau : plus de la moitié du temps
d'un rapport passée sur un invariant. Quatre objets valeur avaient par
ailleurs un `__eq__` qui **levait une exception** au lieu de répondre,
défaut vivant depuis la séance 2 parce qu'aucun test ne comparait deux
estimations.
→ `py.typed`, `CHANGELOG.md`, `tests/conftest.py`, `tests/test_paquet.py`,
`src/nkrisk/rendering.py`, `src/nkrisk/selection.py`, 23 tests

**Séance 16 — la forme de la queue, déclarée par le modèle.** Le premier
rapport réel avait rejeté les quatre modèles de covariance sur leur
queue, pour une raison qui n'était aucun d'eux : le protocole imposait à
tous une queue gaussienne — un rapport de 1,193 — là où les résidus
réalisés en ont un de 1,79.
`tailshape` laisse chaque modèle ajuster sa forme — un ν de Student par
maximum de vraisemblance, exactement le procédé de `fit_decay` à la
séance 11 — et l'ajustement est **causal** : à la date t, la forme ne
voit que les résidus antérieurs.

Le fait qui a motivé la séance : **à α = 2,5 %, la VaR est presque
aveugle à l'épaisseur de la queue.** Gaussienne → Student(3), à variance
égale, la VaR change de −6,3 % — *vers le bas* — et l'ES de +24,5 %. La
masse partie dans les extrêmes vient du quantile. C'est l'argument de
Bâle pour FRTB, mesuré.

Trois erreurs de ma part dans cette séance, et la plus instructive n'est
pas la première : ma correction du regard vers le futur en a introduit
un autre. La nulle était bâtie sur tout le chemin ; la rendre causale la
rend juste et **instable**, parce que sa largeur est décidée par la
fenêtre arbitraire où la chauffe est tombée (étendue de la valeur
critique entre modèles : 0,221). La déduire du ν ajusté la rend causale
*et* stable (0,038). Puis il a fallu une quatrième version, parce que la
troisième basculait de mécanisme au plafond de ν et produisait des
valeurs critiques incomparables sur les mêmes données.
→ `src/nkrisk/tailshape.py` (414 lignes, couverture 100 %),
`report._verdict_queue` réécrit en deux passes, `examples/seance16.py`,
33 tests dont un test de causalité par espionnage

**Séance 17 — valider le modèle de quelqu'un d'autre.** Premier module
dont la raison d'être est commerciale. Jusqu'ici le moteur ne validait
que ses propres modèles de covariance ; une institution ne donne jamais
sa matrice, elle donne deux colonnes — ce que son modèle avait annoncé
et ce qui s'est produit. `external` fait tourner sur ces deux colonnes
la statistique de biais, le backtest d'ES à forme ajustée causalement,
le diagnostic de concentration et un détecteur d'anticipation, et rend
le même `ValidationReport` que le rapport interne.

Le modèle d'un client n'étant pas réexécutable, **l'audit de causalité
de la séance 8 est impossible** : la causalité des prévisions devient une
hypothèse, et le rapport l'écrit dans ses caveats au lieu de laisser
croire qu'elle a été contrôlée. Le détecteur la sonde sans la prouver,
et sa puissance est documentée parce qu'elle est faible : il ne voit la
fuite qu'au-delà d'environ 40 % de contamination.

Mais le résultat de la séance est ailleurs, et il touche un chiffre
publié. **Le diagnostic de concentration — celui qui produit le « 0,76
global, 1,00 hors tempête, écart CONCENTRÉ » cité partout depuis la
séance 9 — déclare CONCENTRÉ un oracle parfait 97 fois sur 100**, et lui
annonce une calibration de 0,944 alors que son biais vaut exactement 1
par construction. Deux causes : une agrégation différente des deux côtés
du rapport, contre laquelle sa propre docstring met en garde trois
paragraphes plus haut ; et une règle de décision qui mesure le
regroupement de volatilité du marché plutôt que le modèle jugé. Après
correction — agrégation en variance des deux côtés, et comparaison de
l'écart à ce qu'une prévision parfaite produirait sur le même chemin σ̂ —
l'oracle parfait sort à 1,005 et n'est jamais concentré, un biais
uniforme de 0,8 est retrouvé à 0,804, et un vrai retard de régime est
détecté 8 fois sur 8.
→ `src/nkrisk/external.py` (959 lignes, couverture 90 %), 29 tests

---

## 3. Les vingt-et-un modules

| Module | Lignes | Couv. | Contenu |
|---|---|---|---|
| `types` | 185 | 88 % | `Estimate`, `InsufficientData` |
| `returns` | 476 | 91 % | rendements, volatilité, Sharpe, traînée |
| `covariance` | 276 | 72 % | empirique, Ledoit-Wolf, conditionnement |
| `ewma` | 535 | 89 % | pondération exponentielle, taille effective, ajustement de λ |
| `factors` | 923 | 94 % | facteurs statistiques, Marchenko-Pastur, attribution |
| `risk` | 364 | 86 % | Euler, diversification, paris effectifs, parité |
| `var` | 434 | 86 % | VaR/CVaR ×3, Kupiec, sous-additivité |
| `drawdown` | 349 | 89 % | courbe sous l'eau, épisodes, ulcère, Calmar |
| `portfolio` | 184 | 93 % | objet valeur gelé |
| `stress` | 516 | 91 % | moteur de scénarios par `Protocol` |
| `backtest` | 1 152 | 87 % | rejeu causal, audit, coûts, Sharpe dégonflé |
| `validation` | 998 | 88 % | biais, intervalle par blocs, fiche, inventaire |
| `shortfall` | 894 | 93 % | Acerbi-Székely, nulles explicites, perte de Fissler-Ziegel |
| `external` | 959 | 90 % | valider un modèle externe : deux colonnes, détecteur d'anticipation, concentration corrigée |
| `tailshape` | 414 | **100 %** | forme de queue ajustée causalement : ν de Student, empirique, témoin gaussien |
| `report` | 992 | 91 % | réconciliation des instruments, conflits interprétés |
| `rendering` | 216 | 98 % | la présentation du rapport, séparée du domaine |
| `selection` | 270 | 80 % | Sharpe dégonflé, longueur minimale de piste |
| `data.market` | 432 | 89 % | sources injectables, validées |
| `data.quality` | 742 | 91 % | anomalies, alignement, annualisation |
| `data.synthetic` | 288 | 81 % | générateurs à vérité connue |

**Le point faible visible : `covariance` à 72 %**, la plus basse du
dépôt. Ce n'est pas que le module soit mal testé — Ledoit-Wolf est
validé à 10⁻¹⁵ contre scikit-learn — mais ses branches de diagnostic
(`diagnostic()`, les messages de conditionnement) ne sont pas
parcourues. C'est le prochain trou à boucher, et il est petit.

---

## 4. Le registre des erreurs

Quarante-trois erreurs trouvées et corrigées, chacune verrouillée par un
test de non-régression. C'est la partie du projet qui a le plus de
valeur en entrevue, et c'est pour ça qu'on la garde.

| Séance | L'erreur | Le mécanisme |
|---|---|---|
| 1 | Conventions d'annualisation mélangées | L'écart de convention (0,33 pt) dépassait l'effet mesuré (0,13 pt) |
| 2 | Paris effectifs par Herfindahl | Mesurait la concentration, pas la diversification |
| 2 | Discontinuité de l'indicateur corrigé | Saut de 10 à 1 entre ρ = 0 et ρ = 0,001 |
| 2–5 | Narrations codées en dur | Chiffres écrits à la main qui ont dérivé |
| 4 | « L'ulcère est plus stable » | Il est 1,6 fois **plus** dispersé |
| 5 | « Les chocs ne commutent pas » | Ils commutent : l'état se sépare en parts disjointes |
| 5 | Preuve de semi-définie positivité incomplète | La borne est ρ ≥ −1/(n−1) |
| 6 | Oracle sans point initial | Toute baisse en début de série invisible |
| 7 | « L'erreur de l'ACP décroît en T » | Elle plafonne : l'ACP n'est pas de l'analyse factorielle |
| 7 | Docstring citant des chiffres périmés | Première dérive dans un docstring |
| 8 | Sondes de l'audit mal placées | Une avance d'un jour passait ; il faut les poser sur les décisions |
| 8 | `pytest.raises(Exception)` avec `noqa` | Passe sur n'importe quoi, y compris une faute de frappe |
| 9 | IPO tardive confondue avec jour férié | Trouvé par les vraies données (SHOP.TO) |
| 9 | « Ce n'est pas testable » | Faux : c'était *intestable*, par couplage au réseau |
| 9 | Diagnostic de calibration incohérent | Moyennait des volatilités ; il faut agréger des variances |
| 9 | `calibration_path` vide à step=1 | Retournait un DataFrame vide, puis `KeyError` |
| 10 | **CWE-22 dans mon propre code** | Deux évasions, dont l'absorption du chemin absolu par pathlib |
| 10 | Avertissements triviaux noyant le vrai | Cinq alertes d'un jour cachaient l'anomalie réelle |
| 11 | « La matrice EWMA devient singulière » | Non : elle reste inversible, et c'est pire que la singularité |
| 11 | Quatre prédictions réfutées, deux oracles cassés | Dont un oracle à 1,57 au lieu de 1,00 |
| 12 | **Oracle anticipant invisible** | Dans un GARCH, la variance du bloc est causée par les rendements qu'elle normalise |
| 12 | Test écrit à l'envers | Le sens du biais suit celui de la corrélation moyenne, ×(N−1) |
| 12 | Protocole aveugle à ce qu'il devait voir | Un portefeuille fixe n'inverse pas la matrice |
| 13 | **Trois formules de Fissler-Ziegel de mémoire** | Les trois réfutées par le test d'élicitabilité ; il a fallu redériver |
| 13 | Prédiction trop pessimiste sur la loi nulle | L'effet est réel mais modéré : 5,0 % → 7,4 % |
| 13 | `int(math.ceil(...))` — deuxième fois | RUF046 : `math.ceil` retourne déjà un entier |
| 14 | **Un test rendu aveugle, troisième fois** | La nulle empirique était la forme réalisée : le test ne pouvait plus la rejeter |
| 14 | Seuil fixe là où il fallait une loi | Le bootstrap mesurait la variance, pas la largeur réelle de l'estimateur |
| 14 | Erreur de syntaxe masquée par un `.pyc` | `import` réussissait sur du bytecode périmé ; `ruff` l'a vue |
| 15 | **Un invariant recalculé 24 021 fois** | 2,67 s sur 5,24 ; un rapport passe de 3,8 s à 2,0 s |
| 15 | **Quatre `__eq__` qui levaient une exception** | `dataclass` compare un `ndarray` avec `==` ; vivant depuis la séance 2 |
| 15 | `mypy` n'était pas strict | « sans erreur » reposait sur deux options ; 14 corrections réelles |
| 15 | `py.typed` absent | 10 000 lignes d'annotations invisibles pour qui installe le paquet |
| 15 | **Une correction pire que le défaut** | La version lue depuis `importlib.metadata` dépendait de `sys.path` ; le test de cohérence passait au vert |
| 15 | « mypy strict propre » dépendait de numpy | Passait avec numpy 2.5.3, échouait avec 2.4.4 : les stubs changent |
| 16 | **Prédiction réfutée sur le sens d'un biais** | J'ai prédit que la nulle non causale rendait le test indulgent ; elle le rend plus **sévère** |
| 16 | **Ma correction en a introduit une autre** | Nulle causale mais instable : étendue 0,221 entre modèles sur les mêmes données |
| 16 | Bascule de mécanisme au plafond de ν | Deux nulles différentes selon le modèle, donc des valeurs critiques incomparables |
| 16 | Un rapport divisé par le mauvais dénominateur | ES de chaque loi sur la VaR *gaussienne* : quatre valeurs plausibles et fausses |
| 16 | Deux valeurs critiques recopiées à la main | Exactes à l'écriture, invérifiables ensuite, périmées au changement de graine |
| 17 | **Un diagnostic qui mesurait le marché, pendant 8 séances** | Oracle parfait annoncé à 0,944 et « CONCENTRÉ » 97 fois sur 100 ; sa docstring met en garde contre Jensen trois paragraphes avant de le commettre |
| 17 | Un seuil qui mesurait le regroupement de volatilité | « part de variance > 2,5 × part de périodes » est vrai de tout GARCH, quel que soit le modèle jugé |
| 17 | **Un détecteur réécrit à l'identique** | Je croyais corriger la sonde d'anticipation ; les deux formulations donnaient le même nombre à la 3ᵉ décimale |
| 16 | **Un chiffre inventé qui a justifié la séance** | « 1,29 à 1,37 réalisé sur le marché » étaient les rapports d'une t(8) et d'une t(5) ; le vrai, 1,786, était imprimé dans le rapport sous mes yeux |

**La leçon commune, et c'est la seule phrase à retenir de ce tableau :**
un bug numérique ne lève pas d'exception. Il produit un nombre
plausible, du bon ordre de grandeur, et faux. La seule défense connue
est de vérifier signe et ordre de grandeur contre une prédiction
théorique indépendante — et de vérifier l'oracle avant de lui faire
confiance.

---

## 5. Ce qui ne va pas, et qu'il faut dire

- **Aucune revue de code externe.** Un seul auteur, aucun regard
  critique indépendant sur l'ensemble. C'est la limite la plus réelle du
  projet.
- **Jamais exécuté en production ni sous charge.**
- **Validation essentiellement synthétique**, par choix méthodologique
  assumé : la vraie valeur d'une volatilité est inobservable sur données
  réelles, donc on ne peut pas y calibrer un estimateur. Mais le projet
  n'a été confronté qu'une fois aux vraies données, et cette fois-là a
  révélé une sous-estimation de 21 %.
- **Les facteurs extraits sont statistiques, donc sans nom.** Ils disent
  qu'il y a une cause commune, jamais laquelle.
- **L'intervalle par blocs de la séance 12 ne referme pas l'écart de
  couverture.** 87,7 % au lieu de 95 % dans le régime le plus difficile :
  48 blocs ne suffisent pas à estimer un moment d'ordre quatre.
- **Les actions GitHub de la CI sont référencées par étiquette mutable**
  et non par empreinte de commit. La marche à suivre est dans
  `SECURITE.md` ; ce n'est pas fait.
- **Pas de documentation générée.** Elle vit dans les docstrings et le
  README.
- **Cinq modules dépassent encore 800 lignes** : `report` (992),
  `validation` (998), `backtest` (953), `factors` (929), `shortfall`
  (894). Deux scissions ont été faites à la séance 15 ; `report` a
  grossi de 130 lignes à la séance 16, donc le problème empire.
- **Toute propriété vérifiée par un outil dépend de la version de cet
  outil et de ses stubs.** Deux fois en une séance, une affirmation vraie
  sur une machine s'est révélée fausse sur l'autre : la version lue
  depuis les métadonnées, puis l'analyse de types. La CI couvre
  désormais les deux cas, mais le principe reste : une propriété
  vérifiée dans un seul environnement n'est vérifiée nulle part.
- **Les actions de la CI restent épinglées par étiquette mutable.** La
  marche à suivre est dans `SECURITE.md` ; elle demande un accès à
  l'API GitHub que l'environnement de développement n'a pas.
- **118 noms publics, sans tri par maturité.** Le contrat de stabilité
  est écrit, mais rien ne distingue encore l'API éprouvée de
  l'expérimentale.
- **🔴 `backtest.calibration_diagnosis` porte toujours les deux artefacts
  mesurés à la séance 17**, et c'est elle qui a produit le « 0,76 · 1,00 ·
  CONCENTRÉ » publié dans le README, ce journal, le dossier CV et le
  rapport de validation HTML. La direction du résultat survit — 0,76 est
  très au-dessous du plancher de 1,005 — mais la magnitude est
  surestimée et le verdict vient d'un seuil non valide. **À remesurer
  avec `external.calibration_concentration` avant de citer ce chiffre
  devant un employeur ou un client.**
- **La composante FORME du verdict de queue n'est pas indépendante de
  la composante NIVEAU sur données réelles.** Quand σ̂ est en retard,
  les résidus standardisés sont hétéroscédastiques, donc leur queue
  mise en commun est épaisse par construction. La séance 14 a déclaré
  ces deux composantes séparables ; elles ne le sont pas. Mécanisme
  verrouillé par deux tests, correction non écrite. Voir §1bis.
- **Le rapport de queue réalisé est porté par une poignée
  d'observations.** Cinq résidus de mars 2020 sur 2 340 font 92 % de
  l'écart au rapport annoncé. Un estimateur dominé par 0,2 % de
  l'échantillon est comparé à un ν ajusté par maximum de vraisemblance,
  qui par construction ignore les extrêmes : les deux ne mesurent pas
  la même chose.
- **Les premières périodes d'un backtest de queue ne sont plus
  notées.** L'ajustement de forme exige 250 résidus de chauffe, donc un
  rapport perd ses premières périodes évaluables. C'est le bon choix —
  retomber sur une forme de repli mélangerait deux régimes dans un
  verdict — mais c'est une perte d'information réelle, et sur un
  historique court elle rend l'instrument inapplicable.
- **La forme ajustée suppose que la queue est stationnaire sur la
  fenêtre d'ajustement** (1 000 jours par défaut). Rien ne le garantit,
  et le plafond est un compromis arbitraire entre stationnarité et
  nombre de points.
- **Le rapport réel n'exclut pas SHOP.TO**, alors que sa propre section
  « données » recommande de le faire : il signale le coût sans en tirer
  la conséquence.
- **Le rapport ne cherche que les conflits qu'on lui a appris à
  reconnaître.** Deux instruments peuvent diverger d'une façon qu'il ne
  voit pas — même limite que les tests des séances 12 et 13.
- **La comparaison de deux modèles de queue est anticonservatrice.**
  `compare_tail_models` ne corrige pas l'autocorrélation des
  différences de perte ; sa p-value est donc trop petite sur données
  réelles. Déclaré dans la docstring, pas corrigé.

---

## 6. Ce qui vient ensuite — technique

Par ordre de valeur décroissante, telle que je la vois aujourd'hui.

1. **Séparer pour de bon la FORME du NIVEAU.** C'est ce que le
   deuxième rapport réel a montré (§1bis) et c'est le sujet le plus
   riche qui reste. Trois pistes, par ordre de promesse :

   a. **Restandardiser les résidus** par une estimation causale de leur
      propre volatilité avant d'en lire la forme. Mesuré : ramène le
      rapport de 1,79 à 1,33, contre 1,32 annoncé. C'est la piste la
      plus directe, et c'est exactement la simulation historique
      filtrée de Barone-Adesi appliquée au résidu plutôt qu'au
      rendement.

   b. **Un estimateur de forme robuste**, au lieu du rapport ES/VaR
      empirique que cinq points de mars 2020 décident. L'indice de
      queue de Hill, ou le ν ajusté sur les résidus, sont tous deux
      moins sensibles — et l'écart entre un estimateur robuste et un
      estimateur sensible est lui-même une mesure utile.

   c. **Juger la forme par période plutôt qu'en commun**, ce qui évite
      de mélanger des régimes, au prix de n beaucoup plus petits.
2. **Vérifier que GitHub Pages sert bien `docs/rapport-validation.html`**
   et mettre le lien en tête du README. Le rapport existe avec de vraies
   données dedans ; personne ne sait encore qu'il existe.
3. **Correction HAC (Newey-West) sur `compare_tail_models`.** La
   p-value de la comparaison de deux modèles de queue ne corrige pas
   l'autocorrélation des différences de perte : elle est donc trop
   petite sur données réelles à volatilité groupée. C'est déclaré dans
   la docstring, ce qui est honnête mais pas suffisant.
4. **Le test de Christoffersen** (indépendance des dépassements), que la
   séance 3 avait explicitement mis hors périmètre. Kupiec ne voit pas
   si les dépassements sont groupés, et un modèle qui produit tous les
   siens pendant la même semaine de krach le passe.
5. **Protocole de validation pour les scénarios de stress.** La
   séance 12 valide les covariances, la séance 13 les queues. Le stress
   reste sans protocole, et le trou est nommé.
6. **Boucher `covariance` à 70 %.** Petit, rapide, et ça remonte la
   couverture globale.
7. **Exclure SHOP.TO et relancer.** Son démarrage tardif ampute
   l'univers de 97 séances pour un seul titre. Mesurer ce que
   l'exclusion change aux verdicts serait une expérience en soi.
8. **Épingler les actions de la CI par SHA.** Dix minutes, et ça ferme
   un point du modèle de menace.

---

## 7. Reprendre le travail

```bash
cd ~/Desktop/nkrisk

pip install -e ".[dev]"

pytest -q                     # 459 tests rapides (~60 s)
pytest -q -m ""               # 485 tests, Monte Carlo inclus (~95 s)
pytest -q -m "" --cov=src/nkrisk --cov-report=term
ruff check src/ tests/ examples/
mypy src/nkrisk

python examples/seance16.py   # la dernière séance (~31 s)
python examples/rapport_reel.py      # le rapport sur vraies actions (réseau + yfinance)
python examples/donnees_reelles.py   # demande le réseau (yfinance)
```

Les démonstrations `examples/seance1.py` à `seance16.py` se lisent dans
l'ordre : chacune raconte ce qu'elle a mesuré, y compris quand la mesure
a contredit ce que j'avais prédit.

---

*Ce fichier se met à jour à la fin de chaque séance. Tous les chiffres
sont reproductibles depuis le dépôt ; aucun n'est recopié d'une autre
source.*
