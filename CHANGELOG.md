# Journal des versions

Format : [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/).
Versionnement : [SemVer](https://semver.org/lang/fr/), avec la réserve
du `0.x` expliquée dans [la politique de stabilité](#politique-de-stabilité).

---

## [0.4.0] — 2026-12-14

Séance 17 : **valider le modèle de quelqu'un d'autre.** Jusqu'ici le
moteur ne validait que ses propres modèles de covariance. Une
institution ne donne jamais sa matrice de covariance — elle donne deux
colonnes : ce que son modèle avait annoncé, et ce qui s'est produit.

### Ajouté

- **`nkrisk.external`** : `ForecastSeries` (les deux colonnes, validées
  à la construction), `validate_forecasts` (le rapport complet),
  `anticipation_probe`, `calibration_concentration`,
  `forecasts_from_frame`. Le rapport produit est un `ValidationReport`,
  donc `table()`, `verdict_for()`, `binding_instrument()` et
  `to_html()` fonctionnent sans rien de plus.
- **Un garde-fou d'échelle qui refuse le mélange quotidien/annualisé**
  et *nomme* la cause. C'est le défaut le plus banal de l'exercice : les
  deux colonnes ont la bonne longueur, aucune n'a de trou, et le biais
  sort à √252 ≈ 15,9 au lieu de 1 sans qu'une seule ligne ne plante.
- **Un détecteur d'anticipation.** Le modèle d'un client n'étant pas
  réexécutable, l'audit de causalité de la séance 8 est impossible : la
  causalité des prévisions est une **hypothèse**, et le rapport l'écrit
  dans ses caveats plutôt que de laisser croire qu'elle a été vérifiée.
  Le détecteur la sonde sans la prouver — il compare la corrélation de
  σ̂ₜ avec la période qu'elle annonce à celle avec la période qu'elle a
  observée.
- 29 tests (`tests/test_external.py`).

### Corrigé

- **Deux artefacts dans le diagnostic de concentration, vieux de huit
  séances.** Mesuré sur un oracle conditionnel dont le biais vaut
  exactement 1 par construction, l'ancien diagnostic annonçait une
  calibration globale de **0,944** et le déclarait « CONCENTRÉ »
  **97 fois sur 100** :

  1. les deux côtés du rapport n'étaient pas agrégés de la même façon —
     moyenne des écarts-types au numérateur, racine de la moyenne des
     variances au dénominateur. Par Jensen, le rapport est donc
     inférieur à 1 dès que la volatilité bouge, même pour une prévision
     parfaite ;
  2. la règle « part de variance > 2,5 × part de périodes » mesure le
     **regroupement de volatilité du marché**, pas le modèle jugé : le
     décile le plus agité d'un GARCH porte toujours environ un tiers de
     la variance.

  Corrigé en agrégeant les deux côtés en variance et en comparant
  l'écart à **ce qu'une prévision parfaite produirait sur le chemin σ̂ du
  client**. Après correction : oracle parfait 1,005 et jamais concentré,
  oracle ×0,8 retrouvé à 0,804 et déclaré uniforme, vrai retard de
  régime détecté 8 fois sur 8.

### ⚠️ Conséquence à traiter

- **`backtest.calibration_diagnosis` porte toujours les deux artefacts**,
  et c'est elle qui a produit le « calibration globale 0,76 · hors
  tempête 1,00 · écart CONCENTRÉ » publié depuis la séance 9 dans le
  README, le journal et le rapport de validation. La direction du
  résultat survit — 0,76 est très au-dessous du plancher de 1,005 — mais
  **la magnitude est surestimée et le verdict « CONCENTRÉ » provient
  d'un seuil qui se déclenche sur n'importe quel marché groupé.** À
  remesurer avec l'instrument corrigé.

---

## [Non publié]

### Corrigé

- **Un chiffre de narration inventé**, propagé dans le README, le
  journal, la docstring de `tailshape` et un message de commit : « sur
  un marché réel le rapport ES/VaR réalisé vaut entre 1,29 et 1,37 »
  étaient en fait les rapports d'une Student ν=8 et ν=5. La valeur
  mesurée est **1,786**, et elle était imprimée dans le rapport de la
  séance 14.

### Ajouté

- Deux tests qui verrouillent une limite trouvée par le deuxième
  rapport réel : la composante FORME du verdict de queue n'est pas
  indépendante de la composante NIVEAU, parce que des résidus
  standardisés par un σ̂ en retard sont hétéroscédastiques, donc à queue
  épaisse par construction. La correction n'est pas écrite ; les tests
  fixent le défaut avec son témoin.

---

## [0.3.0] — 2026-12-08

Séance 16 : **la forme de la queue est déclarée par le modèle**, et non
plus imposée par le test.

### ⚠️ Ruptures

- **`report.build_report` juge désormais la queue avec une forme de
  Student ajustée par modèle**, là où elle imposait à tous une forme
  gaussienne. Les verdicts de l'instrument `queue` changent donc sur
  des données déjà analysées — c'est l'objet de la séance : le réglage
  précédent rejetait les quatre modèles pour une raison qui n'était
  aucun d'eux.

  *Migration* : `build_report(..., shape=GaussianShape())` reproduit
  exactement le comportement de la 0.2.0.

- **Les premières périodes d'un backtest de queue ne sont plus
  notées.** L'ajustement de forme exige un historique : `warmup=250`
  résidus par défaut. Les périodes de chauffe sont **déclarées non
  évaluées** plutôt que jugées avec une forme de repli, ce qui
  mélangerait deux régimes dans un verdict. Le nombre de dépassements
  attendus d'un rapport baisse en conséquence.

### Ajouté

- **`nkrisk.tailshape`** : `TailShape` (Protocol), `GaussianShape`
  (le témoin, conservé pour mesurer ce que l'ajustement apporte),
  `StudentShape` (ν par maximum de vraisemblance, fenêtre glissante),
  `EmpiricalShape` (simulation historique filtrée), `ShapeEstimate`,
  `student_multiples`, `fit_student_nu`, `get_shape`.
- `build_report(shape=…, warmup=…, causal_null=…)`. `causal_null=False`
  reconstitue la nulle de la 0.2.0, bâtie sur tout le chemin — elle
  existe pour **mesurer** ce que ce regard vers le futur coûtait, pas
  pour être utilisée.
- 33 tests (`tests/test_tailshape.py`), dont un test de causalité par
  espionnage de l'ajustement : il vérifie que la fenêtre vue par la
  forme croît d'exactement `step` entre deux dates de décision, ce qui
  n'est possible que si chaque appel voit le passé et rien de plus.

### Corrigé

- **La nulle du backtest d'ES regardait le futur.** Elle était bâtie
  sur les résidus de tout le chemin. Elle est désormais déduite du ν
  ajusté sur les seules périodes de chauffe : causale, et **stable** —
  étendue de la valeur critique entre modèles ramenée de 0,221 à 0,038
  en régime agité.
- Une bascule de mécanisme au plafond de ν, qui donnait des valeurs
  critiques incomparables selon le modèle, sur les mêmes données.
- `examples/seance16.py` : un rapport ES/VaR divisé par la VaR
  gaussienne au lieu de celle de chaque loi, et deux valeurs critiques
  recopiées à la main dans une phrase d'explication.

---

## [0.2.0] — 2026-11-25

Séance 15 : durcissement d'ingénierie. Aucune mesure nouvelle ; ce sont
les propriétés du paquet en tant que **bibliothèque** qui changent.

### ⚠️ Ruptures

- **`CovarianceEstimate`, `FactorModel`, `TailForecast` et
  `EmpiricalNull` ne sont plus hachables.** Ces objets portent un
  tableau numpy ; leur `__eq__` généré par `dataclass` comparait les
  champs un à un et **levait `ValueError`** au lieu de rendre vrai ou
  faux. Ils ont désormais une égalité de valeur correcte, fondée sur
  `np.array_equal` — et définir `__eq__` met `__hash__` à `None`.

  *Migration* : si vous les mettiez dans un `set` ou en clé de `dict`,
  utilisez `id()` ou une clé dérivée. Aucun code du dépôt ne le
  faisait ; c'est pourquoi le défaut est resté invisible depuis la
  séance 2.

### Ajouté

- **`py.typed`** (PEP 561). Sans ce marqueur, les quelque dix mille
  lignes d'annotations du paquet étaient **invisibles** pour quiconque
  l'installait : mypy et les éditeurs traitaient `nkrisk` comme du code
  non typé.
- `nkrisk.__version__`, et le présent journal.
- `tests/conftest.py` : générateurs d'univers et de trajectoires GARCH
  partagés. Ils étaient recopiés dans cinq fichiers chacun, avec des
  divergences déjà installées.
- `nkrisk.rendering` : la couche de présentation du rapport, extraite
  du domaine.
- `nkrisk.selection` : le Sharpe dégonflé et la longueur minimale de
  piste, extraits de `backtest`. Le rejeu est une question de
  simulation, le biais de sélection une question d'inférence ; elles
  partageaient un fichier de 1 152 lignes pour la seule raison
  d'être arrivées à la même séance. **Les anciens chemins d'import
  continuent de fonctionner** — casser un import pour une raison de
  rangement serait un mauvais échange.
- Matrice d'intégration continue sur trois systèmes d'exploitation, et
  **seuil de couverture bloquant** à 85 %.

### Modifié

- **`mypy` passe en `strict`.** L'ancienne configuration se limitait à
  deux options, donc « mypy sans erreur » voulait dire beaucoup moins
  que ce que le README laissait croire. Le passage a demandé quatorze
  corrections, toutes réelles : dix retours `Any` non déclarés et
  quatre génériques sans paramètre.
- `report.py` passe de 1 020 à 862 lignes ; le CSS et la génération
  HTML vivent désormais dans `rendering.py`.
- `backtest.py` passe de 1 152 à 953 lignes.

### Corrigé

- **La version est redevenue un littéral**, et `pyproject.toml` la lit
  (`dynamic = ["version"]`). La première correction de cette séance
  remplaçait la constante dupliquée par une lecture de
  `importlib.metadata`, ce qui introduisait un mode de panne que la
  duplication n'avait pas : la fonction cherche un `.dist-info` sur
  `sys.path`, et `sys.path` diffère entre `pytest` et `python` nu. Sur
  une machine portant d'anciennes métadonnées d'installation éditable,
  `python -c` annonçait 0.1.0 pendant que la suite voyait 0.2.0 — **et
  le test de cohérence passait au vert**. Remplacer une duplication par
  un mécanisme n'est pas gratuit.
- **Deux retours `Any` que l'analyse ne voyait pas ici.** `mypy --strict`
  passait avec numpy 2.5.3 et trouvait deux erreurs avec numpy 2.4.4 :
  les **stubs de numpy changent d'une version à l'autre**, donc
  « mypy strict sans erreur » n'est pas une propriété du code seul mais
  du code ET de ses dépendances. Trouvé en livrant, sur une autre
  machine. `mypy` tourne désormais sur toute la matrice de CI, et plus
  seulement sur une version.
- **Performance : un rapport complet passe de 3,8 s à 2,0 s.**
  `EmpiricalNull.draw` recalculait un `np.quantile` sur l'intégralité
  du tableau de résidus à chaque tirage — 24 021 fois pour un seul
  rapport, soit 2,67 secondes sur 5,24 à recalculer un invariant. Le
  résultat est maintenant mis en cache par niveau de queue.

---

## [0.1.0] — 2026-08-23 → 2026-11-24

Les quatorze premières séances. Le détail séance par séance est dans
[`AVANCEMENT.md`](AVANCEMENT.md) ; en voici la trame.

### Ajouté

- `types` — `Estimate` : aucune fonction ne retourne un nombre nu.
- `returns`, `covariance` (Ledoit-Wolf), `ewma`, `factors`
  (Marchenko-Pastur), `risk` (Euler), `var` (VaR/CVaR, Kupiec),
  `drawdown`, `portfolio`, `stress`.
- `backtest` — rejeu point-in-time, audit de causalité, Sharpe dégonflé.
- `data.market`, `data.quality`, `data.synthetic`.
- `validation` — statistique de biais, intervalle par blocs, inventaire
  de modèles.
- `shortfall` — backtest d'Expected Shortfall (Acerbi-Székely), perte
  de Fissler-Ziegel.
- `report` — réconciliation des instruments en un verdict unique.
- `SECURITE.md` (modèle de menace, CWE-22 corrigée), `AUTEURS.md`,
  `AVANCEMENT.md`.

---

## Politique de stabilité

**Tant que la version majeure est `0`, aucune API n'est garantie.**
C'est la seule promesse honnête pour un projet qui a changé de forme à
chaque séance — la séance 15 vient encore de casser le hachage de quatre
types.

Ce que le projet s'engage malgré tout à tenir, dès maintenant :

1. **Toute rupture est écrite ici**, avec sa note de migration. Une
   rupture non documentée est un bogue, pas un changement.
2. **Les ruptures n'arrivent que sur une version mineure** (`0.x.0`),
   jamais sur un correctif (`0.x.y`).
3. **Ce qui est importable depuis `nkrisk` directement est l'API
   publique.** Ce qui exige d'importer un sous-module
   (`nkrisk.report.SEVERITE`) est un détail d'implémentation, et peut
   changer sans préavis.
4. Les noms préfixés d'un `_` ne sont jamais publics, où qu'ils soient.

À la `1.0`, la règle deviendra celle de SemVer sans réserve. Ce qui
manque pour y arriver est listé dans la section « ce qui ne va pas » de
`AVANCEMENT.md` — en tête, l'absence de toute revue de code externe.
