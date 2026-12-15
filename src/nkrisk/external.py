"""
Valider le modèle de quelqu'un d'autre, à partir de deux colonnes.

POURQUOI CE MODULE EXISTE
-------------------------
Pendant seize séances, le moteur n'a validé que **ses propres** modèles.
`validate_covariance_model` prend un `CovarianceModel`, l'estime sur une
fenêtre, et juge ce qu'il produit. C'est le bon outil pour comparer des
estimateurs entre eux ; c'est le mauvais outil pour valider le modèle
d'une institution.

Parce qu'une institution ne donnera jamais sa matrice de covariance.
Elle ne donnera pas non plus son code, ni sa méthode, et souvent elle ne
*peut* pas : le modèle vient d'un fournisseur, il est fermé, et c'est
précisément pour ça qu'il faut le valider de l'extérieur.

**Ce qu'elle peut donner, c'est deux colonnes :**

    ce que le modèle avait annoncé    σ̂_t
    ce qui s'est réellement produit    r_t

Et il se trouve que deux colonnes suffisent pour rendre un verdict
défendable. La statistique de biais, le diagnostic de concentration, le
backtest d'Expected Shortfall et le test de Kupiec ne demandent rien
d'autre. Ce module est le chemin qui va des deux colonnes au rapport.

CE QUE CE MODULE NE PEUT PAS VOIR, ET POURQUOI IL LE DIT FORT
--------------------------------------------------------------
La séance 8 a établi la règle du projet : une prévision ne vaut que si
elle n'utilise aucune information postérieure à sa date. L'audit de
causalité la vérifie en corrompant le futur et en rejouant — ce qui
exige de pouvoir **réexécuter** le modèle.

Ici, on ne le peut pas. Le modèle est une boîte noire, parfois disparue,
et les colonnes sont un fait accompli. **La causalité des prévisions
d'un client est donc une HYPOTHÈSE, pas une vérification**, et le
rapport l'écrit en toutes lettres plutôt que de laisser croire qu'elle
a été contrôlée.

Mais « pas vérifiable » n'est pas « pas détectable ». `anticipation_probe`
cherche la signature statistique d'une prévision qui a vu sa propre
période. Elle ne prouve rien quand elle ne trouve rien — c'est un
détecteur, pas une preuve — et c'est déjà beaucoup mieux que le silence.

LE PIÈGE D'ÉCHELLE, ET IL EST REFUSÉ À LA CONSTRUCTION
-------------------------------------------------------
Le défaut le plus banal de cet exercice : le client envoie des
rendements **quotidiens** et des volatilités **annualisées**. Les deux
colonnes ont la bonne longueur, aucune n'a de trou, et le biais sort à
√252 ≈ 15,9 au lieu de 1. La docstring de `bias_statistic` prévient déjà
du problème ; ici on le refuse, parce qu'un rapport de validation faux
est pire qu'un rapport absent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .report import (
    NU_PLAFOND_PARAMETRIQUE,
    WARMUP_DEFAUT,
    Finding,
    ValidationReport,
)
from .returns import TRADING_DAYS_PER_YEAR
from .shortfall import (
    LEVEL_FRTB,
    EmpiricalNull,
    GaussianNull,
    StandardizedNull,
    StudentTNull,
    TailForecast,
    acerbi_szekely,
)
from .tailshape import StudentShape, TailShape
from .types import InsufficientData, value_equal
from .validation import (
    INAPPLICABLE,
    MATERIALITY_DEFAULT,
    REJETE,
    SURVEILLANCE,
    VALIDE,
    bias_statistic,
)

#: Nombre minimal de périodes. En dessous, le backtest d'ES n'a pas
#: assez de dépassements attendus pour dire quoi que ce soit : à
#: α = 2,5 %, 500 observations n'en donnent que 12.
MIN_PERIODES = 500

#: Tolérance du garde-fou d'échelle. Le rapport entre la dispersion
#: réalisée et la volatilité annoncée doit rester dans cet intervalle ;
#: au-delà, c'est une erreur d'unité et non un modèle mauvais. Un
#: modèle qui se trompe d'un facteur 4 sur le niveau est concevable ;
#: un modèle qui se trompe d'un facteur 15,9 est un mélange
#: quotidien/annualisé.
ECHELLE_MIN, ECHELLE_MAX = 0.2, 5.0

#: Corrélation minimale entre la volatilité annoncée et l'amplitude
#: réalisée en dessous de laquelle le détecteur d'anticipation est
#: AVEUGLE. Mesuré : une prévision constante rend un excès de 0,000 —
#: indiscernable d'une prévision honnête. « Proche de zéro » ne veut
#: donc pas dire « honnête », et le module refuse de le faire croire.
SIGNAL_MIN = 0.05

#: Tirages du bootstrap par blocs qui donne la loi de l'excès.
ANTICIPATION_BOOTSTRAP = 600

#: Seuil du z de concentration. **Mesuré, pas choisi** : sur quarante
#: trajectoires, le z d'un oracle parfait a pour moyenne +0,93 et pour
#: maximum +3,27, celui d'un modèle à vrai retard de régime pour
#: minimum +3,89. À 3,5 : zéro faux positif sur quarante, cent pour cent
#: de détection. Voir `calibration_concentration`.
CONCENTRATION_Z = 3.5


# ══════════════════════════════════════════════════════════════════════
#  Les deux colonnes
# ══════════════════════════════════════════════════════════════════════


@dataclass(frozen=True, eq=False)
class ForecastSeries:
    """
    Ce qu'un client peut effectivement fournir, et rien de plus.

    `predicted` est la volatilité annoncée **avant** chaque période, en
    magnitude positive et à la **même échelle temporelle** que
    `realised`. `realised` porte les rendements signés — une perte est
    négative.

    La validation se fait à la construction, et elle est sévère : une
    série de prévisions incohérente ne doit pas pouvoir exister, parce
    que tout ce qui est calculé dessus hériterait de l'incohérence sans
    la signaler.
    """

    predicted: np.ndarray
    realised: np.ndarray
    label: str = ""
    periods_per_year: int = TRADING_DAYS_PER_YEAR
    #: `compare=False` serait inutile : cette classe définit son propre
    #: `__eq__`, parce qu'elle porte des tableaux numpy (séance 15).
    index: pd.DatetimeIndex | None = None

    def __post_init__(self) -> None:
        p = np.asarray(self.predicted, dtype=float).ravel()
        r = np.asarray(self.realised, dtype=float).ravel()
        object.__setattr__(self, "predicted", p)
        object.__setattr__(self, "realised", r)

        if p.shape != r.shape:
            raise ValueError(
                f"les deux colonnes doivent avoir la même longueur : "
                f"{p.size} prévisions contre {r.size} réalisations. Un "
                f"décalage d'une ligne est l'erreur la plus fréquente de "
                f"cet exercice, et elle décale toute la causalité."
            )
        if p.size < MIN_PERIODES:
            raise InsufficientData(
                n_obs=int(p.size),
                n_required=MIN_PERIODES,
                what=(
                    f"validation d'un modèle externe (à α = 2,5 %, "
                    f"{p.size} périodes ne donnent que "
                    f"{p.size * LEVEL_FRTB:.0f} dépassements attendus)"
                ),
            )
        if not np.isfinite(p).all():
            raise ValueError(
                f"{int((~np.isfinite(p)).sum())} prévision(s) manquante(s) "
                "ou infinie(s). Un trou dans un chemin de prévisions doit "
                "être expliqué par le client, pas écarté par le validateur : "
                "c'est souvent une période où le modèle n'a pas tourné, et "
                "c'est en soi une constatation de validation."
            )
        if not np.isfinite(r).all():
            raise ValueError(
                f"{int((~np.isfinite(r)).sum())} réalisation(s) manquante(s)."
            )
        if (p <= 0.0).any():
            raise ValueError(
                f"{int((p <= 0.0).sum())} prévision(s) de volatilité nulle(s) "
                "ou négative(s). La convention est la MAGNITUDE POSITIVE."
            )

        # ---- le garde-fou d'échelle ----
        dispersion = float(np.sqrt(np.mean(r**2)))
        annonce = float(np.mean(p))
        if annonce <= 0.0:
            raise ValueError("volatilité annoncée moyenne nulle")
        rapport = dispersion / annonce
        if not (ECHELLE_MIN <= rapport <= ECHELLE_MAX):
            suspect = ""
            racine = math.sqrt(self.periods_per_year)
            if abs(rapport - 1.0 / racine) < 0.3 / racine:
                suspect = (
                    f" Le rapport vaut environ 1/√{self.periods_per_year} : "
                    "les prévisions sont probablement ANNUALISÉES alors que "
                    "les réalisations sont par période."
                )
            elif abs(rapport - racine) < 0.3 * racine:
                suspect = (
                    f" Le rapport vaut environ √{self.periods_per_year} : "
                    "les réalisations sont probablement annualisées alors "
                    "que les prévisions sont par période."
                )
            raise ValueError(
                f"incohérence d'échelle : la dispersion réalisée vaut "
                f"{rapport:.3g} fois la volatilité annoncée, hors de "
                f"[{ECHELLE_MIN}, {ECHELLE_MAX}].{suspect} Les deux colonnes "
                "doivent être à la même échelle temporelle. Ce n'est pas un "
                "modèle mauvais, c'est une erreur d'unité — et un rapport de "
                "validation faux est pire qu'un rapport absent."
            )

    def __eq__(self, autre: object) -> bool:
        if autre.__class__ is not self.__class__:
            return NotImplemented
        return value_equal(self, autre)

    def __len__(self) -> int:
        return int(self.predicted.size)

    @property
    def standardised(self) -> np.ndarray:
        """z_t = r_t / σ̂_t — les résidus standardisés."""
        quotient: np.ndarray = self.realised / self.predicted
        return quotient

    @property
    def window(self) -> tuple[str, str]:
        if self.index is not None and len(self.index) == len(self):
            return (str(self.index[0].date()), str(self.index[-1].date()))
        return ("période 0", f"période {len(self) - 1}")

    def __str__(self) -> str:
        nom = self.label or "modèle externe"
        return f"{nom} : {len(self)} périodes, {self.window[0]} → {self.window[1]}"


# ══════════════════════════════════════════════════════════════════════
#  Le détecteur d'anticipation
# ══════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class AnticipationProbe:
    """
    Ce que le détecteur a trouvé, et ce qu'il ne prouve pas.

    `excess` est la grandeur qui décide : la corrélation entre σ̂ₜ et
    |rₜ| — la période que la prévision ANNONCE — moins celle entre σ̂ₜ et
    |rₜ₋₁| — la période qu'elle a OBSERVÉE.

    Une prévision honnête a été construite à partir de rₜ₋₁ et ne connaît
    pas rₜ. Elle doit donc corréler **plus** avec le passé qu'avec ce
    qu'elle prédit, et l'excès doit être négatif. Un excès positif
    signifie que la prévision en sait plus sur la période qu'elle annonce
    que sur celle qu'elle a vue, ce qui n'arrive que par fuite.
    """

    corr_announced: float
    corr_observed: float
    signal: float
    excess_sd: float
    n_obs: int
    n_boot: int

    @property
    def excess(self) -> float:
        return self.corr_announced - self.corr_observed

    @property
    def z(self) -> float:
        """L'excès rapporté à son propre écart-type d'échantillonnage."""
        if not (self.excess_sd > 0.0) or not math.isfinite(self.excess):
            return math.nan
        return self.excess / self.excess_sd

    @property
    def blind(self) -> bool:
        """
        Vrai quand la prévision ne porte pas assez de signal pour que le
        détecteur voie quoi que ce soit.
        """
        return not (abs(self.corr_announced) >= SIGNAL_MIN) or not math.isfinite(
            self.corr_announced
        )

    @property
    def verdict(self) -> str:
        if self.blind or not math.isfinite(self.z):
            return INAPPLICABLE
        if self.z > 2.33:  # unilatéral à 1 %
            return REJETE
        if self.z > 1.64:  # unilatéral à 5 %
            return SURVEILLANCE
        return VALIDE

    @property
    def detail(self) -> str:
        if self.blind:
            return (
                f"AVEUGLE : la volatilité annoncée ne corrèle qu'à "
                f"{self.corr_announced:+.3f} avec l'amplitude réalisée, sous "
                f"le seuil de {SIGNAL_MIN:.2f}. Une prévision presque plate "
                "ne laisse aucune trace à chercher — ce n'est pas un blanchiment, "
                "c'est une absence de mesure."
            )
        return (
            f"corr(σ̂ₜ, |rₜ| annoncé) = {self.corr_announced:+.3f} contre "
            f"corr(σ̂ₜ, |rₜ₋₁| observé) = {self.corr_observed:+.3f} → excès "
            f"{self.excess:+.3f} ± {self.excess_sd:.3f}, z = {self.z:+.2f}"
        )


def anticipation_probe(
    series: ForecastSeries,
    *,
    n_boot: int = ANTICIPATION_BOOTSTRAP,
    block: int = 21,
    seed: int = 0,
) -> AnticipationProbe:
    """
    Cherche la signature d'une prévision qui a vu sa propre période.

    ⚠️ CE QUE CE TEST EST, ET CE QU'IL N'EST PAS

    Ce n'est **pas** l'audit de causalité de la séance 8. Celui-là
    corrompt le futur et rejoue le modèle ; il prouve. Ici le modèle
    n'est pas réexécutable, donc on ne prouve rien : on cherche une
    trace. Ne rien trouver n'innocente personne.

    LE RAISONNEMENT

    Une prévision σ̂ₜ a été construite à partir de rₜ₋₁ et du passé. Elle
    a donc **vu** |rₜ₋₁| et elle **annonce** |rₜ|. Comme la volatilité est
    groupée, elle corrèle avec les deux — mais elle doit corréler plus
    avec celle qu'elle a vue :

        corr(σ̂ₜ, |rₜ₋₁|)  ≥  corr(σ̂ₜ, |rₜ|)

    Si l'inégalité s'inverse, la prévision en sait plus sur la période
    qu'elle annonce que sur celle qu'elle a observée. Cela n'arrive pas
    par hasard.

    Les deux corrélations utilisent **la même série σ̂**, et c'est
    délibéré : le lissage de la prévision affecte les deux termes de la
    même façon et s'annule dans la différence.

    ⚠️ DEUX MESURES QUI ONT CORRIGÉ CE TEST, ET IL FAUT LES CONNAÎTRE

    **Première écriture, réfutée.** Je comparais σ̂ₜ à σ̂ₜ₊₁ sur la même
    cible, en raisonnant que σ̂ₜ₊₁ « connaît mieux » rₜ. Mesure : les deux
    formulations donnent le **même nombre à la troisième décimale**, parce
    qu'un estimateur à fenêtre glissante partage presque toutes ses
    observations d'une date à l'autre. Je croyais corriger le test ; je
    l'avais réécrit à l'identique.

    **Second défaut : un seuil fixe là où il fallait une loi.** Mesuré
    sur un GARCH, l'excès vaut −0,03 à −0,19 pour une prévision honnête
    et +0,06 à +0,10 pour une fuite franche. Ces magnitudes sont petites,
    et un seuil en dur les sépare mal. L'excès est donc comparé à **son
    propre écart-type d'échantillonnage**, obtenu par bootstrap par
    blocs — blocs, parce que les trois séries sont autocorrélées et que
    des tirages indépendants sous-estimeraient la dispersion. C'est la
    quatrième fois que ce projet apprend cette leçon ; voir la séance 14.

    ⚠️ SA PUISSANCE, MESURÉE — ET ELLE EST FAIBLE

    Il faut la connaître avant de s'appuyer sur un verdict VALIDÉ. Douze
    graines, 2 500 périodes, une prévision honnête à fenêtre de 60 jours
    mélangée à une part croissante de « volatilité réalisée des 21
    périodes à venir » :

        part de fuite     z moyen     détecté
             0 %          −5,06        0/12      ← aucun faux positif
             5 %          −4,36        0/12
            10 %          −3,56        0/12
            20 %          −1,70        0/12
            30 %          +0,40        0/12
            50 %          +4,42       11/12

    **Le détecteur ne voit la fuite qu'au-delà d'environ 40 % de
    contamination.** Une prévision honnête à 80 % passe sans alerte. Il
    attrape la négligence grossière — un modèle ajusté sur tout
    l'échantillon, une colonne décalée — et il est aveugle à la fuite
    fine.

    Ce que le tableau montre aussi : une prévision honnête a un z
    franchement **négatif**, pas voisin de zéro. La fuite se manifeste
    d'abord comme une *remontée vers zéro*, bien avant de passer
    positif. Un test comparant z à la loi attendue pour un
    prévisionniste honnête de même lissage serait nettement plus
    puissant — mais le lissage est inconnu, et c'est précisément le
    biais que la formulation actuelle élimine. Le compromis est assumé
    et il est documenté.
    """
    sigma = series.predicted
    amplitude = np.abs(series.realised)
    if sigma.size < block * 3:
        raise InsufficientData(
            n_obs=int(sigma.size),
            n_required=block * 3,
            what="détecteur d'anticipation (bootstrap par blocs)",
        )

    #: Décalés d'un cran : σ̂ₜ annonce |rₜ| et a observé |rₜ₋₁|.
    s = sigma[1:]
    annonce = amplitude[1:]
    observe = amplitude[:-1]

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        if a.size < 2 or a.std() == 0.0 or b.std() == 0.0:
            return math.nan
        return float(np.corrcoef(a, b)[0, 1])

    def _exces(idx: np.ndarray) -> float:
        return _corr(s[idx], annonce[idx]) - _corr(s[idx], observe[idx])

    n = s.size
    tous = np.arange(n)
    c_annonce = _corr(s, annonce)
    c_observe = _corr(s, observe)

    # ---- la loi de l'excès, par blocs ----
    rng = np.random.default_rng(seed)
    n_blocs = max(1, n // block)
    departs = np.arange(0, n - block + 1)
    tirages = np.empty(n_boot)
    for i in range(n_boot):
        choisis = rng.choice(departs, size=n_blocs, replace=True)
        idx = np.concatenate([np.arange(d, d + block) for d in choisis])
        tirages[i] = _exces(idx)
    valides = tirages[np.isfinite(tirages)]
    sd = float(valides.std(ddof=1)) if valides.size >= 20 else math.nan

    return AnticipationProbe(
        corr_announced=c_annonce,
        corr_observed=c_observe,
        signal=abs(c_annonce) if math.isfinite(c_annonce) else math.nan,
        excess_sd=sd,
        n_obs=int(tous.size),
        n_boot=int(valides.size),
    )


# ══════════════════════════════════════════════════════════════════════
#  Le diagnostic de concentration, détaché du moteur de backtest
# ══════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class ConcentrationDiagnosis:
    """
    L'écart de calibration est-il uniforme, ou concentré sur les
    périodes agitées ?

    Les deux appellent des remèdes opposés : un biais uniforme se
    corrige par un facteur d'échelle, un retard de régime non — il faut
    changer d'estimateur.

    `gap` est la grandeur qui décide : la calibration hors des périodes
    agitées **moins** la calibration globale. `gap_null_sd` est
    l'écart-type de cette même grandeur sous l'hypothèse que la
    prévision est parfaitement calibrée. Voir
    `calibration_concentration` pour la raison, qui est une erreur que
    ce projet a commise pendant huit séances.
    """

    overall: float
    calm: float
    variance_share: float
    period_share: float
    n_windows: int
    gap_null_mean: float
    gap_null_sd: float
    n_sim: int

    @property
    def gap(self) -> float:
        return self.calm - self.overall

    @property
    def z(self) -> float:
        """L'écart rapporté à ce qu'une prévision parfaite produirait."""
        if not (self.gap_null_sd > 0.0):
            return math.nan
        return (self.gap - self.gap_null_mean) / self.gap_null_sd

    @property
    def concentrated(self) -> bool:
        return math.isfinite(self.z) and self.z > CONCENTRATION_Z

    def __str__(self) -> str:
        pct = round(self.period_share * 100)
        tete = (
            f"calibration globale {self.overall:.2f} · "
            f"hors des {pct} % périodes agitées {self.calm:.2f} · "
            f"écart {self.gap:+.3f} contre {self.gap_null_mean:+.3f} "
            f"± {self.gap_null_sd:.3f} attendu d'une prévision parfaite "
            f"(z = {self.z:+.2f})"
        )
        if self.concentrated:
            return (
                f"{tete} → écart CONCENTRÉ au-delà de ce que le régime seul "
                "explique. Le modèle n'est pas biaisé, il est EN RETARD sur "
                "les changements de régime. Aucun facteur correctif ne répare "
                "cela — il faut un estimateur qui réagit."
            )
        return (
            f"{tete} → écart compatible avec une prévision bien calibrée sur "
            "un marché à volatilité groupée. Tout biais global visible est "
            "UNIFORME et peut se corriger par un facteur d'échelle."
        )


def _calibration_par_fenetre(
    predicted: np.ndarray, realised: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Volatilité annoncée et réalisée, une valeur par fenêtre."""
    k = predicted.size // window
    p = np.empty(k)
    r = np.empty(k)
    for i in range(k):
        t = slice(i * window, (i + 1) * window)
        p[i] = float(np.sqrt(np.mean(predicted[t] ** 2)))
        r[i] = float(np.sqrt(np.mean(realised[t] ** 2)))
    return p, r


def _ecart_calibration(
    p: np.ndarray, r: np.ndarray, quantile: float
) -> tuple[float, float, float]:
    """Rend (global, calme, part de variance des fenêtres agitées)."""
    seuil = float(np.quantile(r, 1.0 - quantile))
    agitee = r > seuil
    calme = ~agitee

    def rapport(masque: np.ndarray) -> float:
        if not masque.any():
            return math.nan
        return float(
            math.sqrt(float(np.mean(p[masque] ** 2)))
            / math.sqrt(float(np.mean(r[masque] ** 2)))
        )

    part = float(np.sum(r[agitee] ** 2) / np.sum(r**2)) if agitee.any() else math.nan
    return rapport(np.ones(r.size, dtype=bool)), rapport(calme), part


def calibration_concentration(
    series: ForecastSeries,
    *,
    window: int = 21,
    quantile: float = 0.10,
    n_sim: int = 400,
    seed: int = 0,
) -> ConcentrationDiagnosis:
    """
    Le diagnostic de la séance 9, corrigé de deux artefacts qu'il
    portait depuis huit séances.

    ⚠️ PREMIER ARTEFACT : DEUX AGRÉGATIONS DIFFÉRENTES DES DEUX CÔTÉS

    La version de `backtest.calibration_diagnosis` compare
    `moyenne(prédite)` à `√(moyenne(variance réalisée))`. Sa propre
    docstring met en garde contre ce mélange — et elle le commet. Par
    l'inégalité de Jensen, `√(moyenne des variances) ≥ moyenne des
    écarts-types`, donc **le rapport est inférieur à 1 dès que la
    volatilité bouge, même pour une prévision parfaite**, et d'autant
    plus que les régimes diffèrent.

    Mesuré : sur un oracle conditionnel dont le biais vaut exactement 1
    par construction, la version précédente annonçait une calibration
    globale de **0,944**. Les deux côtés sont désormais agrégés en
    variance.

    ⚠️ SECOND ARTEFACT, ET C'EST LE PLUS GRAVE : UN SEUIL QUI MESURE LE
    MARCHÉ ET L'IMPUTE AU MODÈLE

    La règle était « concentré si la part de variance des périodes
    agitées dépasse 2,5 fois leur part en nombre ». Or le décile le plus
    agité d'un marché à volatilité groupée porte **toujours** environ un
    tiers de la variance : c'est une propriété du regroupement de
    volatilité, pas du modèle qu'on juge.

    Mesuré sur trente trajectoires : l'oracle parfait était déclaré
    « CONCENTRÉ » **97 % du temps**, et sa calibration « hors tempête »
    sortait 0,064 au-dessus de sa calibration globale — alors qu'il n'a
    aucun retard de régime.

    Et il y a une seconde cause à cet écart : les fenêtres agitées sont
    sélectionnées sur la volatilité **réalisée**, qui est elle-même une
    estimation bruitée sur vingt et une observations. Sélectionner sur
    une mesure bruitée garantit un biais de régression vers la moyenne.

    LA CORRECTION

    L'écart observé est comparé à **ce qu'une prévision parfaitement
    calibrée produirait sur le chemin σ̂ du client**. On simule : sous
    H₀, z_t = r_t/σ̂_t est de moyenne quadratique 1, donc on retire des
    z*, on reconstruit r* = σ̂·z*, et on recalcule l'écart. La loi ainsi
    obtenue tient compte du regroupement de volatilité propre à ces
    données-là, parce qu'elle réutilise leur σ̂.

    C'est la cinquième fois que ce projet remplace un seuil fixe par une
    loi. La leçon ne s'apprend visiblement pas d'un coup.

    ⚠️ CE QUE LA NULLE NE CAPTURE PAS, ET IL FAUT LE SAVOIR

    Le z d'un oracle parfait n'est **pas** centré sur zéro : mesuré sur
    quarante trajectoires, sa moyenne vaut **+0,93** et son maximum
    +3,27. La nulle est donc légèrement trop étroite, parce que
    rééchantillonner les z de façon indépendante détruit toute
    persistance restante dans z² — ce qu'un GARCH n'a pas en théorie
    mais qu'un échantillon fini porte toujours un peu.

    Le seuil de `CONCENTRATION_Z` = 3,5 absorbe ce biais résiduel, et il
    a été **mesuré** plutôt que choisi :

        seuil   faux positifs   détection d'un vrai retard
          2,0        10 %                 100 %
          2,5         8 %                 100 %
          3,0         2 %                 100 %
          3,5         0 %                 100 %
          5,0         0 %                  95 %

    La colonne « détection » porte sur un retard franc — une fenêtre
    d'estimation de 250 jours. La puissance contre un retard plus léger
    n'a pas été mesurée, et tant qu'elle ne l'est pas, un verdict
    « UNIFORME » ne doit pas être lu comme « aucun retard ».
    """
    n = len(series)
    k = n // window
    if k < 10:
        raise InsufficientData(
            n_obs=k,
            n_required=10,
            what=f"diagnostic de concentration (fenêtres de {window} périodes)",
        )

    p, r = _calibration_par_fenetre(series.predicted, series.realised, window)
    global_, calme, part = _ecart_calibration(p, r, quantile)
    if not (math.isfinite(global_) and math.isfinite(calme)):
        raise InsufficientData(
            n_obs=k,
            n_required=k + 1,
            what="diagnostic de concentration (aucune séparation calme/agitée)",
        )

    # ---- la loi de l'écart sous « prévision parfaitement calibrée » ----
    z = series.standardised
    z = z[np.isfinite(z)]
    z = z / math.sqrt(float(np.mean(z**2)))  # moyenne quadratique exactement 1
    rng = np.random.default_rng(seed)
    utilisable = series.predicted[: k * window]
    ecarts = np.empty(n_sim)
    for i in range(n_sim):
        faux = utilisable * rng.choice(z, size=utilisable.size, replace=True)
        pp, rr = _calibration_par_fenetre(utilisable, faux, window)
        g, c, _ = _ecart_calibration(pp, rr, quantile)
        ecarts[i] = c - g
    bons = ecarts[np.isfinite(ecarts)]

    return ConcentrationDiagnosis(
        overall=global_,
        calm=calme,
        variance_share=part,
        period_share=float(quantile),
        n_windows=k,
        gap_null_mean=float(bons.mean()) if bons.size else math.nan,
        gap_null_sd=float(bons.std(ddof=1)) if bons.size >= 20 else math.nan,
        n_sim=int(bons.size),
    )


# ══════════════════════════════════════════════════════════════════════
#  Le rapport
# ══════════════════════════════════════════════════════════════════════


def _verdict_queue_externe(
    series: ForecastSeries,
    *,
    alpha: float,
    shape: TailShape,
    warmup: int,
    n_sim: int,
) -> Finding:
    """
    Backtest d'ES sur des prévisions externes.

    Même décomposition qu'à la séance 16 — la FORME et le NIVEAU — et
    même discipline causale : la forme de queue est ajustée sur les
    résidus **antérieurs** à chaque date notée, jamais sur l'ensemble.
    """
    sujet = series.label or "modèle externe"
    z = series.standardised
    n = z.size
    if n <= warmup:
        return Finding(
            "queue",
            sujet,
            INAPPLICABLE,
            f"aucune période notée : la chauffe exige {warmup} résidus et "
            f"la série n'en fournit que {n}",
        )

    # La forme est réajustée une fois par mois boursier, comme le
    # rapport interne — réajuster chaque jour coûte cher et ne change
    # rien à un paramètre estimé sur mille points.
    pas = 21
    var_m = np.empty(n - warmup)
    es_m = np.empty(n - warmup)
    nus: list[float] = []
    derniere = None
    for depart in range(warmup, n, pas):
        fin = min(depart + pas, n)
        try:
            forme = shape.fit(z[:depart], alpha)  # ← depart EXCLU. Causalité.
        except (InsufficientData, ValueError):
            if derniere is None:
                return Finding(
                    "queue",
                    sujet,
                    INAPPLICABLE,
                    f"la forme de queue ne s'ajuste pas sur {depart} résidus",
                )
            forme = derniere
        derniere = forme
        if math.isfinite(forme.parameter):
            nus.append(forme.parameter)
        var_m[depart - warmup : fin - warmup] = forme.var_multiple
        es_m[depart - warmup : fin - warmup] = forme.es_multiple

    if derniere is None:
        return Finding("queue", sujet, INAPPLICABLE, "aucune forme ajustée")

    sigma = series.predicted[warmup:]
    realises = series.realised[warmup:]
    residus = z[warmup:]

    nulle: StandardizedNull
    if math.isfinite(derniere.parameter):
        nulle = (
            GaussianNull()
            if derniere.parameter >= NU_PLAFOND_PARAMETRIQUE
            else StudentTNull(derniere.parameter)
        )
    else:
        base = z[:warmup]
        nulle = EmpiricalNull(base[np.isfinite(base)])

    try:
        prevision = TailForecast(
            var=sigma * var_m,
            es=sigma * es_m,
            alpha=alpha,
            method=f"{sujet}, forme {shape.name}",
        )
        resultat = acerbi_szekely(
            realises, prevision, null=nulle, n_sim=n_sim, check_ratio=False
        )
    except (InsufficientData, ValueError) as exc:
        return Finding("queue", sujet, INAPPLICABLE, str(exc))

    verdict = REJETE if resultat.rejected else VALIDE
    nu = f", ν≈{float(np.mean(nus)):.1f}" if nus else ""
    return Finding(
        "queue",
        sujet,
        verdict,
        f"forme {shape.name}{nu} · Z₂ = {resultat.statistic:+.3f} vs "
        f"{resultat.critical_value:+.3f} · {resultat.n_breaches} "
        f"dépassements pour {resultat.expected_breaches:.0f} attendus "
        f"sur {residus.size} périodes notées",
    )


def validate_forecasts(
    series: ForecastSeries,
    *,
    alpha: float = LEVEL_FRTB,
    shape: TailShape | None = None,
    block_size: int = 21,
    materiality: float = MATERIALITY_DEFAULT,
    warmup: int = WARMUP_DEFAUT,
    n_sim: int = 4000,
    concentration_window: int = 21,
) -> ValidationReport:
    """
    Le rapport de validation d'un modèle qu'on ne possède pas.

    Fait tourner sur deux colonnes tout ce que le moteur sait faire sans
    connaître le modèle : la statistique de biais avec son intervalle par
    blocs, le diagnostic de concentration, le backtest d'Expected
    Shortfall à forme ajustée causalement, et le détecteur
    d'anticipation.

    Rend le même `ValidationReport` que `build_report`, donc `table()`,
    `verdict_for`, `binding_instrument` et `to_html()` fonctionnent sans
    rien de plus.

    ⚠️ LA CAVEAT QUI CONDITIONNE TOUT LE RESTE est posée
    automatiquement : la causalité des prévisions fournies est une
    **hypothèse**, parce que le modèle n'est pas réexécutable. Le
    détecteur la sonde ; il ne la prouve pas. Un rapport qui tairait
    cela laisserait croire qu'elle a été vérifiée, et ce serait le genre
    de silence qui rassure à tort.
    """
    if shape is None:
        shape = StudentShape()

    sujet = series.label or "modèle externe"
    findings: list[Finding] = []
    caveats: list[str] = [
        "La CAUSALITÉ des prévisions fournies est une hypothèse, non une "
        "vérification : le modèle n'étant pas réexécutable, l'audit par "
        "corruption du futur (séance 8) est impossible. Le détecteur "
        "d'anticipation sonde cette hypothèse sans la prouver.",
        "Le PÉRIMÈTRE de ce rapport est la qualité PRÉDICTIVE des deux "
        "séries fournies. Il ne dit rien de la conception du modèle, de "
        "ses données d'entrée, ni de son usage — trois sujets qu'une "
        "validation E-23 complète doit couvrir séparément.",
    ]

    # ---- 1. Le niveau : la statistique de biais ----
    try:
        biais = bias_statistic(
            series.realised,
            series.predicted,
            block_size=block_size,
            materiality=materiality,
        )
        findings.append(
            Finding(
                "biais",
                sujet,
                biais.verdict,
                f"b = {biais.bias.value:.3f} "
                f"[{biais.bias.ci_low:.3f} — {biais.bias.ci_high:.3f}] "
                f"par blocs de {biais.block_size} · la formule classique "
                f"aurait dit {biais.naive_verdict} "
                f"[{biais.naive_ci[0]:.3f} — {biais.naive_ci[1]:.3f}] · "
                f"κ̂ = {biais.kurtosis:.1f}",
            )
        )
    except (InsufficientData, ValueError) as exc:
        findings.append(Finding("biais", sujet, INAPPLICABLE, str(exc)))

    # ---- 2. La queue : le backtest d'ES ----
    findings.append(
        _verdict_queue_externe(
            series, alpha=alpha, shape=shape, warmup=warmup, n_sim=n_sim
        )
    )

    # ---- 3. L'anticipation ----
    try:
        sonde = anticipation_probe(series)
        findings.append(
            Finding("anticipation", sujet, sonde.verdict, sonde.detail)
        )
        if sonde.verdict != VALIDE:
            caveats.append(
                "⚠️ Le détecteur d'anticipation a trouvé une trace : "
                f"{sonde.detail}. Une prévision qui connaît sa propre "
                "période flatte tous les autres instruments de ce rapport. "
                "À éclaircir avec le client AVANT de lire les verdicts "
                "ci-dessous."
            )
        causalite = f"sondée, non prouvée — {sonde.detail}"
    except (InsufficientData, ValueError) as exc:
        findings.append(Finding("anticipation", sujet, INAPPLICABLE, str(exc)))
        causalite = f"non sondable : {exc}"

    # ---- 4. La concentration ----
    try:
        concentration = str(
            calibration_concentration(series, window=concentration_window)
        )
    except (InsufficientData, ValueError) as exc:
        concentration = f"non mesurable : {type(exc).__name__}"

    return ValidationReport(
        universe=f"{sujet} — validation sur prévisions fournies",
        window=series.window,
        n_obs=len(series),
        n_assets=1,
        findings=tuple(findings),
        conflicts=(),
        data_caveats=tuple(caveats),
        causality=causalite,
        concentration=concentration,
        alpha=alpha,
    )


def forecasts_from_frame(
    frame: pd.DataFrame,
    *,
    predicted: str = "predicted",
    realised: str = "realised",
    label: str = "",
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> ForecastSeries:
    """
    Construit une série depuis un tableau à deux colonnes.

    C'est la porte d'entrée pour un client : un CSV, deux colonnes
    nommées, et le reste du moteur s'applique. Les lignes incomplètes
    sont **refusées** et non écartées silencieusement — un trou dans un
    chemin de prévisions est une constatation de validation, pas une
    nuisance de traitement.
    """
    for nom in (predicted, realised):
        if nom not in frame.columns:
            raise ValueError(
                f"colonne « {nom} » absente. Colonnes trouvées : "
                f"{', '.join(map(str, frame.columns))}"
            )
    manquantes = int(frame[[predicted, realised]].isna().any(axis=1).sum())
    if manquantes:
        raise ValueError(
            f"{manquantes} ligne(s) incomplète(s) dans le tableau. Les "
            "écarter changerait la causalité des périodes voisines ; "
            "demander au client ce qui s'est passé ces jours-là."
        )

    index = frame.index if isinstance(frame.index, pd.DatetimeIndex) else None
    return ForecastSeries(
        predicted=frame[predicted].to_numpy(dtype=float),
        realised=frame[realised].to_numpy(dtype=float),
        label=label,
        periods_per_year=periods_per_year,
        index=index,
    )


__all__ = [
    "ANTICIPATION_BOOTSTRAP",
    "ECHELLE_MAX",
    "ECHELLE_MIN",
    "MIN_PERIODES",
    "SIGNAL_MIN",
    "AnticipationProbe",
    "ConcentrationDiagnosis",
    "ForecastSeries",
    "anticipation_probe",
    "calibration_concentration",
    "forecasts_from_frame",
    "validate_forecasts",
]
