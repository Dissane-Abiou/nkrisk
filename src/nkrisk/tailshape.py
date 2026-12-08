"""
La forme de la queue, déclarée par le modèle et non imposée par le test.

POURQUOI CE MODULE EXISTE
-------------------------
Le premier rapport de validation sur de vraies données, à la séance 14,
a rejeté les quatre modèles de covariance sur leur queue. Tous les
quatre, pour la même raison — et cette raison n'était aucun d'eux.

`report._verdict_queue` imposait à chaque modèle une queue GAUSSIENNE :

    VaR = σ̂ · 1,96        ES = VaR · 1,193

Sur onze ans de TSX et NYSE, le rapport ES/VaR réalisé des résidus vaut
**1,79**. Les quatre annonçaient donc la même forme fausse, et le test
rejetait cette forme — pas la qualité de leur covariance. La colonne ne
discriminait rien.

Ce module laisse chaque modèle déclarer sa propre forme, ajustée sur ses
propres résidus.

⚠️ CE QUE L'AJUSTEMENT NE RÉPARE PAS, ET IL FAUT LE LIRE AVANT DE S'EN
SERVIR

Sur ces mêmes données réelles, la forme ajustée trouve ν ≈ 4 et annonce
1,43. Elle ne comble donc que 40 % de l'écart jusqu'à 1,79, et la
composante FORME du rapport rejette encore les quatre modèles.

La raison n'est pas que le marché ait une queue plus lourde qu'une t(4).
C'est que les résidus z = r/σ̂ ne sont **pas homoscédastiques** quand σ̂
est en retard : sur ces données, l'écart-type annuel de z va de 0,74 en
2019 à 2,86 en 2020. Mettre onze ans d'un tel mélange en commun produit
une queue épaisse par construction, quelle que soit la queue
conditionnelle — et une restandardisation causale par la volatilité
locale des résidus ramène le rapport de 1,79 à 1,33.

Autrement dit la composante FORME hérite du défaut de NIVEAU, et les
deux composantes que la séance 14 a déclarées séparables ne le sont pas
sur un vrai marché. Les univers simulés ne l'ont pas montré parce que σ̂
y suit la vérité de près. Le mécanisme est verrouillé par
`test_un_melange_dechelles_gaussiennes_a_une_queue_epaisse` et
`test_une_bouffee_de_volatilite_fait_rejeter_la_FORME` ; la correction
n'est pas écrite.

CE QUE « FORME » VEUT DIRE, ET POURQUOI C'EST SÉPARABLE
--------------------------------------------------------
Une prévision de queue se décompose en deux facteurs indépendants :

    VaR_t = σ̂_t · m_VaR(α)        ES_t = σ̂_t · m_ES(α)

σ̂_t est le NIVEAU — ce que le modèle de covariance produit, et qui
change à chaque date. Les multiplicateurs m sont la FORME — ce que la
loi des résidus standardisés impose, et qui ne dépend pas du niveau.

Cette séparation n'est pas une commodité : c'est elle qui rend la
séance possible. Les multiplicateurs se lisent sur les résidus
r_s/σ̂_s, qui sont disponibles dès que s est passé, sans rien recalculer
du modèle de covariance. L'ajustement de forme ne crée donc aucune
circularité avec l'estimation du niveau.

UN FAIT À CONNAÎTRE AVANT DE LIRE LA SUITE
-------------------------------------------
À α = 2,5 %, en passant d'une gaussienne à une Student à 3 degrés de
liberté :

    la VaR change de  −6,3 %
    l'ES  change de  +24,5 %

**La VaR est presque aveugle à l'épaisseur de queue à ce niveau.** Le
quantile d'une loi à queue lourde est même plus PETIT que celui d'une
gaussienne de même variance, parce que la masse partie dans les
extrêmes doit bien venir de quelque part.

C'est exactement l'argument de Bâle pour remplacer la VaR par l'ES dans
FRTB, et c'est aussi pourquoi toute l'information de forme de ce module
vit dans le multiplicateur d'ES.

LES TROIS FORMES
----------------
**`GaussianShape`** — le témoin. Aucun ajustement, c'est le comportement
d'avant cette séance. Conservé pour mesurer ce que les autres apportent.

**`StudentShape`** — ν ajusté par maximum de vraisemblance sur les
résidus, exactement comme `fit_decay` ajuste λ à la séance 11. Un seul
paramètre, donc estimable sur peu de points, et une famille dont la
queue est réglable continûment.

**`EmpiricalShape`** — le quantile et la moyenne de queue empiriques des
résidus. C'est la simulation historique filtrée : aucune forme supposée.
Sa limite est celle de la VaR historique de la séance 3 — une fenêtre
sans krach produit une forme sans krach.

⚠️ CAUSALITÉ. Ce module ne sait pas ce qu'est une date. C'est
l'appelant qui lui passe des résidus, et c'est à lui de ne passer que
ceux qui étaient connus. `report` le fait, et
`test_la_forme_ne_voit_jamais_le_futur` le vérifie par espionnage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from scipy import optimize, stats

from .types import InsufficientData

#: Degrés de liberté minimaux. En dessous de 2 la variance n'existe pas,
#: donc la standardisation à variance unité n'a plus de sens. On s'arrête
#: un peu au-dessus pour que l'optimisation reste numériquement sage.
NU_MIN = 2.1

#: Au-delà, la Student est indiscernable d'une gaussienne sur des
#: échantillons de taille réaliste. Plafonner évite à l'optimiseur de
#: partir à l'infini quand les données sont simplement normales.
NU_MAX = 100.0

#: Nombre minimal de résidus pour ajuster une forme. Un rapport de queue
#: s'estime sur les α·N points qui dépassent le quantile : à 2,5 %, deux
#: cent cinquante observations n'en donnent que six. C'est peu, et c'est
#: le minimum en dessous duquel ce module refuse de répondre plutôt que
#: de rendre un chiffre sans valeur.
MIN_OBS_DEFAUT = 250

#: Nombre maximal de résidus RÉCENTS utilisés pour ajuster la forme.
#:
#: Ce n'est pas qu'une économie. Sans plafond, la fenêtre grandit à
#: chaque date de décision et le coût total d'un rapport devient
#: quadratique — mesuré à la séance 16 : dix secondes contre deux pour
#: une forme non ajustée. Mais surtout, la forme de la queue d'un
#: marché n'est pas stationnaire sur dix ans : ajuster ν sur toute
#: l'histoire disponible mélange des régimes que rien n'oblige à se
#: ressembler. Une fenêtre glissante est le bon choix de modélisation,
#: et la rapidité vient par-dessus.
FIT_WINDOW_DEFAUT = 1000


@dataclass(frozen=True)
class ShapeEstimate:
    """
    Les deux multiplicateurs qui transforment une volatilité en queue.

        VaR = σ · var_multiple        ES = σ · es_multiple

    `parameter` porte le degré de liberté ajusté pour une Student, et
    `nan` pour les formes qui n'en ont pas. Il est là pour être lu dans
    un rapport : une forme ajustée dont on ne peut pas inspecter le
    paramètre est une boîte noire de plus.
    """

    var_multiple: float
    es_multiple: float
    alpha: float
    method: str
    n_obs: int
    parameter: float = math.nan

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 0.5):
            raise ValueError(
                f"alpha doit être dans (0, 0.5), reçu {self.alpha}"
            )
        if not (self.var_multiple > 0.0 and math.isfinite(self.var_multiple)):
            raise ValueError(
                f"var_multiple doit être fini et positif, reçu {self.var_multiple}"
            )
        if self.es_multiple < self.var_multiple:
            raise ValueError(
                f"es_multiple ({self.es_multiple:.6g}) < var_multiple "
                f"({self.var_multiple:.6g}) : l'ES est la moyenne des pertes "
                "qui dépassent la VaR, elle ne peut pas lui être inférieure"
            )

    @property
    def ratio(self) -> float:
        """ES/VaR — l'épaisseur de queue, indépendante du niveau."""
        return self.es_multiple / self.var_multiple

    def __str__(self) -> str:
        p = "" if math.isnan(self.parameter) else f", ν={self.parameter:.1f}"
        return (
            f"{self.method}{p} : VaR ×{self.var_multiple:.3f}, "
            f"ES ×{self.es_multiple:.3f} (rapport {self.ratio:.3f}, "
            f"n={self.n_obs})"
        )


@runtime_checkable
class TailShape(Protocol):
    """
    Septième usage du typage structurel dans ce projet.

    Une forme de queue est tout objet qui porte un nom et sait, à partir
    de résidus standardisés, produire les deux multiplicateurs.
    """

    @property
    def name(self) -> str: ...

    def fit(self, residuals: np.ndarray, alpha: float) -> ShapeEstimate: ...


# ══════════════════════════════════════════════════════════════════════
#  Gaussienne — le témoin
# ══════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class GaussianShape:
    """
    Forme gaussienne, sans aucun ajustement.

    C'est ce que faisait le rapport avant la séance 16, et c'est
    conservé pour une raison précise : sans témoin, on ne peut pas dire
    ce que l'ajustement apporte. `residuals` est ignoré — la forme ne
    dépend d'aucune donnée — mais la signature reste celle du Protocol,
    pour que les trois formes soient interchangeables.
    """

    name: str = "gaussienne"

    def fit(self, residuals: np.ndarray, alpha: float) -> ShapeEstimate:
        q = float(stats.norm.ppf(alpha))
        return ShapeEstimate(
            var_multiple=-q,
            es_multiple=float(stats.norm.pdf(q)) / alpha,
            alpha=alpha,
            method="gaussienne (non ajustée)",
            n_obs=int(np.asarray(residuals).size),
        )


# ══════════════════════════════════════════════════════════════════════
#  Student — ν par maximum de vraisemblance
# ══════════════════════════════════════════════════════════════════════


def _log_vraisemblance_student(nu: float, x: np.ndarray) -> float:
    """
    Log-vraisemblance de `x` sous une Student à ν degrés **remise à
    variance unité**.

    La remise à l'échelle est essentielle et c'est le piège de cette
    famille : une t(ν) brute a pour variance ν/(ν−2), donc faire varier
    ν sans corriger ferait varier le NIVEAU en même temps que la FORME.
    L'optimiseur choisirait alors ν pour ajuster la variance, pas la
    queue — et les résidus, déjà standardisés, n'ont rien à lui dire sur
    la variance.

    Avec x = s·T où s = √((ν−2)/ν), la densité de x est (1/s)·f_T(x/s).
    """
    s = math.sqrt((nu - 2.0) / nu)
    return float(np.sum(stats.t.logpdf(x / s, nu) - math.log(s)))


def fit_student_nu(
    residuals: np.ndarray, *, min_obs: int = MIN_OBS_DEFAUT
) -> float:
    """
    Ajuste le degré de liberté d'une Student standardisée, par maximum
    de vraisemblance.

    Rend `NU_MAX` quand les données ne distinguent pas la Student d'une
    gaussienne — c'est le bon comportement : à ν grand les deux lois
    coïncident, et forcer un ν fini inventerait une queue.

    Même procédé que `fit_decay` à la séance 11 : un paramètre, une
    vraisemblance, une optimisation bornée. La différence est que λ
    gouvernait la mémoire et ν gouverne la queue.
    """
    x = np.asarray(residuals, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if x.size < min_obs:
        raise InsufficientData(
            n_obs=int(x.size),
            n_required=min_obs,
            what="degré de liberté d'une Student (ajustement de forme)",
        )

    resultat = optimize.minimize_scalar(
        lambda nu: -_log_vraisemblance_student(nu, x),
        bounds=(NU_MIN, NU_MAX),
        method="bounded",
        # ⚠️ NE PAS RELÂCHER CETTE TOLÉRANCE POUR GAGNER DU TEMPS.
        # Essayé à la séance 16 : passer à 0,05 n'a fait gagner que 9 %
        # du temps d'un rapport et a dégradé l'estimation — ν = 8
        # devenait 6,65 au lieu de 7,4. Le coût n'est pas dans le
        # nombre d'itérations mais dans la TAILLE de la fenêtre
        # d'ajustement, traitée par `fit_window`.
        options={"xatol": 1e-3},
    )
    return float(resultat.x)


@dataclass(frozen=True)
class StudentShape:
    """
    Queue de Student, dont le degré de liberté est ajusté sur les
    résidus.

    Une famille à un seul paramètre, donc estimable sur peu de points —
    ce qui compte ici, puisque la forme doit être ajustée sur
    l'historique disponible à chaque date de décision et non sur tout
    l'échantillon.
    """

    min_obs: int = MIN_OBS_DEFAUT
    fit_window: int = FIT_WINDOW_DEFAUT
    name: str = "Student ajustée"

    def fit(self, residuals: np.ndarray, alpha: float) -> ShapeEstimate:
        x = np.asarray(residuals, dtype=float).ravel()[-self.fit_window :]
        nu = fit_student_nu(x, min_obs=self.min_obs)
        var_m, es_m = student_multiples(nu, alpha)
        return ShapeEstimate(
            var_multiple=var_m,
            es_multiple=es_m,
            alpha=alpha,
            method=f"Student ajustée (ν={nu:.1f})",
            n_obs=int(x[np.isfinite(x)].size),
            parameter=nu,
        )


def student_multiples(nu: float, alpha: float) -> tuple[float, float]:
    """
    Multiplicateurs de VaR et d'ES d'une Student standardisée.

    Pour une t à ν degrés remise à variance 1, avec q = t_ν⁻¹(α) :

        VaR = −q · √((ν−2)/ν)
        ES  = [ f_ν(q)/α · (ν + q²)/(ν − 1) ] · √((ν−2)/ν)

    La seconde formule a été VÉRIFIÉE contre une simulation de trois
    millions de tirages à cinq valeurs de ν avant d'être écrite ici. La
    séance 13 a coûté trois réécritures de la perte de Fissler-Ziegel
    pour avoir fait confiance à la mémoire ; on ne recommence pas.
    """
    if not (nu > 2.0):
        raise ValueError(
            f"nu doit dépasser 2 pour que la variance existe, reçu {nu}"
        )
    echelle = math.sqrt((nu - 2.0) / nu)
    q = float(stats.t.ppf(alpha, nu))
    var_m = -q * echelle
    es_m = (float(stats.t.pdf(q, nu)) / alpha) * (nu + q**2) / (nu - 1.0)
    return var_m, es_m * echelle


# ══════════════════════════════════════════════════════════════════════
#  Empirique — simulation historique filtrée
# ══════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class EmpiricalShape:
    """
    Quantile et moyenne de queue empiriques des résidus standardisés.

    C'est la **simulation historique filtrée** : on garde la forme que
    les données ont montrée, sans supposer de famille. C'est le choix le
    plus honnête quand on a assez de points, et le plus fragile quand on
    n'en a pas — le multiplicateur d'ES repose sur les α·N observations
    qui dépassent le quantile, soit six points sur deux cent cinquante
    à α = 2,5 %.

    LIMITE À ASSUMER, et c'est celle de la VaR historique de la
    séance 3 : une fenêtre qui n'a pas vu de krach produit une forme
    sans krach. Le modèle annoncera alors une queue mince avec
    l'autorité apparente d'une mesure.
    """

    min_obs: int = MIN_OBS_DEFAUT
    fit_window: int = FIT_WINDOW_DEFAUT
    name: str = "empirique (historique filtrée)"

    def fit(self, residuals: np.ndarray, alpha: float) -> ShapeEstimate:
        x = np.asarray(residuals, dtype=float).ravel()[-self.fit_window :]
        x = x[np.isfinite(x)]
        if x.size < self.min_obs:
            raise InsufficientData(
                n_obs=int(x.size),
                n_required=self.min_obs,
                what="forme empirique de la queue",
            )

        seuil = float(np.quantile(x, alpha))
        if seuil >= 0.0:
            raise ValueError(
                f"le quantile {alpha:.1%} des résidus vaut {seuil:.4g} ≥ 0 : "
                "ces résidus ne ressemblent pas à des rendements centrés."
            )
        queue = x[x <= seuil]
        if queue.size == 0:  # pragma: no cover - impossible après le quantile
            raise InsufficientData(
                n_obs=0,
                n_required=1,
                what="queue empirique (aucun point sous le quantile)",
            )

        var_m = -seuil
        es_m = float(-queue.mean())
        # La moyenne de queue est toujours ≥ le quantile en magnitude,
        # mais l'égalité stricte arrive quand un seul point la compose.
        # `ShapeEstimate` refuserait es < var ; on ne corrige rien, on
        # laisse l'invariant parler.
        return ShapeEstimate(
            var_multiple=var_m,
            es_multiple=es_m,
            alpha=alpha,
            method=f"empirique ({queue.size} points de queue)",
            n_obs=int(x.size),
        )


# ══════════════════════════════════════════════════════════════════════
#  Choix par nom, pour les appelants qui viennent d'une configuration
# ══════════════════════════════════════════════════════════════════════

SHAPES: dict[str, TailShape] = {
    "gaussian": GaussianShape(),
    "student": StudentShape(),
    "empirical": EmpiricalShape(),
}


def get_shape(name: str) -> TailShape:
    """Résout un nom de forme, et refuse clairement l'inconnu."""
    try:
        return SHAPES[name]
    except KeyError:
        raise ValueError(
            f"forme de queue inconnue : {name!r}. "
            f"Disponibles : {', '.join(sorted(SHAPES))}."
        ) from None
