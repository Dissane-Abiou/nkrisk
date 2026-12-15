"""nkrisk — moteur de mesure de risque de portefeuille.

Principe directeur : aucune fonction ne retourne un nombre nu.
Tout retourne un `Estimate`, qui transporte son incertitude.

CE QUI EST PUBLIC
-----------------
**Ce qui est importable depuis `nkrisk` directement est l'API
publique.** Ce qui exige d'importer un sous-module —
`nkrisk.report.SEVERITE`, `nkrisk.validation.MIN_BLOCKS` — est un
détail d'implémentation et peut changer sans préavis. Les noms
préfixés d'un `_` ne sont jamais publics, où qu'ils soient.

**Tant que la version majeure est `0`, aucune API n'est garantie.** La
politique complète, avec les trois engagements que le projet tient
malgré tout, est dans `CHANGELOG.md`. Toute rupture y est écrite avec
sa note de migration ; une rupture non documentée est un bogue.
"""

#: Version du paquet — LA SEULE SOURCE DE VÉRITÉ.
#:
#: `pyproject.toml` la lit ici (`dynamic = ["version"]`), donc les deux
#: ne peuvent pas diverger : il n'y a qu'un endroit à changer.
#:
#: ⚠️ CE N'EST PAS CE QUE J'AVAIS FAIT D'ABORD, ET C'ÉTAIT PIRE.
#:
#: La séance 15 avait remplacé la constante dupliquée par une lecture
#: de `importlib.metadata.version("nkrisk")`. L'intention était bonne —
#: supprimer la recopie — mais le résultat dépendait de l'environnement :
#: la fonction cherche un répertoire `.dist-info` sur `sys.path`, et
#: `sys.path` n'est pas le même sous `pytest` (qui ajoute `src/`) que
#: sous `python` nu. Sur une machine où une installation éditable avait
#: laissé d'anciennes métadonnées, `python -c` annonçait 0.1.0 pendant
#: que la suite de tests voyait 0.2.0 — et le test de cohérence passait
#: au vert.
#:
#: Un littéral ne peut pas faire ça. Remplacer une duplication par un
#: mécanisme introduit un mode de panne que la duplication n'avait pas.
__version__ = "0.4.0"

from .backtest import (
    BacktestResult,
    EqualWeight,
    LookaheadAudit,
    MinimumVariance,
    PredictsRisk,
    Probe,
    Strategy,
    detect_lookahead,
    walk_forward,
)
from .covariance import CovarianceEstimate, ledoit_wolf, sample_covariance
from .drawdown import (
    DrawdownEpisode,
    calmar_ratio,
    drawdown_curve,
    drawdown_episodes,
    expected_max_drawdown,
    max_drawdown,
    ulcer_index,
)
from .ewma import (
    DECAY_RISKMETRICS,
    DecayFit,
    effective_sample_size,
    ewma_covariance,
    ewma_volatility,
    ewma_weights,
    fit_decay,
    half_life,
)
from .external import (
    AnticipationProbe,
    ConcentrationDiagnosis,
    ForecastSeries,
    anticipation_probe,
    calibration_concentration,
    forecasts_from_frame,
    validate_forecasts,
)
from .factors import (
    FactorAttribution,
    FactorModel,
    FactorShock,
    InsufficientStructure,
    attribute_risk,
    marchenko_pastur_bounds,
    n_significant_factors,
    pca_factor_model,
)
from .portfolio import Portfolio, equal_weighted
from .report import (
    Conflict,
    Finding,
    ValidationReport,
    build_report,
)
from .returns import (
    TRADING_DAYS_PER_YEAR,
    annualized_mean_return,
    annualized_volatility,
    compound_annualize,
    geometric_return,
    log_returns,
    sharpe_ratio,
    simple_returns,
    volatility_drag,
)
from .risk import (
    RiskDecomposition,
    decompose_risk,
    equal_weights,
    minimum_variance_weights,
    portfolio_volatility,
)
from .selection import (
    DeflatedSharpe,
    deflated_sharpe_ratio,
    expected_maximum_sharpe,
    minimum_track_record_length,
)
from .shortfall import (
    LEVEL_FRTB,
    AcerbiSzekelyResult,
    EmpiricalNull,
    GaussianNull,
    StandardizedNull,
    StudentTNull,
    TailComparison,
    TailForecast,
    acerbi_szekely,
    compare_tail_models,
    fz_loss,
    rolling_tail_forecasts,
    tail_statistic,
)
from .stress import (
    CHOC_LIQUIDITE,
    CRISE_2008,
    DECORRELATION,
    HAUSSE_TAUX,
    SCENARIOS_STANDARD,
    Combined,
    CorrelationShock,
    PriceShock,
    Shock,
    StressResult,
    VolatilityShock,
    stress,
    stress_table,
)
from .tailshape import (
    EmpiricalShape,
    GaussianShape,
    ShapeEstimate,
    StudentShape,
    TailShape,
    fit_student_nu,
    get_shape,
    student_multiples,
)
from .types import Estimate, InsufficientData
from .validation import (
    INAPPLICABLE,
    REJETE,
    SURVEILLANCE,
    VALIDE,
    BiasTest,
    CovarianceModel,
    EwmaModel,
    FactorCovariance,
    LedoitWolfModel,
    ModelCard,
    ModelInventory,
    SampleModel,
    bias_statistic,
    build_inventory,
    validate_covariance_model,
    with_materiality,
)
from .var import (
    KupiecResult,
    TailRisk,
    cornish_fisher_var,
    historical_var,
    kupiec_test,
    parametric_var,
    subadditivity_counterexample,
)

__all__ = [
    "CHOC_LIQUIDITE",
    "CRISE_2008",
    "DECAY_RISKMETRICS",
    "DECORRELATION",
    "HAUSSE_TAUX",
    "INAPPLICABLE",
    "LEVEL_FRTB",
    "REJETE",
    "SCENARIOS_STANDARD",
    "SURVEILLANCE",
    "TRADING_DAYS_PER_YEAR",
    "VALIDE",
    "AcerbiSzekelyResult",
    "AnticipationProbe",
    "BacktestResult",
    "BiasTest",
    "Combined",
    "ConcentrationDiagnosis",
    "Conflict",
    "CorrelationShock",
    "CovarianceEstimate",
    "CovarianceModel",
    "DecayFit",
    "DeflatedSharpe",
    "DrawdownEpisode",
    "EmpiricalNull",
    "EmpiricalShape",
    "EqualWeight",
    "Estimate",
    "EwmaModel",
    "FactorAttribution",
    "FactorCovariance",
    "FactorModel",
    "FactorShock",
    "Finding",
    "ForecastSeries",
    "GaussianNull",
    "GaussianShape",
    "InsufficientData",
    "InsufficientStructure",
    "KupiecResult",
    "LedoitWolfModel",
    "LookaheadAudit",
    "MinimumVariance",
    "ModelCard",
    "ModelInventory",
    "Portfolio",
    "PredictsRisk",
    "PriceShock",
    "Probe",
    "RiskDecomposition",
    "SampleModel",
    "ShapeEstimate",
    "Shock",
    "StandardizedNull",
    "Strategy",
    "StressResult",
    "StudentShape",
    "StudentTNull",
    "TailComparison",
    "TailForecast",
    "TailRisk",
    "TailShape",
    "ValidationReport",
    "VolatilityShock",
    "acerbi_szekely",
    "annualized_mean_return",
    "annualized_volatility",
    "anticipation_probe",
    "attribute_risk",
    "bias_statistic",
    "build_inventory",
    "build_report",
    "calibration_concentration",
    "calmar_ratio",
    "compare_tail_models",
    "compound_annualize",
    "cornish_fisher_var",
    "decompose_risk",
    "deflated_sharpe_ratio",
    "detect_lookahead",
    "drawdown_curve",
    "drawdown_episodes",
    "effective_sample_size",
    "equal_weighted",
    "equal_weights",
    "ewma_covariance",
    "ewma_volatility",
    "ewma_weights",
    "expected_max_drawdown",
    "expected_maximum_sharpe",
    "fit_decay",
    "fit_student_nu",
    "forecasts_from_frame",
    "fz_loss",
    "geometric_return",
    "get_shape",
    "half_life",
    "historical_var",
    "kupiec_test",
    "ledoit_wolf",
    "log_returns",
    "marchenko_pastur_bounds",
    "max_drawdown",
    "minimum_track_record_length",
    "minimum_variance_weights",
    "n_significant_factors",
    "parametric_var",
    "pca_factor_model",
    "portfolio_volatility",
    "rolling_tail_forecasts",
    "sample_covariance",
    "sharpe_ratio",
    "simple_returns",
    "stress",
    "stress_table",
    "student_multiples",
    "subadditivity_counterexample",
    "tail_statistic",
    "ulcer_index",
    "validate_covariance_model",
    "validate_forecasts",
    "volatility_drag",
    "walk_forward",
    "with_materiality",
]
