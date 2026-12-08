"""
Tests des formes de queue ajustées (séance 16).

Quatre niveaux, plus un test de causalité par espionnage — parce que
tout l'intérêt de cette séance est que la forme soit ajustée sur le
PASSÉ, et qu'une forme ajustée sur tout l'échantillon serait pire que
la forme figée qu'elle remplace.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from conftest import univers_facteurs
from scipy import stats

from nkrisk.report import WARMUP_DEFAUT, _ratio_empirique, build_report
from nkrisk.tailshape import (
    MIN_OBS_DEFAUT,
    NU_MAX,
    EmpiricalShape,
    GaussianShape,
    ShapeEstimate,
    StudentShape,
    TailShape,
    fit_student_nu,
    get_shape,
    student_multiples,
)
from nkrisk.types import InsufficientData
from nkrisk.validation import REJETE, VALIDE, SampleModel

ALPHA = 0.025


def student(nu: float, n: int, graine: int) -> np.ndarray:
    """Tirages de Student remis à variance unité."""
    return stats.t.rvs(nu, size=n, random_state=graine) * math.sqrt((nu - 2) / nu)


# ══════════════════════════════════════════════════════════════════════
#  NIVEAU 1 — propriétés
# ══════════════════════════════════════════════════════════════════════


def test_les_multiplicateurs_de_student_concordent_avec_une_simulation():
    """
    LA FORMULE, VÉRIFIÉE CONTRE DES TIRAGES.

    La séance 13 a coûté trois réécritures de la perte de
    Fissler-Ziegel pour avoir fait confiance à la mémoire. Celle-ci
    compare la forme close à deux millions de tirages, à quatre valeurs
    de ν, avant de la croire.
    """
    for nu in (3.0, 4.0, 5.0, 8.0):
        var_m, es_m = student_multiples(nu, ALPHA)
        x = student(nu, 2_000_000, graine=11)
        seuil = float(np.quantile(x, ALPHA))
        assert var_m == pytest.approx(-seuil, rel=0.01), f"VaR à ν={nu}"
        assert es_m == pytest.approx(float(-x[x <= seuil].mean()), rel=0.01), (
            f"ES à ν={nu}"
        )


def test_la_queue_sepaissit_quand_nu_diminue():
    ratios = [
        student_multiples(nu, ALPHA)[1] / student_multiples(nu, ALPHA)[0]
        for nu in (30.0, 10.0, 5.0, 3.0)
    ]
    assert ratios == sorted(ratios)
    gauss = GaussianShape().fit(np.zeros(1), ALPHA)
    assert gauss.ratio < ratios[0]


def test_la_var_est_presque_aveugle_a_lepaisseur_de_queue():
    """
    LE RÉSULTAT QUI MOTIVE TOUTE LA SÉANCE, verrouillé.

    À α = 2,5 %, passer d'une gaussienne à une t(3) change la VaR de
    quelques pour cent — et dans le sens de la DIMINUTION — pendant que
    l'ES augmente de près d'un quart. C'est l'argument de Bâle pour
    FRTB, et c'est pourquoi l'information de forme vit dans l'ES.
    """
    g = GaussianShape().fit(np.zeros(1), ALPHA)
    v3, e3 = student_multiples(3.0, ALPHA)

    ecart_var = v3 / g.var_multiple - 1.0
    ecart_es = e3 / g.es_multiple - 1.0

    assert ecart_var < 0.0, "la VaR d'une queue lourde est PLUS PETITE"
    assert abs(ecart_var) < 0.10, "et elle bouge peu"
    assert ecart_es > 0.20, "l'ES, lui, bouge beaucoup"
    assert abs(ecart_es) > 3 * abs(ecart_var)


def test_la_forme_gaussienne_vaut_ses_valeurs_fermees():
    e = GaussianShape().fit(np.zeros(5), ALPHA)
    q = float(stats.norm.ppf(ALPHA))
    assert e.var_multiple == pytest.approx(-q, rel=1e-12)
    assert e.es_multiple == pytest.approx(float(stats.norm.pdf(q)) / ALPHA, rel=1e-12)
    assert e.ratio == pytest.approx(1.192778, rel=1e-5)
    assert math.isnan(e.parameter)


def test_une_forme_gaussienne_ignore_les_donnees():
    """
    Le témoin ne doit dépendre d'aucune donnée : c'est ce qui en fait
    un témoin. S'il bougeait, on ne saurait plus ce que l'ajustement
    apporte.
    """
    a = GaussianShape().fit(np.random.default_rng(0).standard_normal(500), ALPHA)
    b = GaussianShape().fit(student(3.0, 500, 1), ALPHA)
    assert a.var_multiple == b.var_multiple
    assert a.es_multiple == b.es_multiple


@pytest.mark.parametrize(
    ("kwargs", "motif"),
    [
        ({"alpha": 0.0}, "alpha"),
        ({"alpha": 0.9}, "alpha"),
        ({"var_multiple": -1.0}, "var_multiple"),
        ({"var_multiple": math.inf}, "var_multiple"),
        ({"es_multiple": 0.5}, "es_multiple"),
    ],
)
def test_une_estimation_de_forme_incoherente_est_refusee(kwargs, motif):
    base = {
        "var_multiple": 2.0,
        "es_multiple": 2.5,
        "alpha": ALPHA,
        "method": "test",
        "n_obs": 100,
    }
    with pytest.raises(ValueError, match=motif):
        ShapeEstimate(**{**base, **kwargs})


def test_un_nu_sous_deux_est_refuse_car_la_variance_nexiste_pas():
    with pytest.raises(ValueError, match="nu doit dépasser 2"):
        student_multiples(1.8, ALPHA)


def test_les_trois_formes_satisfont_le_protocol():
    """Septième usage du typage structurel dans ce projet."""
    for forme in (GaussianShape(), StudentShape(), EmpiricalShape()):
        assert isinstance(forme, TailShape)
        assert isinstance(forme.name, str) and forme.name


def test_une_forme_ecrite_ailleurs_satisfait_le_protocol_sans_rien_importer():
    class MaForme:
        name = "deux fois la gaussienne"

        def fit(self, residuals: np.ndarray, alpha: float) -> ShapeEstimate:
            q = float(stats.norm.ppf(alpha))
            return ShapeEstimate(
                var_multiple=-q,
                es_multiple=-2.0 * q,
                alpha=alpha,
                method="maison",
                n_obs=int(np.asarray(residuals).size),
            )

    mienne = MaForme()
    assert isinstance(mienne, TailShape)
    donnees = univers_facteurs(10, graine=50, n_periodes=1200)
    r = build_report(
        donnees, universe="t", shape=mienne, n_sim=400, check_causality=False
    )
    detail = next(f.detail for f in r.findings if f.instrument == "queue")
    assert "deux fois la gaussienne" in detail


def test_get_shape_resout_et_refuse_clairement():
    assert isinstance(get_shape("student"), StudentShape)
    assert isinstance(get_shape("gaussian"), GaussianShape)
    assert isinstance(get_shape("empirical"), EmpiricalShape)
    with pytest.raises(ValueError, match="inconnue"):
        get_shape("laplace")


@pytest.mark.parametrize("forme", [StudentShape(), EmpiricalShape()])
def test_trop_peu_de_residus_leve_insufficient_data(forme):
    with pytest.raises(InsufficientData):
        forme.fit(np.random.default_rng(2).standard_normal(50), ALPHA)


def test_des_residus_non_centres_sont_refuses_par_la_forme_empirique():
    with pytest.raises(ValueError, match="ne ressemblent pas"):
        EmpiricalShape().fit(np.full(MIN_OBS_DEFAUT + 10, 3.0), ALPHA)


def test_la_fenetre_dajustement_ne_garde_que_les_residus_recents():
    """
    Le plafond de fenêtre n'est pas qu'une économie : la forme de la
    queue d'un marché n'est pas stationnaire sur dix ans. On vérifie
    qu'il regarde bien la FIN de la série, pas le début.
    """
    calme = np.random.default_rng(3).standard_normal(2000)
    agite = student(3.0, 600, graine=4)
    melange = np.concatenate([calme, agite])

    recent = StudentShape(fit_window=500).fit(melange, ALPHA)
    tout = StudentShape(fit_window=10_000).fit(melange, ALPHA)
    assert recent.parameter < tout.parameter, (
        "la fenêtre courte doit voir la queue lourde récente"
    )
    assert recent.n_obs <= 500


# ══════════════════════════════════════════════════════════════════════
#  NIVEAU 2 — calibration contre vérité connue
# ══════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("vrai", [3.0, 5.0, 8.0])
def test_lajustement_retrouve_le_degre_de_liberte(vrai):
    nu = fit_student_nu(student(vrai, 8000, graine=7))
    assert nu == pytest.approx(vrai, rel=0.20), f"ν ajusté {nu:.1f} pour {vrai}"


def test_sur_des_donnees_gaussiennes_lajustement_rend_le_plafond():
    """
    « Indiscernable d'une gaussienne » est la bonne réponse. Forcer un
    ν fini inventerait une queue qui n'existe pas.
    """
    nu = fit_student_nu(np.random.default_rng(0).standard_normal(4000))
    assert nu > 0.8 * NU_MAX


def test_les_formes_ajustees_approchent_la_verite_la_gaussienne_non():
    """
    Le cœur du niveau 2 : sur des résidus dont on connaît la loi, les
    deux formes ajustées doivent retrouver le rapport de queue, et la
    forme figée doit se tromper.
    """
    nu = 4.0
    x = student(nu, 8000, graine=5)
    vrai = student_multiples(nu, ALPHA)[1] / student_multiples(nu, ALPHA)[0]

    etudiant = StudentShape(fit_window=10_000).fit(x, ALPHA)
    empirique = EmpiricalShape(fit_window=10_000).fit(x, ALPHA)
    gaussienne = GaussianShape().fit(x, ALPHA)

    assert etudiant.ratio == pytest.approx(vrai, rel=0.10)
    assert empirique.ratio == pytest.approx(vrai, rel=0.15)
    assert abs(gaussienne.ratio - vrai) > 3 * abs(etudiant.ratio - vrai)


def test_le_parametre_ajuste_est_inspectable():
    """
    Une forme ajustée dont on ne peut pas lire le paramètre est une
    boîte noire de plus.
    """
    e = StudentShape().fit(student(5.0, 3000, graine=6), ALPHA)
    assert math.isfinite(e.parameter)
    assert 3.0 < e.parameter < 9.0
    assert f"{e.parameter:.1f}" in str(e)


# ══════════════════════════════════════════════════════════════════════
#  CAUSALITÉ — le point qui fait toute la valeur de la séance
# ══════════════════════════════════════════════════════════════════════


def test_la_forme_ne_voit_jamais_le_futur():
    """
    TEST PAR ESPIONNAGE.

    À chaque date de décision, la forme reçoit des résidus. On vérifie
    qu'ils sont tous ANTÉRIEURS à cette date — une forme ajustée sur
    tout l'échantillon serait pire que la forme figée qu'elle remplace,
    puisqu'elle apporterait un regard vers le futur en prime.

    On ne peut pas lire les dates depuis la forme : elle ne reçoit
    qu'un tableau. On compte donc les résidus, et on vérifie que leur
    nombre croît d'exactement `step` entre deux appels — ce qui n'est
    possible que si chaque appel voit le passé et rien de plus.
    """
    donnees = univers_facteurs(10, graine=60, n_periodes=1400)
    lookback, step, warmup = 252, 21, 300
    tailles: list[int] = []

    class Espion:
        name = "espion"

        def fit(self, residuals: np.ndarray, alpha: float) -> ShapeEstimate:
            tailles.append(int(np.asarray(residuals).size))
            return GaussianShape().fit(residuals, alpha)

    build_report(
        donnees,
        universe="espion",
        shape=Espion(),
        lookback=lookback,
        step=step,
        warmup=warmup,
        n_sim=300,
        check_causality=False,
        models=(SampleModel(),),
    )

    assert tailles, "la forme n'a jamais été appelée"
    assert tailles[0] >= warmup, "la chauffe n'a pas été respectée"
    assert tailles == sorted(tailles), "la fenêtre doit croître"
    for avant, apres in itertools.pairwise(tailles):
        assert apres - avant == step, (
            f"la fenêtre a bondi de {apres - avant} au lieu de {step} : "
            "la forme a vu des périodes qu'elle ne devait pas voir"
        )
    # Et jamais plus que ce qui précède la dernière décision.
    assert tailles[-1] <= len(donnees) - lookback


def test_les_periodes_de_chauffe_ne_sont_pas_notees():
    """
    Elles ne sont pas évaluées, plutôt que de retomber en silence sur
    une forme gaussienne qui mélangerait deux régimes dans un verdict.
    """
    donnees = univers_facteurs(10, graine=61, n_periodes=1600)
    comptes = {}
    for warmup in (300, 700):
        r = build_report(
            donnees,
            universe="chauffe",
            models=(SampleModel(),),
            shape=StudentShape(min_obs=200),
            warmup=warmup,
            n_sim=300,
            check_causality=False,
        )
        detail = next(f.detail for f in r.findings if f.instrument == "queue")
        comptes[warmup] = float(detail.split("pour ")[1].split(" ")[0])
    assert comptes[700] < comptes[300], (
        "une chauffe plus longue doit laisser moins de périodes notées"
    )


def test_une_chauffe_impossible_rend_inapplicable_et_le_dit():
    donnees = univers_facteurs(8, graine=62, n_periodes=700)
    r = build_report(
        donnees,
        universe="trop court",
        models=(SampleModel(),),
        shape=StudentShape(),
        warmup=5000,
        n_sim=300,
        check_causality=False,
    )
    for f in r.findings:
        if f.instrument == "queue":
            assert "aucune période notée" in f.detail
            assert "chauffe" in f.detail


# ══════════════════════════════════════════════════════════════════════
#  INTÉGRATION — le but de la séance
# ══════════════════════════════════════════════════════════════════════


def test_la_forme_figee_ne_discrimine_pas_et_la_forme_ajustee_oui():
    """
    LE RÉSULTAT CENTRAL DE LA SÉANCE 16, verrouillé.

    Sur un univers à queues de Student, la forme gaussienne imposée à
    tous rejette tous les modèles pour la même raison — qui n'est aucun
    d'eux. C'est ce que le premier rapport réel a produit à la
    séance 14. Avec une forme ajustée par modèle, les verdicts se
    séparent.

    ⚠️ ν̂ sort entre 6 et 10 alors que le générateur utilise ν = 4, et
    ce n'est PAS un biais d'estimation : le portefeuille est équipondéré
    sur quinze actifs, donc le bruit idiosyncrasique s'y agrège vers une
    gaussienne pendant que la queue du facteur commun survit. La queue
    du portefeuille est réellement plus mince que celle de ses
    composants. C'est `test_lajustement_retrouve_le_degre_de_liberte`
    qui vérifie l'estimateur, sur des tirages directs.
    """
    donnees = univers_facteurs(15, graine=99, nu=4, n_periodes=1800)

    def verdicts(forme):
        r = build_report(
            donnees, universe="t(4)", shape=forme, n_sim=800, check_causality=False
        )
        return [f.verdict for f in r.findings if f.instrument == "queue"]

    figee = verdicts(GaussianShape())
    ajustee = verdicts(StudentShape())

    assert len(set(figee)) == 1, f"la forme figée devrait tout traiter pareil : {figee}"
    assert figee[0] == REJETE
    assert len(set(ajustee)) > 1, (
        f"la forme ajustée doit séparer les modèles : {ajustee}"
    )
    assert VALIDE in ajustee


def test_la_nulle_parametrique_est_plus_stable_que_la_reechantillonnee():
    """
    Une hypothèse nulle correcte ne devrait PAS dépendre du modèle
    qu'on teste. L'étendue des valeurs critiques entre modèles, sur les
    mêmes données, mesure son instabilité.

    Ma première correction du regard vers le futur rééchantillonnait
    les résidus de la chauffe : causale, mais décidée par la fenêtre
    sur laquelle cette chauffe tombait.
    """
    donnees = univers_facteurs(14, graine=63, garch=True, n_periodes=1800)

    def etendue(forme) -> float:
        r = build_report(
            donnees, universe="garch", shape=forme, n_sim=1200, check_causality=False
        )
        crit = [
            float(f.detail.split("vs ")[1].split(" ")[0])
            for f in r.findings
            if f.instrument == "queue" and "vs " in f.detail
        ]
        return max(crit) - min(crit)

    assert etendue(StudentShape()) < etendue(EmpiricalShape())


def test_le_defaut_du_rapport_est_une_forme_ajustee():
    """
    Avant la séance 16, la forme était gaussienne pour tout le monde.
    Le défaut a changé, et ce test empêche qu'il revienne en arrière
    par distraction.
    """
    donnees = univers_facteurs(12, graine=64, n_periodes=1200)
    r = build_report(donnees, universe="défaut", n_sim=400, check_causality=False)
    detail = next(f.detail for f in r.findings if f.instrument == "queue")
    assert "Student ajustée" in detail
    assert WARMUP_DEFAUT >= MIN_OBS_DEFAUT


# ══════════════════════════════════════════════════════════════════════
#  NIVEAU 3 — Monte Carlo
# ══════════════════════════════════════════════════════════════════════


@pytest.mark.slow
def test_le_rapport_annonce_par_la_forme_ajustee_est_sans_biais():
    """
    On ne valide pas une estimation ponctuelle mais la MOYENNE de
    l'estimateur : sur des résidus dont on connaît la loi, le rapport
    annoncé doit tomber sur le vrai en moyenne.
    """
    nu = 5.0
    vrai = student_multiples(nu, ALPHA)[1] / student_multiples(nu, ALPHA)[0]
    forme = StudentShape(fit_window=10_000)
    annonces = [
        forme.fit(student(nu, 1500, graine=200 + i), ALPHA).ratio
        for i in range(120)
    ]
    assert float(np.mean(annonces)) == pytest.approx(vrai, rel=0.06)


@pytest.mark.slow
def test_la_forme_empirique_est_plus_dispersee_que_la_student():
    """
    La Student impose une famille à un paramètre ; l'empirique n'impose
    rien. Le prix de cette liberté est la variance, et il faut qu'il
    soit visible plutôt que supposé.
    """
    nu = 5.0
    etudiant, empirique = [], []
    for i in range(120):
        x = student(nu, 800, graine=300 + i)
        etudiant.append(StudentShape(fit_window=10_000).fit(x, ALPHA).ratio)
        empirique.append(EmpiricalShape(fit_window=10_000).fit(x, ALPHA).ratio)
    assert float(np.std(empirique, ddof=1)) > float(np.std(etudiant, ddof=1))


@pytest.mark.slow
def test_lajustement_ne_part_pas_a_linfini_sur_des_donnees_normales():
    """
    Cent échantillons gaussiens : l'ajustement doit systématiquement
    conclure « indiscernable d'une gaussienne » plutôt que d'inventer
    une queue de temps en temps.
    """
    bas = 0
    for i in range(100):
        nu = fit_student_nu(np.random.default_rng(400 + i).standard_normal(2000))
        if nu < 10.0:
            bas += 1
    assert bas <= 5, f"{bas} échantillons gaussiens sur 100 ont produit un ν < 10"


# ══════════════════════════════════════════════════════════════════════
#  LA LIMITE TROUVÉE PAR LE MARCHÉ RÉEL, APRÈS LA SÉANCE 16
# ══════════════════════════════════════════════════════════════════════
#
# Le rapport sur onze ans de données réelles rejette les quatre modèles
# sur leur queue, et sur les DEUX composantes. La forme ajustée trouve
# ν ≈ 4 et annonce 1,43 ; le réalisé vaut 1,79. L'ajustement ne comble
# que 40 % de l'écart.
#
# La raison n'est pas que le marché ait une queue plus lourde qu'une
# t(4). C'est que les résidus z = r/σ̂ ne sont PAS homoscédastiques
# quand σ̂ est en retard : mesuré sur les vraies données,
# l'écart-type annuel de z va de 0,74 en 2019 à 2,86 en 2020. Mettre
# onze ans d'un tel mélange en commun produit une queue épaisse **par
# construction**, quelle que soit la queue conditionnelle.
#
# Donc la composante FORME hérite du défaut de NIVEAU, et les deux
# composantes que j'ai déclarées séparables à la séance 14 ne le sont
# pas sur données réelles. Les univers simulés ne l'ont pas montré
# parce que σ̂ y suit la vérité de près — même classe d'angle mort
# qu'aux séances 12 et 14, la quatrième fois.
#
# Ces deux tests verrouillent le MÉCANISME, pas la correction : il n'y
# en a pas encore. Ils existent pour qu'une séance future ait une
# référence, et pour que la limite soit dans la suite de tests plutôt
# que dans ma mémoire.


def test_un_melange_dechelles_gaussiennes_a_une_queue_epaisse():
    """
    LE MÉCANISME, SANS AUCUN MODÈLE.

    Trois morceaux, chacun rigoureusement gaussien, de variances
    différentes. Le rapport ES/VaR de l'ensemble dépasse franchement
    celui d'une gaussienne — et une restandardisation causale par la
    volatilité locale le ramène près de 1,193.

    Un estimateur de FORME appliqué à des résidus hétéroscédastiques
    mesure donc l'hétéroscédasticité, pas la forme.
    """
    g = np.random.default_rng(7)
    melange = np.concatenate(
        [g.standard_normal(2000), g.standard_normal(40) * 3.0,
         g.standard_normal(400)]
    )
    gaussien = GaussianShape().fit(melange, ALPHA).ratio

    brut = _ratio_empirique(melange, ALPHA)
    assert brut > gaussien + 0.10, (
        f"un mélange d'échelles gaussiennes devrait paraître à queue "
        f"lourde, rapport {brut:.3f} contre {gaussien:.3f}"
    )

    serie = pd.Series(melange)
    locale = serie.rolling(20).std().shift(1)  # ← décalé : causal
    recentre = _ratio_empirique((serie / locale).dropna().to_numpy(), ALPHA)
    assert abs(recentre - gaussien) < abs(brut - gaussien) / 2.0, (
        f"la restandardisation devrait ramener le rapport vers la "
        f"gaussienne : {brut:.3f} → {recentre:.3f}, cible {gaussien:.3f}"
    )


def test_une_bouffee_de_volatilite_fait_rejeter_la_FORME():
    """
    LA MÊME CHOSE À TRAVERS L'INSTRUMENT, ET C'EST LE DÉFAUT.

    Une bouffée de volatilité de quinze jours est un événement de
    NIVEAU : les innovations gardent exactement la même loi
    conditionnelle, seule leur échelle change, et une fenêtre de 252
    jours ne peut pas la suivre.

    La composante FORME la rejette quand même. Elle ne devrait pas :
    la forme annoncée est correcte, c'est le niveau qui a manqué. Le
    test fixe ce comportement **comme défaut connu**, avec son témoin
    sans bouffée, pour qu'une correction future ait quelque chose à
    faire basculer.
    """

    def verdict_de_forme(avec_bouffee: bool) -> tuple[str, float, float]:
        donnees = univers_facteurs(12, graine=71, n_periodes=1800)
        if avec_bouffee:
            donnees.iloc[1200:1215] = donnees.iloc[1200:1215] * 6.0
        rapport = build_report(
            donnees,
            universe="bouffée",
            models=(SampleModel(),),
            shape=StudentShape(),
            n_sim=600,
            check_causality=False,
        )
        detail = next(
            f.detail for f in rapport.findings if f.instrument == "queue"
        )
        annonce = float(detail.split("annonce ")[1].split(",")[0])
        realise = float(detail.split("réalisé ")[1].split(" ")[0])
        forme = detail.split("réalisé ")[1].split("(")[1].split(")")[0]
        return forme, annonce, realise

    temoin, a_t, r_t = verdict_de_forme(avec_bouffee=False)
    atteint, a_b, r_b = verdict_de_forme(avec_bouffee=True)

    assert temoin == VALIDE, (
        f"sans bouffée la forme doit passer : {temoin}, "
        f"annoncé {a_t:.3f} réalisé {r_t:.3f}"
    )
    assert atteint == REJETE, (
        f"défaut connu : la bouffée de NIVEAU fait rejeter la FORME. "
        f"Si ce test échoue, le défaut a peut-être été corrigé — "
        f"vérifier avant de changer l'assertion. Verdict {atteint}, "
        f"annoncé {a_b:.3f} réalisé {r_b:.3f}"
    )
    assert r_b > r_t, "la bouffée doit épaissir la queue réalisée"
