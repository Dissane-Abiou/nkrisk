"""
Tests de la validation d'un modèle externe (séance 17).

Ce module est le premier du projet dont la raison d'être est
commerciale : valider le modèle de quelqu'un d'autre à partir de deux
colonnes. Les tests portent donc autant sur ce qu'il REFUSE que sur ce
qu'il calcule — un rapport de validation faux est pire qu'un rapport
absent, et les refus sont la seule défense.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from conftest import trajectoire_garch

from nkrisk.external import (
    CONCENTRATION_Z,
    ECHELLE_MAX,
    MIN_PERIODES,
    SIGNAL_MIN,
    AnticipationProbe,
    ForecastSeries,
    anticipation_probe,
    calibration_concentration,
    forecasts_from_frame,
    validate_forecasts,
)
from nkrisk.types import InsufficientData
from nkrisk.validation import INAPPLICABLE, REJETE, SURVEILLANCE, VALIDE

N = 2500


def garch(graine: int, n: int = N) -> tuple[np.ndarray, np.ndarray]:
    """Rendements et vraie volatilité conditionnelle, à l'échelle 1 %."""
    innov, h = trajectoire_garch(graine, n=n)
    return innov * 0.01, np.sqrt(h) * 0.01


def fenetre_honnete(r: np.ndarray, longueur: int = 60) -> np.ndarray:
    """σ̂ₜ = écart-type des `longueur` périodes PRÉCÉDENTES. t exclu."""
    n = r.size
    return np.array(
        [r[max(0, t - longueur) : t].std() if t >= longueur else r[:longueur].std()
         for t in range(n)]
    )


def fuite(r: np.ndarray, horizon: int = 21) -> np.ndarray:
    """σ̂ₜ = volatilité réalisée des périodes À VENIR. Malhonnête."""
    n = r.size
    return np.array(
        [r[t : min(t + horizon, n)].std() if t + 5 < n else r[-horizon:].std()
         for t in range(n)]
    )


# ══════════════════════════════════════════════════════════════════════
#  NIVEAU 1 — ce que la série refuse
# ══════════════════════════════════════════════════════════════════════


def test_deux_colonnes_de_longueurs_differentes_sont_refusees():
    r, s = garch(1)
    with pytest.raises(ValueError, match="même longueur"):
        ForecastSeries(predicted=s[:-1], realised=r)


def test_une_serie_trop_courte_leve_insufficient_data():
    r, s = garch(2, n=MIN_PERIODES - 50)
    with pytest.raises(InsufficientData):
        ForecastSeries(predicted=s, realised=r)


def test_une_prevision_manquante_est_refusee_et_non_ecartee():
    """
    Écarter la ligne décalerait la causalité des périodes voisines. Et
    un trou dans un chemin de prévisions est souvent une période où le
    modèle n'a pas tourné — ce qui est en soi une constatation de
    validation, pas une nuisance de traitement.
    """
    r, s = garch(3)
    s = s.copy()
    s[100] = np.nan
    with pytest.raises(ValueError, match="manquante"):
        ForecastSeries(predicted=s, realised=r)


def test_une_volatilite_annoncee_negative_est_refusee():
    r, s = garch(4)
    s = s.copy()
    s[50] = -0.01
    with pytest.raises(ValueError, match="négative"):
        ForecastSeries(predicted=s, realised=r)


def test_le_melange_quotidien_annualise_est_refuse_et_nomme():
    """
    LE GARDE-FOU QUI JUSTIFIE CE MODULE À LUI SEUL.

    C'est le défaut le plus banal de l'exercice : le client envoie des
    rendements quotidiens et des volatilités annualisées. Les deux
    colonnes ont la bonne longueur, aucune n'a de trou, et le biais sort
    à √252 ≈ 15,9 au lieu de 1. Rien ne plante.

    Le message doit NOMMER la cause, pas seulement constater l'écart :
    un validateur qui lit « incohérence d'échelle » cherche une heure ;
    un validateur qui lit « probablement annualisées » corrige en une
    minute.
    """
    r, s = garch(5)
    annualisee = s * math.sqrt(252)
    with pytest.raises(ValueError, match="ANNUALISÉES") as exc:
        ForecastSeries(predicted=annualisee, realised=r, periods_per_year=252)
    assert "échelle" in str(exc.value)

    with pytest.raises(ValueError, match="annualisées") as exc2:
        ForecastSeries(predicted=s, realised=r * math.sqrt(252))
    assert "réalisations" in str(exc2.value)


def test_un_modele_simplement_mauvais_nest_pas_confondu_avec_une_erreur_dunite():
    """
    Le garde-fou doit laisser passer un modèle franchement faux, sinon
    il refuse exactement les cas qu'on est payé pour trouver.
    """
    r, s = garch(6)
    for facteur in (0.3, 3.0):
        serie = ForecastSeries(predicted=s * facteur, realised=r)
        assert len(serie) == N
    assert ECHELLE_MAX >= 3.0


def test_la_serie_a_une_egalite_de_valeur_et_nest_pas_hachable():
    """La leçon de la séance 15, appliquée au nouveau porteur de tableaux."""
    r, s = garch(7)
    a = ForecastSeries(predicted=s, realised=r, label="x")
    b = ForecastSeries(predicted=s.copy(), realised=r.copy(), label="x")
    assert a == b
    assert a != ForecastSeries(predicted=s, realised=r, label="y")
    assert a.__eq__(42) is NotImplemented
    with pytest.raises(TypeError):
        hash(a)


def test_le_tableau_a_deux_colonnes_est_une_porte_dentree():
    r, s = garch(8)
    cadre = pd.DataFrame(
        {"predicted": s, "realised": r},
        index=pd.bdate_range("2015-01-01", periods=N),
    )
    serie = forecasts_from_frame(cadre, label="client A")
    assert len(serie) == N
    assert serie.window[0].startswith("2015-01")

    with pytest.raises(ValueError, match="absente"):
        forecasts_from_frame(cadre.rename(columns={"predicted": "sigma"}))

    troue = cadre.copy()
    troue.iloc[3, 0] = np.nan
    with pytest.raises(ValueError, match="incomplète"):
        forecasts_from_frame(troue)


# ══════════════════════════════════════════════════════════════════════
#  NIVEAU 2 — le détecteur d'anticipation, contre une vérité connue
# ══════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("graine", [1, 2, 3])
def test_une_prevision_causale_nest_pas_accusee(graine):
    """
    Trois prévisions honnêtes de lissages très différents — l'oracle
    conditionnel, une fenêtre glissante, et la même décalée — ne doivent
    jamais être accusées. Un détecteur qui crie au loup sur un modèle
    correct est pire qu'absent : il détruit la confiance du client dans
    tout le reste du rapport.
    """
    r, vrai = garch(graine)
    for nom, s in (
        ("oracle conditionnel", vrai),
        ("fenêtre glissante 60", fenetre_honnete(r, 60)),
        ("fenêtre glissante 250", fenetre_honnete(r, 250)),
    ):
        sonde = anticipation_probe(
            ForecastSeries(predicted=np.maximum(s, 1e-8), realised=r), n_boot=300
        )
        assert sonde.verdict == VALIDE, f"{nom} accusé à tort : {sonde.detail}"
        assert sonde.excess < 0.0, f"{nom} : l'excès devrait être négatif"


@pytest.mark.parametrize("graine", [1, 2, 3])
def test_une_fuite_franche_est_detectee(graine):
    """
    σ̂ₜ construit à partir de la volatilité réalisée des périodes à
    venir : c'est ce à quoi ressemble un modèle ajusté sur tout
    l'échantillon, et c'est l'erreur la plus fréquente d'un fournisseur.
    """
    r, _ = garch(graine)
    s = np.maximum(fuite(r), 1e-8)
    sonde = anticipation_probe(ForecastSeries(predicted=s, realised=r), n_boot=300)
    assert sonde.verdict == REJETE, sonde.detail
    assert sonde.excess > 0.0


def test_une_prevision_plate_est_declaree_aveugle_et_non_validee():
    """
    ⚠️ LE REFUS QUI COMPTE LE PLUS DE TOUT CE FICHIER.

    Une prévision constante ne laisse aucune trace à chercher : son
    excès vaut exactement 0,000, indiscernable d'une prévision honnête.
    Rendre VALIDÉ dans ce cas serait blanchir un modèle sans l'avoir
    examiné — exactement le genre de silence qui rassure à tort, et que
    la séance 14 a nommé « pire qu'un rapport absent ».
    """
    r, _ = garch(9)
    plate = np.full(r.size, float(r.std()))
    sonde = anticipation_probe(
        ForecastSeries(predicted=plate, realised=r), n_boot=200
    )
    assert sonde.blind
    assert sonde.verdict == INAPPLICABLE
    assert "AVEUGLE" in sonde.detail
    assert "absence de mesure" in sonde.detail


def test_la_limite_de_puissance_du_detecteur_est_celle_qui_a_ete_mesuree():
    """
    LA PUISSANCE FAIBLE, VERROUILLÉE COMME DÉFAUT CONNU.

    Mesuré à la séance 17 sur douze graines : le détecteur ne voit la
    fuite qu'au-delà d'environ 40 % de contamination. À 30 % il ne
    déclenche jamais.

    Ce test fixe cette limite **dans les deux sens** : il vérifie qu'une
    contamination de 30 % passe encore (donc que la documentation ne
    ment pas) et qu'une contamination de 50 % est vue (donc que
    l'instrument sert à quelque chose). Si le premier échoue un jour,
    c'est que quelqu'un a rendu le test plus puissant — et la courbe de
    puissance de la docstring doit alors être refaite.
    """
    r, _ = garch(11)
    honnete = fenetre_honnete(r, 60)
    sale = fuite(r)

    faible = anticipation_probe(
        ForecastSeries(
            predicted=np.maximum(0.70 * honnete + 0.30 * sale, 1e-8), realised=r
        ),
        n_boot=300,
    )
    forte = anticipation_probe(
        ForecastSeries(
            predicted=np.maximum(0.50 * honnete + 0.50 * sale, 1e-8), realised=r
        ),
        n_boot=300,
    )
    assert faible.verdict == VALIDE, (
        "défaut connu : 30 % de fuite n'est pas détecté. Si ce test échoue, "
        "le détecteur a gagné en puissance et la courbe documentée est à "
        f"refaire. z = {faible.z:+.2f}"
    )
    assert forte.verdict == REJETE, f"50 % de fuite doit être vu : {forte.detail}"


def test_le_detecteur_annonce_son_incertitude():
    r, _ = garch(12)
    sonde = anticipation_probe(
        ForecastSeries(predicted=fenetre_honnete(r), realised=r), n_boot=250
    )
    assert sonde.excess_sd > 0.0
    assert math.isfinite(sonde.z)
    assert sonde.n_boot > 200
    assert f"{sonde.excess_sd:.3f}" in sonde.detail


def test_une_sonde_sans_signal_mesurable_est_inapplicable():
    sonde = AnticipationProbe(
        corr_announced=SIGNAL_MIN / 2,
        corr_observed=0.0,
        signal=SIGNAL_MIN / 2,
        excess_sd=0.01,
        n_obs=1000,
        n_boot=500,
    )
    assert sonde.blind
    assert sonde.verdict == INAPPLICABLE


# ══════════════════════════════════════════════════════════════════════
#  NIVEAU 2 — la concentration
# ══════════════════════════════════════════════════════════════════════


def test_le_diagnostic_nacusse_pas_un_modele_parfait():
    """
    ⚠️ LE TEST QUI A TROUVÉ DEUX ARTEFACTS VIEUX DE HUIT SÉANCES.

    L'oracle conditionnel a un biais de calibration exactement égal à 1
    par construction, et aucun retard de régime. La version précédente
    du diagnostic — celle de `backtest.calibration_diagnosis`, encore en
    place — annonçait une calibration globale de 0,944 et le déclarait
    « CONCENTRÉ » 97 fois sur 100.

    Deux causes : les deux côtés du rapport n'étaient pas agrégés de la
    même façon (Jensen), et le seuil « part de variance > 2,5 × part de
    périodes » mesure le regroupement de volatilité du MARCHÉ, pas le
    modèle. Voir la docstring de `calibration_concentration`.
    """
    for graine in (21, 22, 23):
        r, vrai = garch(graine)
        d = calibration_concentration(
            ForecastSeries(predicted=vrai, realised=r), n_sim=200
        )
        assert d.overall == pytest.approx(1.0, abs=0.06), (
            f"un oracle parfait doit sortir à 1,00, pas {d.overall:.3f} — "
            "c'est l'artefact de Jensen"
        )
        assert not d.concentrated, str(d)
        assert "UNIFORME" in str(d)


def test_le_diagnostic_retrouve_un_biais_uniforme_et_le_declare_uniforme():
    """
    Un oracle multiplié par 0,8 suit parfaitement le régime et se trompe
    seulement d'échelle. Le diagnostic doit retrouver le 0,8 **et** dire
    que l'écart est uniforme — parce que le remède est alors un simple
    facteur correctif.
    """
    r, vrai = garch(23)
    d = calibration_concentration(
        ForecastSeries(predicted=vrai * 0.8, realised=r), n_sim=200
    )
    assert d.overall == pytest.approx(0.8, abs=0.06)
    assert not d.concentrated, str(d)
    assert "facteur d'échelle" in str(d)


def test_le_diagnostic_detecte_un_vrai_retard_de_regime():
    """
    Une fenêtre de 250 jours ne voit la tempête qu'une fois dedans.
    C'est le défaut mesuré sur de vraies actions en séance 9, et le seul
    que ce diagnostic doit nommer.
    """
    r, _ = garch(24)
    lente = fenetre_honnete(r, 250)
    d = calibration_concentration(
        ForecastSeries(predicted=np.maximum(lente, 1e-8), realised=r), n_sim=200
    )
    assert d.concentrated, str(d)
    assert d.z > 2.0
    assert d.calm > d.overall
    assert "EN RETARD" in str(d)


def test_le_diagnostic_compare_a_une_loi_et_non_a_un_seuil():
    """
    Cinquième fois que ce projet remplace un seuil fixe par une loi.

    Le seuil de `CONCENTRATION_Z` a été mesuré, pas choisi : 0 % de faux
    positifs et 100 % de détection sur quarante trajectoires. Le test
    fixe sa valeur pour qu'un ajustement ultérieur passe par une nouvelle
    mesure et non par une intuition.
    """
    assert CONCENTRATION_Z == 3.5
    r, vrai = garch(25)
    d = calibration_concentration(
        ForecastSeries(predicted=vrai, realised=r), n_sim=200
    )
    assert d.gap_null_sd > 0.0
    assert math.isfinite(d.gap_null_mean)
    assert d.n_sim > 150
    assert f"{d.gap_null_sd:.3f}" in str(d)


def test_le_diagnostic_refuse_de_repondre_sur_trop_peu_de_fenetres():
    r, s = garch(22)
    with pytest.raises(InsufficientData):
        calibration_concentration(
            ForecastSeries(predicted=s, realised=r), window=500
        )


# ══════════════════════════════════════════════════════════════════════
#  NIVEAU 3 — le rapport complet
# ══════════════════════════════════════════════════════════════════════


def test_le_rapport_sort_de_deux_colonnes_et_sait_tout_faire():
    """
    Le livrable commercial : deux colonnes entrent, un rapport sort —
    avec la table, le verdict réconcilié, l'instrument contraignant et
    le HTML autonome, sans une ligne de plus.
    """
    r, _ = garch(31)
    serie = ForecastSeries(
        predicted=fenetre_honnete(r), realised=r, label="modèle du client"
    )
    rapport = validate_forecasts(serie, n_sim=600)

    instruments = {f.instrument for f in rapport.findings}
    assert instruments == {"biais", "queue", "anticipation"}
    assert rapport.subjects == ("modèle du client",)
    assert rapport.verdict_for("modèle du client") in (
        VALIDE,
        SURVEILLANCE,
        REJETE,
    )
    assert rapport.binding_instrument("modèle du client") in instruments
    table = rapport.table()
    assert "modèle du client" in table.to_string()

    html = rapport.to_html()
    assert html.lstrip().lower().startswith("<!doctype html>")
    assert "http://" not in html and "https://" not in html


def test_le_rapport_declare_que_la_causalite_nest_quune_hypothese():
    """
    ⚠️ LA CAVEAT LA PLUS IMPORTANTE DU MODULE.

    L'audit de la séance 8 exige de réexécuter le modèle. Ici le modèle
    est une boîte noire et les colonnes un fait accompli : la causalité
    ne peut pas être vérifiée. Un rapport qui le tairait laisserait
    croire qu'elle l'a été.
    """
    r, _ = garch(32)
    rapport = validate_forecasts(
        ForecastSeries(predicted=fenetre_honnete(r), realised=r), n_sim=400
    )
    joint = " ".join(rapport.data_caveats)
    assert "hypothèse" in joint
    assert "réexécutable" in joint
    assert "sans la prouver" in joint
    assert "PÉRIMÈTRE" in joint
    assert "sondée, non prouvée" in rapport.causality


def test_une_fuite_detectee_remonte_dans_les_caveats_du_rapport():
    """
    Une prévision qui connaît sa propre période flatte TOUS les autres
    instruments. L'avertissement doit donc arriver avant les verdicts,
    et pas se cacher dans une ligne du tableau.
    """
    r, _ = garch(33)
    rapport = validate_forecasts(
        ForecastSeries(
            predicted=np.maximum(fuite(r), 1e-8), realised=r, label="suspect"
        ),
        n_sim=400,
    )
    joint = " ".join(rapport.data_caveats)
    assert "détecteur d'anticipation a trouvé une trace" in joint
    assert "flatte tous les autres instruments" in joint
    assert rapport.verdict_for("suspect") == REJETE


def test_le_rapport_distingue_un_bon_modele_dun_mauvais():
    """
    Le test qui dit si le module sert à quelque chose. Même série de
    rendements, deux prévisions : l'oracle conditionnel, et la même
    divisée par deux — qui sous-estime donc le risque d'un facteur 2.
    """
    r, vrai = garch(34)
    bon = validate_forecasts(
        ForecastSeries(predicted=vrai, realised=r, label="oracle"), n_sim=800
    )
    mauvais = validate_forecasts(
        ForecastSeries(predicted=vrai * 0.5, realised=r, label="moitié"),
        n_sim=800,
    )
    # ⚠️ On n'affirme PAS que l'oracle est validé sur une seule graine.
    # Mesuré : il est rejeté 1 fois sur 6 par le backtest d'ES, ce qui
    # est le taux de faux positifs attendu d'un test à 5 % et non un
    # défaut. Affirmer sur un tirage, c'est ce que la séance 11 a appris
    # à ne plus faire. Ce qui doit tenir à chaque fois, c'est que
    # l'instrument de BIAIS sépare les deux.
    biais_bon = next(f for f in bon.findings if f.instrument == "biais")
    biais_mauvais = next(f for f in mauvais.findings if f.instrument == "biais")
    assert biais_bon.verdict == VALIDE, biais_bon.detail
    assert biais_mauvais.verdict == REJETE, biais_mauvais.detail
    assert mauvais.verdict_for("moitié") == REJETE, mauvais.table().to_string()
    assert mauvais.binding_instrument("moitié") in {"biais", "queue"}


def test_la_forme_de_queue_est_ajustee_causalement():
    """
    Même discipline qu'à la séance 16 : à chaque date de décision, la
    forme ne voit que les résidus antérieurs. On le vérifie par
    espionnage, comme là-bas.
    """
    from nkrisk.tailshape import GaussianShape, ShapeEstimate

    r, _ = garch(35)
    tailles: list[int] = []

    class Espion:
        name = "espion"

        def fit(self, residuals: np.ndarray, alpha: float) -> ShapeEstimate:
            tailles.append(int(np.asarray(residuals).size))
            return GaussianShape().fit(residuals, alpha)

    validate_forecasts(
        ForecastSeries(predicted=fenetre_honnete(r), realised=r),
        shape=Espion(),
        warmup=300,
        n_sim=300,
    )
    assert tailles, "la forme n'a jamais été ajustée"
    assert tailles[0] == 300, "la chauffe n'a pas été respectée"
    assert tailles == sorted(tailles)
    for avant, apres in itertools.pairwise(tailles):
        assert apres - avant == 21, (
            f"la fenêtre a bondi de {apres - avant} au lieu de 21 : la forme "
            "a vu des périodes qu'elle ne devait pas voir"
        )


def test_une_chauffe_impossible_rend_la_queue_inapplicable_et_le_dit():
    r, _ = garch(36)
    rapport = validate_forecasts(
        ForecastSeries(predicted=fenetre_honnete(r), realised=r),
        warmup=5000,
        n_sim=300,
    )
    queue = next(f for f in rapport.findings if f.instrument == "queue")
    assert queue.verdict == INAPPLICABLE
    assert "chauffe" in queue.detail
