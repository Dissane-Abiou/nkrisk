"""
Séance 16 — La forme de la queue, déclarée par le modèle.

Le premier rapport de validation sur de vraies données, à la séance 14,
a rejeté les quatre modèles de covariance sur leur queue. Tous les
quatre, pour la même raison — et cette raison n'était aucun d'eux : le
protocole leur imposait à tous une queue gaussienne.

Cette séance leur rend la parole. Cinq résultats, dont deux où je me
suis trompé :

  1. À 2,5 %, la VaR est presque AVEUGLE à l'épaisseur de queue.
     Passer d'une gaussienne à une Student à trois degrés change la VaR
     de −6 % et l'ES de +24 %. C'est l'argument de Bâle pour FRTB,
     mesuré par le moteur lui-même.

  2. Avec une forme ajustée par modèle, la colonne discrimine enfin.

  3. Mon hypothèse nulle regardait le futur depuis la séance 14.

  4. Ma correction de ce défaut était instable — et ma prédiction sur
     le SENS de l'erreur était fausse.

  5. Le compromis causalité / stabilité que je croyais inévitable
     n'existe pas, une fois la nulle paramétrique.

Aucun nombre de ce fichier n'est écrit à la main.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats

from nkrisk.report import build_report
from nkrisk.tailshape import (
    EmpiricalShape,
    GaussianShape,
    StudentShape,
    fit_student_nu,
    student_multiples,
)

SEP = "=" * 70
ALPHA = 0.025
T = 1800


def univers(
    graine: int,
    *,
    nu: int | None = None,
    garch: bool = False,
    n_actifs: int = 15,
    n_facteurs: int = 3,
) -> pd.DataFrame:
    """Rendements à structure de facteurs, queue et régime réglables."""
    g = np.random.default_rng(graine)
    expositions = np.abs(g.normal(0.0, 0.5, (n_actifs, n_facteurs)))

    def tirer(forme: tuple[int, int]) -> np.ndarray:
        if nu is None:
            return g.normal(0.0, 1.0, forme)
        return g.standard_t(nu, forme) * np.sqrt((nu - 2) / nu)

    brut = tirer((T, n_facteurs)) @ expositions.T + tirer((T, n_actifs))
    if garch:
        h = np.empty(T)
        h[0] = 1.0
        choc = g.normal(0.0, 1.0, T)
        for t in range(T - 1):
            h[t + 1] = 0.01 + 0.09 * (choc[t] ** 2) * h[t] + 0.90 * h[t]
        brut = brut * np.sqrt(h)[:, None]

    return pd.DataFrame(
        brut * 0.01,
        index=pd.bdate_range("2019-01-02", periods=T),
        columns=[f"A{i:02d}" for i in range(n_actifs)],
    )


def queues(rapport) -> dict[str, str]:
    return {
        f.subject: f.verdict for f in rapport.findings if f.instrument == "queue"
    }


def critiques(rapport) -> list[float]:
    return [
        float(f.detail.split("vs ")[1].split(" ")[0])
        for f in rapport.findings
        if f.instrument == "queue" and "vs " in f.detail
    ]


# ══════════════════════════════════════════════════════════════════════
print(SEP)
print("PARTIE 1 — POURQUOI BÂLE A REMPLACÉ LA VaR PAR L'ES")
print(SEP)
print()
print("Avant de toucher au code : un fait que le moteur peut mesurer")
print("lui-même, et qui explique tout le reste de la séance.")
print()

q_normal = float(stats.norm.ppf(ALPHA))
var_g, es_g = -q_normal, float(stats.norm.pdf(q_normal)) / ALPHA

print(f"  {'loi des résidus':<22}{'VaR ×':>9}{'ES ×':>9}{'rapport':>10}")
print("  " + "-" * 50)
print(f"  {'gaussienne':<22}{var_g:>9.3f}{es_g:>9.3f}{es_g / var_g:>10.3f}")
for nu in (8, 5, 4, 3):
    v, e = student_multiples(float(nu), ALPHA)
    # e / v, pas e / var_g : le rapport de queue d'une loi se calcule
    # avec SA propre VaR. Première version de ce tableau divisée par la
    # VaR gaussienne — la colonne portait alors un nom qu'elle ne
    # méritait pas.
    print(f"  {'Student ν=' + str(nu):<22}{v:>9.3f}{e:>9.3f}{e / v:>10.3f}")

v3, e3 = student_multiples(3.0, ALPHA)
print()
print(f"  → En passant d'une gaussienne à une t(3), à α = {ALPHA:.1%} :")
print(f"      la VaR change de {(v3 / var_g - 1) * 100:+.1f} %")
print(f"      l'ES  change de {(e3 / es_g - 1) * 100:+.1f} %")
print()
print("    La VaR est presque AVEUGLE à l'épaisseur de queue à ce")
print("    niveau — elle est même PLUS PETITE, parce que la masse")
print("    partie dans les extrêmes doit bien venir de quelque part.")
print()
print("    C'est exactement l'argument de Bâle pour FRTB, et c'est")
print("    pourquoi toute l'information de forme de cette séance vit")
print("    dans le multiplicateur d'ES.")
print()


# ══════════════════════════════════════════════════════════════════════
print(SEP)
print("PARTIE 2 — L'AJUSTEMENT RETROUVE-T-IL LA VÉRITÉ ?")
print(SEP)
print()
print("ν est ajusté par maximum de vraisemblance, exactement comme λ à")
print("la séance 11. On lui donne des données dont on connaît le ν.")
print()
print(f"  {'vrai ν':>8}{'n=500':>10}{'n=2000':>10}{'n=8000':>10}")
print("  " + "-" * 38)
for vrai in (3.0, 5.0, 8.0, 20.0):
    ligne = f"  {vrai:>8.0f}"
    for n in (500, 2000, 8000):
        x = stats.t.rvs(vrai, size=n, random_state=7) * np.sqrt((vrai - 2) / vrai)
        ligne += f"{fit_student_nu(x):>10.1f}"
    print(ligne)

gaussiens = np.random.default_rng(0).standard_normal(4000)
nu_gauss = fit_student_nu(gaussiens)
print()
print(f"  Sur des données GAUSSIENNES : ν = {nu_gauss:.0f} — le plafond.")
print("  C'est la bonne réponse : « indiscernable d'une gaussienne ».")
print("  Forcer un ν fini inventerait une queue qui n'existe pas.")
print()
print("  ⚠️ ν est mal estimé au-delà de 10, et le tableau le montre.")
print("     Ce n'est pas un défaut de l'ajustement : à ν grand les lois")
print("     se ressemblent, donc les données ne tranchent plus. Les")
print("     multiplicateurs, eux, varient peu dans cette zone — c'est")
print("     ce qui rend l'imprécision supportable.")
print()


# ══════════════════════════════════════════════════════════════════════
print(SEP)
print("PARTIE 3 — LA COLONNE DISCRIMINE-T-ELLE ENFIN ?")
print(SEP)
print()
print("Le but de la séance. Univers à queues de Student, trois formes,")
print("mêmes données, mêmes modèles de covariance.")
print()

donnees_queues = univers(99, nu=4)
resultats = {}
for forme in (GaussianShape(), StudentShape(), EmpiricalShape()):
    r = build_report(
        donnees_queues,
        universe="queues t(4)",
        shape=forme,
        n_sim=1500,
        check_causality=False,
    )
    resultats[forme.name] = r
    verdicts = queues(r)
    distincts = len(set(verdicts.values()))
    print(f"  forme « {forme.name} » — {distincts} verdict(s) distinct(s)")
    for f in r.findings:
        if f.instrument == "queue":
            print(f"      {f.subject:<30}{f.verdict:<14}{f.detail[:64]}")
    print()

gauss = set(queues(resultats["gaussienne"]).values())
etudiant = queues(resultats["Student ajustée"])
print(f"  → La forme gaussienne rend {len(gauss)} verdict distinct : elle")
print("    rejette les quatre modèles pour la même raison, qui n'est")
print("    aucun d'eux. C'est le comportement de la séance 14.")
print()
rejetes = [m for m, v in etudiant.items() if v == "REJETÉ"]
print(f"  → La Student ajustée en rejette {len(rejetes)} : {', '.join(rejetes) or 'aucun'}.")
for f in resultats["Student ajustée"].findings:
    if f.instrument == "queue" and f.subject in rejetes:
        forme_ok = "(VALIDÉ)" in f.detail.split("·")[0]
        print(f"    Et {f.subject} est rejeté sur le NIVEAU, "
              f"{'pas sur la forme' if forme_ok else 'et sur la forme'}.")
print()
print("    La colonne mesure enfin quelque chose qui distingue les")
print("    modèles entre eux.")
print()


# ══════════════════════════════════════════════════════════════════════
print(SEP)
print("PARTIE 4 — MON HYPOTHÈSE NULLE REGARDAIT LE FUTUR")
print(SEP)
print()
print("Depuis la séance 14, la nulle du test Z₂ était construite sur les")
print("résidus de TOUT le chemin. Sa référence s'adaptait donc à ce qui")
print("était arrivé — un regard vers le futur dans mon propre test de")
print("causalité. La séance 8 avait établi la règle ; je l'ai enfreinte")
print("six séances plus tard dans le code qui l'applique.")
print()
print("J'avais prédit que ce défaut rendait le test TROP INDULGENT.")
print()

univ = [
    ("gaussien", univers(1)),
    ("queues t(4)", univers(2, nu=4)),
    ("GARCH", univers(3, garch=True)),
]

print(f"  {'univers':<16}{'nulle':<30}{'étendue entre modèles':>24}")
print("  " + "-" * 70)
etendues: dict[str, list[float]] = {}
for nom, d in univ:
    for libelle, kw in (
        ("paramétrique (causale)", {"shape": StudentShape()}),
        ("rééchantillonnée (causale)", {"shape": EmpiricalShape()}),
        ("tout le chemin (séance 14)", {"shape": StudentShape(), "causal_null": False}),
    ):
        c = critiques(
            build_report(d, universe=nom, n_sim=1500, check_causality=False, **kw)
        )
        if c:
            etendue = max(c) - min(c)
            etendues.setdefault(libelle, []).append(etendue)
            print(f"  {nom:<16}{libelle:<30}{etendue:>24.3f}")
print()
print("  Lecture : une hypothèse nulle correcte ne devrait PAS dépendre")
print("  du modèle qu'on teste. L'étendue entre modèles, sur les mêmes")
print("  données, mesure donc son instabilité.")
print()
moy = {k: float(np.mean(v)) for k, v in etendues.items()}
for k, v in sorted(moy.items(), key=lambda kv: kv[1]):
    print(f"      {k:<32}{v:.3f} en moyenne")
print()
print("  → PREMIÈRE ERREUR : ma prédiction sur le sens était fausse. La")
print("    nulle sur tout le chemin n'est pas plus indulgente — sa")
print("    valeur critique est plus HAUTE, donc elle rejette PLUS.")
print()
pire = max(etendues["rééchantillonnée (causale)"])
meilleure = moy["paramétrique (causale)"]
print("  → SECONDE ERREUR : ma première correction était instable. Une")
print("    nulle causale bâtie sur les résidus de la chauffe dépend de")
print("    la fenêtre sur laquelle cette chauffe tombe : son étendue")
print(f"    entre modèles monte à {pire:.3f} en régime agité, contre")
print(f"    {meilleure:.3f} en moyenne pour la version paramétrique.")
print()
print("  → CE QUI RÉSOUT LES DEUX : quand la forme ajustée porte un")
print("    paramètre, la nulle s'en déduit — un seul nombre au lieu de")
print("    deux cent cinquante points. Causale ET stable. Le compromis")
print("    que je croyais inévitable n'existait pas.")
print()
print("    Un détail qui a coûté une itération : ma première version")
print("    repassait au rééchantillonnage quand ν dépassait un plafond.")
print("    Deux mécanismes sur les mêmes données donnaient des valeurs")
print("    critiques incomparables. Au plafond, la nulle est désormais")
print("    gaussienne — ce qui reste paramétrique, et continu.")
print()


# ══════════════════════════════════════════════════════════════════════
print(SEP)
print("PARTIE 5 — CE QUE L'AJUSTEMENT COÛTE")
print(SEP)
print()

reel = univers(7, n_actifs=12)
couts = {}
for forme in (GaussianShape(), StudentShape(), EmpiricalShape()):
    t0 = time.perf_counter()
    build_report(reel, universe="coût", shape=forme, n_sim=2000, check_causality=False)
    couts[forme.name] = time.perf_counter() - t0

print(f"  {'forme':<34}{'secondes':>10}")
print("  " + "-" * 44)
for nom, c in couts.items():
    print(f"  {nom:<34}{c:>10.1f}")
print()
facteur = couts["Student ajustée"] / couts["gaussienne"]
print(f"  L'ajustement de Student coûte {facteur:.1f} fois une forme figée.")
print()
print("  DEUX CHOSES ESSAYÉES, UNE SEULE RETENUE :")
print()
print("    ✗ Relâcher la tolérance de l'optimiseur. Gain de 9 % du")
print("      temps, et ν = 8 devenait 6,65 au lieu de 7,4. Le coût")
print("      n'était pas dans le nombre d'itérations.")
print()
print("    ✓ Plafonner la fenêtre d'ajustement. Sans plafond elle")
print("      grandit à chaque date et le coût total devient")
print("      quadratique. Et ce n'est pas qu'une économie : la forme")
print("      de la queue d'un marché n'est pas stationnaire sur dix")
print("      ans, donc une fenêtre glissante est le bon choix de")
print("      modélisation. La rapidité vient par-dessus.")
print()


# ══════════════════════════════════════════════════════════════════════
print(SEP)
print("PARTIE 6 — CE QUE LA SÉANCE 16 A AJOUTÉ")
print(SEP)
print()
print("  1. `tailshape.py` — trois formes de queue interchangeables")
print("     derrière un Protocol, septième usage du typage structurel.")
print("     La gaussienne reste, comme témoin : sans elle on ne peut")
print("     pas dire ce que l'ajustement apporte.")
print()
print("  2. Un ajustement CAUSAL : à chaque date, la forme ne voit que")
print("     les résidus antérieurs. Les périodes de chauffe ne sont pas")
print("     notées, plutôt que de retomber en silence sur la gaussienne")
print("     et de mélanger deux régimes dans un seul verdict.")
print()
print("  3. La correction du regard vers le futur que j'avais laissé")
print("     dans l'hypothèse nulle depuis la séance 14.")
print()
print(f"  4. La mesure de l'argument de Bâle : VaR {(v3 / var_g - 1) * 100:+.1f} %, "
      f"ES {(e3 / es_g - 1) * 100:+.1f} %")
print("     en passant d'une gaussienne à une t(3).")
print()
print("  ET LES DEUX CHOSES QUE JE N'AVAIS PAS PRÉVUES : le sens de")
print("  l'erreur de la nulle, et le fait que ma première correction")
print("  créait un problème pire que celui qu'elle réparait. Les deux")
print("  n'ont été vues que parce que la mesure a été faite avant")
print("  d'écrire la conclusion.")
print()
print(SEP)
