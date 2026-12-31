"""Adaptation du reranker (fine-tuning) et comparaison : sans reranker / reranker initial / reranker adapté.

    exemples d'entraînement ─► plusieurs réglages essayés ─► le meilleur sur la VALIDATION ─► mesuré une fois sur le TEST

    python jeu_reranker.py assembler         -> prépare les exemples et les textes
    python adaptation_reranker.py preparer        puis   python jeu_reranker.py juger assembler
                                             -> contre-exemples : ce que le reranker initial place en tête à tort
    python adaptation_reranker.py entrainer  -> modeles/reranker-maintidoc-v1 (quelques minutes sur carte graphique)
    python adaptation_reranker.py preparer_test   puis   python jeu_reranker.py juger assembler
                                             -> étiquettes du test, relues sans savoir quelle configuration les propose
    python adaptation_reranker.py comparer   -> nDCG@5 et MRR@10 des trois configurations

Ce fichier n'a besoin que de PyTorch et sentence-transformers : l'entraînement peut se faire sur une autre machine.
"""
import hashlib
import json
import math
import random
import sys
import time
from datetime import date

from config import (DOSSIER_DATA, DOSSIER_MODELES, MODELE_RERANKER_INITIAL, RERANKER_ADAPTE)
from reranker import LONGUEUR_MAX

EXEMPLES = DOSSIER_DATA / "reranker" / "exemples.jsonl"
RESULTATS = DOSSIER_DATA / "reranker" / "resultats.json"
TEXTES = DOSSIER_DATA / "cache" / "reranker" / "textes.json"      # textes des passages : non versionnés
PREMIERS = TEXTES.with_name("premiers.json")                      # passages à faire relire par jeu_reranker.py juger
QUESTIONS_PAR_LOT, NEGATIFS = 8, 3
EPOQUES = 4
REGLAGES = [{"pas": 2e-5}, {"pas": 5e-5}]          # taille des corrections : prudente ou plus forte


# ---------------------------------------------------------------- 1. Mesures

def ndcg(pertinences, total, k=5):
    """1 = tous les passages utiles sont en tête. Un passage utile compte moins s'il est plus bas."""
    ideal = sum(1 / math.log2(rang + 2) for rang in range(min(total, k)))
    return sum(p / math.log2(rang + 2) for rang, p in enumerate(pertinences[:k])) / ideal


def mrr(pertinences, k=10):
    """1 / rang du premier passage utile (0 s'il n'est pas dans les k premiers)."""
    return next((1 / rang for rang, p in enumerate(pertinences[:k], start=1) if p), 0.0)


def mesurer(ordres, exemples):
    """ordres : pour chaque question, les passages du premier au dernier. Une valeur par question."""
    lignes = []
    for ordre, e in zip(ordres, exemples):
        utiles = set(e["positifs"])
        pertinences = [c in utiles for c in ordre]
        lignes.append({"ndcg5": ndcg(pertinences, len(utiles)), "mrr10": mrr(pertinences), "premier": float(pertinences[0])})
    return lignes


def moyenne(lignes, mesure):
    return sum(l[mesure] for l in lignes) / len(lignes)


def intervalle(valeurs, tirages=2000):
    """Intervalle à 95 % par rééchantillonnage : jusqu'où la moyenne bougerait avec d'autres questions semblables."""
    hasard = random.Random(0)
    moyennes = sorted(sum(hasard.choices(valeurs, k=len(valeurs))) / len(valeurs) for _ in range(tirages))
    return moyennes[int(0.025 * tirages)], moyennes[int(0.975 * tirages)]


# ---------------------------------------------------------------- 2. Lecture des exemples et classement

def lire(partie):
    return [e for e in map(json.loads, EXEMPLES.read_text(encoding="utf-8").splitlines()) if e["partie"] == partie]


def lire_textes():
    return json.loads(TEXTES.read_text(encoding="utf-8"))


def charger(nom):
    import torch
    from sentence_transformers import CrossEncoder
    return CrossEncoder(str(nom), max_length=LONGUEUR_MAX, device="cuda" if torch.cuda.is_available() else "cpu")


def classer(modele, exemples, textes):
    """L'ordre donné par un modèle, et les scores (0 à 1). modele=None : l'ordre de la fusion, sans reranker."""
    if modele is None:
        return [e["candidats"] for e in exemples], None
    import torch
    paires = [(textes["questions"][e["id"]], textes["passages"][c]) for e in exemples for c in e["candidats"]]
    scores = iter(modele.predict(paires, activation_fn=torch.nn.Sigmoid(), batch_size=64, show_progress_bar=False).tolist())
    notes = [{c: next(scores) for c in e["candidats"]} for e in exemples]
    return [sorted(n, key=n.get, reverse=True) for n in notes], notes


def _a_faire_relire(nouveaux):
    """Ajoute les passages à relire, question par question, à ceux déjà demandés."""
    anciens = json.loads(PREMIERS.read_text(encoding="utf-8")) if PREMIERS.exists() else {}
    PREMIERS.write_text(json.dumps(anciens | nouveaux), encoding="utf-8")


# ---------------------------------------------------------------- 3. Entraînement

def preparer():
    """Entraînement et validation : les passages dans l'ordre du reranker initial. Ses premiers sont ses erreurs probables."""
    exemples = lire("entrainement") + lire("validation")
    ordres, _ = classer(charger(MODELE_RERANKER_INITIAL), exemples, lire_textes())
    _a_faire_relire({e["id"]: ordre for e, ordre in zip(exemples, ordres)})
    print(f"{len(exemples)} questions classées par le reranker initial")


def _perte(logits, etiquettes):
    """Chaque passage est jugé seul, « utile » ou « pas utile » : le score reste comparable à SEUIL_PERTINENCE.
    Un passage utile pèse autant que ses contre-exemples réunis."""
    import torch
    poids = torch.where(etiquettes > 0, float(NEGATIFS), 1.0)
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, etiquettes, weight=poids)


def _un_entrainement(exemples, validation, textes, pas, graine=0, afficher=print):
    """Entraîne et garde la meilleure époque sur la validation. Époque 0 = le modèle initial."""
    import torch
    hasard = random.Random(graine)
    torch.manual_seed(graine)
    ce = charger(MODELE_RERANKER_INITIAL)
    reseau, appareil = ce.model, ce.device
    lots_par_epoque = math.ceil(len(exemples) / QUESTIONS_PAR_LOT)
    etapes = lots_par_epoque * EPOQUES
    optimiseur = torch.optim.AdamW(reseau.parameters(), lr=pas, weight_decay=0.01)
    # Le pas monte doucement, puis redescend jusqu'à zéro
    rythme = torch.optim.lr_scheduler.LambdaLR(optimiseur, lambda n: min((n + 1) / (0.1 * etapes), (etapes - n) / (0.9 * etapes)))

    ordres, _ = classer(ce, validation, textes)
    meilleur = {"ndcg5": moyenne(mesurer(ordres, validation), "ndcg5"), "epoque": 0, "poids": None}
    courbe = [meilleur["ndcg5"]]
    for epoque in range(1, EPOQUES + 1):
        reseau.train()
        melange = hasard.sample(exemples, len(exemples))
        for debut in range(0, len(melange), QUESTIONS_PAR_LOT):
            questions, passages, etiquettes = [], [], []
            for e in melange[debut:debut + QUESTIONS_PAR_LOT]:
                groupe = [hasard.choice(e["positifs"])] + hasard.sample(e["negatifs"], min(NEGATIFS, len(e["negatifs"])))
                questions += [textes["questions"][e["id"]]] * len(groupe)
                passages += [textes["passages"][c] for c in groupe]
                etiquettes += [1.0] + [0.0] * (len(groupe) - 1)
            entrees = ce.tokenizer(questions, passages, truncation=True, max_length=LONGUEUR_MAX, padding=True, return_tensors="pt").to(appareil)
            with torch.autocast(appareil.type, dtype=torch.bfloat16, enabled=appareil.type == "cuda"):
                logits = reseau(**entrees).logits.squeeze(-1).float()
                valeur = _perte(logits, torch.tensor(etiquettes, device=appareil))
            valeur.backward()
            torch.nn.utils.clip_grad_norm_(reseau.parameters(), 1.0)
            optimiseur.step()
            rythme.step()
            optimiseur.zero_grad()
        reseau.eval()
        ordres, _ = classer(ce, validation, textes)
        note = moyenne(mesurer(ordres, validation), "ndcg5")
        courbe.append(note)
        if note > meilleur["ndcg5"]:
            meilleur = {"ndcg5": note, "epoque": epoque, "poids": {n: p.detach().cpu().clone() for n, p in reseau.state_dict().items()}}
    afficher(f"pas={pas:.0e} graine={graine} validation nDCG@5 par époque : {' '.join(f'{n:.3f}' for n in courbe)}")
    if meilleur["poids"]:
        reseau.load_state_dict(meilleur["poids"])
    return ce, {"pas": pas, "graine": graine, "epoque": meilleur["epoque"], "ndcg5_validation": round(meilleur["ndcg5"], 4),
                "courbe": [round(n, 4) for n in courbe]}


def _empreinte(fichier):
    return hashlib.sha256(fichier.read_bytes()).hexdigest()


def _revision(nom):
    """Version exacte du modèle téléchargé, lue dans le cache de Hugging Face."""
    from pathlib import Path
    from huggingface_hub import try_to_load_from_cache
    chemin = try_to_load_from_cache(nom, "config.json")
    return Path(chemin).parent.name if isinstance(chemin, str) else None


def entrainer():
    exemples, validation, textes = [e for e in lire("entrainement") if e["negatifs"]], lire("validation"), lire_textes()
    print(f"{len(exemples)} questions d'entraînement, {len(validation)} de validation", flush=True)
    debut, essais, meilleur, modele = time.time(), [], None, None
    for reglage in REGLAGES:
        ce, essai = _un_entrainement(exemples, validation, textes, **reglage)
        essais.append(essai)
        if meilleur is None or essai["ndcg5_validation"] > meilleur["ndcg5_validation"]:
            modele, meilleur = ce, essai
    dossier = DOSSIER_MODELES / RERANKER_ADAPTE
    dossier.mkdir(parents=True, exist_ok=True)
    modele.save_pretrained(str(dossier))
    fiche = {"nom": RERANKER_ADAPTE, "date": date.today().isoformat(), "modele_initial": MODELE_RERANKER_INITIAL,
             "revision_initiale": _revision(MODELE_RERANKER_INITIAL),
             "exemples_sha256": hashlib.sha256(json.dumps([exemples, validation], sort_keys=True).encode()).hexdigest(),
             "poids_sha256": _empreinte(dossier / "model.safetensors"),
             "questions": {p: len(lire(p)) for p in ("entrainement", "validation", "test")},
             "longueur_max": LONGUEUR_MAX, "epoques": EPOQUES, "questions_par_lot": QUESTIONS_PAR_LOT, "contre_exemples": NEGATIFS,
             "reglage_retenu": meilleur, "essais": essais}
    (dossier / "fiche.json").write_text(json.dumps(fiche, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Retenu : {meilleur} | {time.time() - debut:.0f} s | {dossier}")


# ---------------------------------------------------------------- 4. Comparaison sur le test

CONFIGURATIONS = {"sans reranker": None, "reranker initial": MODELE_RERANKER_INITIAL, "reranker adapté": DOSSIER_MODELES / RERANKER_ADAPTE}


def preparer_test():
    """Les 10 premiers passages de chaque configuration, mélangés par ordre d'empreinte : la relecture se fait à l'aveugle."""
    test, textes = lire("test"), lire_textes()
    ordres = [classer(charger(chemin) if chemin else None, test, textes)[0] for chemin in CONFIGURATIONS.values()]
    premiers = {e["id"]: sorted({c for ordre in ordres for c in ordre[i][:10]}) for i, e in enumerate(test)}
    _a_faire_relire(premiers)
    print(f"{sum(map(len, premiers.values()))} passages à relire pour {len(test)} questions")


def comparer():
    """Seulement les questions dont tous les passages à relire l'ont été : un bon passage non relu compterait comme une erreur."""
    premiers, textes = json.loads(PREMIERS.read_text(encoding="utf-8")), lire_textes()
    test = [e for e in lire("test") if set(premiers[e["id"]]) <= {*e["positifs"], *e["negatifs"]}]
    mesures, notes = {}, {}
    for nom, chemin in CONFIGURATIONS.items():
        ordres, notes[nom] = classer(charger(chemin) if chemin else None, test, textes)
        mesures[nom] = mesurer(ordres, test)
    trouvables = sum(bool(set(e["positifs"]) & set(e["candidats"])) for e in test)
    resultat = {"questions": len(test), "bon_passage_parmi_les_candidats": trouvables, "configurations": {}, "ecarts": {}}
    print(f"{len(test)} questions de test, jamais vues ; un bon passage est parmi les candidats pour {trouvables} d'entre elles\n")
    for nom, lignes in mesures.items():
        resultat["configurations"][nom] = {m: {"moyenne": round(moyenne(lignes, m), 4), "intervalle_95": [round(b, 4) for b in intervalle([l[m] for l in lignes])]}
                                           for m in ("ndcg5", "mrr10", "premier")}
        c = resultat["configurations"][nom]
        print(f"{nom:18s} nDCG@5 {c['ndcg5']['moyenne']:.3f} {c['ndcg5']['intervalle_95']}  MRR@10 {c['mrr10']['moyenne']:.3f} "
              f"{c['mrr10']['intervalle_95']}  bon passage en 1er {c['premier']['moyenne']:.0%}")
    # Écart question par question : plus fiable que de comparer deux intervalles
    for avant in ("sans reranker", "reranker initial"):
        for m in ("ndcg5", "mrr10"):
            ecarts = [b[m] - a[m] for a, b in zip(mesures[avant], mesures["reranker adapté"])]
            bas, haut = intervalle(ecarts)
            resultat["ecarts"][f"adapté - {avant} ({m})"] = {"moyenne": round(sum(ecarts) / len(ecarts), 4), "intervalle_95": [round(bas, 4), round(haut, 4)],
                                                            "mieux": sum(x > 1e-9 for x in ecarts), "moins_bien": sum(x < -1e-9 for x in ecarts)}
            print(f"adapté - {avant:17s} {m} : {sum(ecarts) / len(ecarts):+.3f} [{bas:+.3f} ; {haut:+.3f}]")
    RESULTATS.write_text(json.dumps(resultat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return resultat


if __name__ == "__main__":
    import logging
    logging.getLogger("httpx").setLevel(logging.WARNING)
    sys.stdout.reconfigure(encoding="utf-8")
    {"preparer": preparer, "entrainer": entrainer, "preparer_test": preparer_test, "comparer": comparer}[sys.argv[1]]()
