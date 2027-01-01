"""Suivi des modèles dans MLflow : essais d'entraînement, comparaison des rerankers, évaluation de l'application.

    docker compose exec mlflow python /maintidoc/suivi_mlflow.py        puis ouvrir http://127.0.0.1:5000

Le programme importe des mesures DÉJÀ faites : la fiche du modèle, les résultats de la comparaison et ceux des 150 scénarios.
Il ne relance aucun entraînement. On peut le relancer après une nouvelle mesure : chaque expérience est alors remplacée.
Il tourne dans le conteneur de MLflow : l'application n'en dépend pas.
"""
import json
import unicodedata
from datetime import datetime
from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag

RACINE = Path(__file__).parent
MODELE = "reranker-maintidoc"
client = MlflowClient("http://127.0.0.1:5000")


def lire(chemin):
    return json.loads((RACINE / chemin).read_text(encoding="utf-8"))


def nom_simple(texte):
    """MLflow refuse les accents dans les noms de mesures."""
    return unicodedata.normalize("NFD", texte).encode("ascii", "ignore").decode().replace(" ", "_")


def experience(nom, description):
    """Renvoie une expérience vide : les anciens essais du même nom vont dans la corbeille de MLflow."""
    existante = client.get_experiment_by_name(nom)
    if existante is None:
        return client.create_experiment(nom, tags={"mlflow.note.content": description})
    client.set_experiment_tag(existante.experiment_id, "mlflow.note.content", description)
    for essai in client.search_runs([existante.experiment_id]):
        client.delete_run(essai.info.run_id)
    return existante.experiment_id


def enregistrer(numero, nom, instant, parametres, mesures, etiquettes=None):
    """mesures : {nom: valeur, ou liste de valeurs (une par époque)}."""
    essai = client.create_run(numero, run_name=nom, start_time=instant)
    points = [Metric(nom_simple(m), v, instant, etape) for m, valeurs in mesures.items()
              for etape, v in enumerate(valeurs if isinstance(valeurs, list) else [valeurs])]
    client.log_batch(essai.info.run_id, points, [Param(c, str(v)) for c, v in parametres.items()],
                     [RunTag(c, str(v)) for c, v in {"origine": "mesure importée", **(etiquettes or {})}.items()])
    client.set_terminated(essai.info.run_id, end_time=instant)
    return essai.info.run_id


fiche = lire("modeles/reranker-maintidoc-v1/fiche.json")
resultats = lire("data/reranker/resultats.json")
evaluation = lire("data/evaluation/resultats.json")
instant = int(datetime.fromisoformat(fiche["date"]).timestamp() * 1000)

# 1. Les essais d'entraînement
numero = experience("1. Entraînement du reranker", "Un essai par pas d'apprentissage. Mesure : nDCG@5 sur la validation, à chaque époque.")
communs = {c: fiche[c] for c in ("modele_initial", "revision_initiale", "longueur_max", "epoques", "questions_par_lot", "contre_exemples")}
communs |= {f"questions_{partie}": n for partie, n in fiche["questions"].items()}
retenu = None
for essai in fiche["essais"]:
    choisi = essai["pas"] == fiche["reglage_retenu"]["pas"] and essai["graine"] == fiche["reglage_retenu"]["graine"]
    identifiant = enregistrer(numero, f"pas={essai['pas']:.0e}", instant, {"pas": essai["pas"], "graine": essai["graine"], **communs},
                              {"ndcg5_validation": essai["courbe"], "meilleur_ndcg5": essai["ndcg5_validation"]},
                              {"retenu": "oui" if choisi else "non", "exemples_sha256": fiche["exemples_sha256"]})
    retenu = identifiant if choisi else retenu

# 2. La comparaison demandée : sans reranker, initial, adapté
numero = experience("2. Comparaison des rerankers", f"{resultats['questions']} questions de test. Les intervalles à 95 % sont dans les paramètres.")
for nom, mesures in resultats["configurations"].items():
    intervalles = {f"{m}_intervalle_95": "{} à {}".format(*r["intervalle_95"]) for m, r in mesures.items()}
    enregistrer(numero, nom, instant, {"questions": resultats["questions"], **intervalles}, {m: r["moyenne"] for m, r in mesures.items()})

# 3. L'application complète
numero = experience("3. Application : 150 scénarios", "Contrôles automatiques. La relecture est dans docs/RAPPORT_EVALUATION.md.")
enregistrer(numero, "version 4.0", int((RACINE / "data/evaluation/resultats.json").stat().st_mtime * 1000), {"scenarios": evaluation["scenarios"]},
            {"reussis": evaluation["reussis"], "latence_mediane_s": evaluation["latence_mediane"], "latence_95_s": evaluation["latence_95"],
             **{f"taux_{c}": r["reussis"] / r["total"] for c, r in evaluation["categories"].items()}})

# 4. Le registre des modèles : quelle version sert dans l'application
try:
    client.delete_registered_model(MODELE)
except Exception:                                      # premier lancement : le modèle n'est pas encore enregistré
    pass
client.create_registered_model(MODELE, description="Reranker adapté au vocabulaire des tours et des compresseurs.")
version = client.create_model_version(MODELE, source=f"runs:/{retenu}/modele", run_id=retenu, tags={"poids_sha256": fiche["poids_sha256"]},
                                      description="Poids hors de MLflow : modeles/reranker-maintidoc-v1/. Gain sur le modèle initial observé, non démontré.")
client.set_registered_model_alias(MODELE, "production", version.version)
print(f"Importé : {len(fiche['essais'])} essais, {len(resultats['configurations'])} configurations, "
      f"{evaluation['scenarios']} scénarios, modèle {MODELE} version {version.version}")
