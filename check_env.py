"""Vérifie que tout est prêt : services, modèles, et versions des modèles et des consignes (prompts).

    python check_env.py                 -> compare avec les versions testées (modeles/versions.json)
    python check_env.py enregistrer     -> enregistre les versions actuelles comme référence, après avoir refait les tests
"""
import hashlib
import json
import sys

import httpx
import psycopg

from config import (DOSSIER_MODELES, MODELE_EMBEDDING, MODELE_LLM, MODELE_RERANKER,
                    MODELE_RERANKER_INITIAL, MODELE_VISION, OLLAMA_URL, QDRANT_URL)

VERSIONS = DOSSIER_MODELES / "versions.json"


def consignes():
    """{nom: empreinte} de chaque consigne envoyée à un LLM. Leur texte est dans le code, donc versionné par Git."""
    import agent
    import images
    import orchestrateur
    import rag
    return {f"{module.__name__}.{nom}": hashlib.sha256(texte.encode()).hexdigest()[:12]
            for module in (rag, agent, orchestrateur, images)
            for nom, texte in sorted(vars(module).items()) if nom.startswith("CONSIGNE_")}


def modeles_ollama():
    """{modèle: empreinte} des modèles utilisés ; None s'il n'est pas installé."""
    installes = {m["name"]: m["digest"][:12] for m in httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()["models"]}
    return {nom: installes.get(nom if ":" in nom else f"{nom}:latest") for nom in (MODELE_LLM, MODELE_EMBEDDING, MODELE_VISION)}


def verifier(nom, fonction):
    try:
        print(f"✔ {nom} : {fonction()}")
        return True
    except Exception as erreur:
        print(f"✘ {nom} : {type(erreur).__name__}")
        return False


def version_postgresql():
    from tickets import connexion_sql
    with connexion_sql() as connexion:
        return connexion.execute("SHOW server_version").fetchone()[0]


if __name__ == "__main__":
    bon = verifier("Qdrant", lambda: httpx.get(QDRANT_URL, timeout=5).json()["version"])
    bon &= verifier("PostgreSQL", version_postgresql)
    bon &= verifier("Ollama", lambda: httpx.get(f"{OLLAMA_URL}/api/version", timeout=5).json()["version"])
    if not bon:
        sys.exit("Un service ne répond pas : docker compose up -d, et ouvrez Ollama.")

    actuelles = {"ollama": modeles_ollama(), "consignes": consignes()}
    if sys.argv[1:] == ["enregistrer"]:
        anciennes = json.loads(VERSIONS.read_text(encoding="utf-8")) if VERSIONS.exists() else {}
        VERSIONS.write_text(json.dumps({**anciennes, **actuelles}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("Versions enregistrées dans", VERSIONS.name)
    reference = json.loads(VERSIONS.read_text(encoding="utf-8"))
    for groupe, valeurs in actuelles.items():
        for nom, version in valeurs.items():
            if version is None:
                print(f"✘ {nom} n'est pas installé : ollama pull {nom}")
            elif version != reference[groupe].get(nom):
                print(f"⚠ {nom} a changé depuis les derniers tests : relancez python evaluation.py lancer")
    print("Reranker :", "initial" if MODELE_RERANKER == MODELE_RERANKER_INITIAL else "adapté (reranker-maintidoc-v1)")
