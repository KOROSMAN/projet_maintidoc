"""Pipeline RAG : rechercher les passages utiles, puis faire rédiger la réponse par Qwen.

    question -> recherche Qdrant (top k) -> contexte numéroté [1] [2] ... -> Qwen (Ollama)
             -> réponse fondée sur le contexte, avec citations [n] -> sources (fichier, page)
"""
import ollama

from config import MODELE_LLM, OLLAMA_URL
from corpus import marque_citee
from indexation import charger_index, filtres

CONSIGNE_SYSTEME = """Tu es MaintiDoc, un assistant pour les techniciens de maintenance.
Règles :
1. Réponds UNIQUEMENT à partir des extraits fournis dans le CONTEXTE.
2. Après chaque information, cite sa source avec son numéro entre crochets, par exemple [2].
3. Si le contexte ne contient pas la réponse, dis-le clairement : « Je ne trouve pas cette information
   dans la documentation. » N'invente jamais de valeur, de référence ou de procédure.
4. Réponds dans la langue de la question, de façon claire et concrète (étapes numérotées si c'est une procédure).
5. Tu ne pilotes aucune machine et ne garantis aucun diagnostic : pour toute intervention,
   rappelle de suivre les consignes de sécurité du manuel.
6. Ne mélange pas les informations de machines ou de composants différents : vérifie que chaque valeur
   (type d'huile, quantité, fréquence) concerne bien l'élément demandé dans la question.
7. Un tableau de dépannage contient plusieurs symptômes : n'utilise que la ligne qui correspond à la question."""

_index = None


def index():
    """L'index Qdrant, ouvert une seule fois puis réutilisé."""
    global _index
    if _index is None:
        _index = charger_index()
    return _index


def rechercher(question, k=5, type_=None, fichier=None, utilisateur=None, famille=None, anciennes=False,
               marque=None):
    """Les k passages les plus proches de la question, parmi ceux que l'utilisateur a le droit de lire.
    Filtres optionnels : type, fichier, famille d'équipements, anciennes versions.
    Si une marque est nommée, les manuels des autres marques sont exclus."""
    marque = marque or marque_citee(question)
    chercheur = index().as_retriever(
        similarity_top_k=k, filters=filtres(utilisateur, type_, fichier, famille, anciennes, marque))
    return chercheur.retrieve(question)


def formater_contexte(resultats):
    """Numérote les passages : c'est ce numéro que le LLM citera."""
    blocs = []
    for numero, r in enumerate(resultats, start=1):
        m = r.metadata
        texte = r.text.replace("<br>", " ")      # tableaux : retours à la ligne des cellules
        blocs.append(f"[{numero}] ({m['document']}. Source : {m['fichier']}, page {m['page']}, {m['type']})\n{texte}")
    return "\n\n".join(blocs)


def construire_messages(question, contexte):
    return [
        {"role": "system", "content": CONSIGNE_SYSTEME},
        {"role": "user", "content": f"CONTEXTE :\n{contexte}\n\nQUESTION : {question}"},
    ]


def generer(messages):
    """Appel au LLM local (Qwen via Ollama). Température basse : réponses factuelles."""
    client = ollama.Client(host=OLLAMA_URL)
    reponse = client.chat(model=MODELE_LLM, messages=messages, options={"temperature": 0.1})
    return reponse["message"]["content"].strip()


def sources(resultats):
    """Liste lisible des sources, dans l'ordre des numéros [1], [2]..."""
    return [{"numero": n, "fichier": r.metadata["fichier"], "page": r.metadata["page"],
             "type": r.metadata["type"], "document": r.metadata["document"],
             "version": r.metadata["version"], "score": round(r.score or 0, 3),
             "image_path": r.metadata.get("image_path"), "extrait": r.text[:300]}
            for n, r in enumerate(resultats, start=1)]


def repondre(question, k=5, fichier=None, utilisateur=None):
    """Le pipeline RAG complet."""
    resultats = rechercher(question, k=k, fichier=fichier, utilisateur=utilisateur)
    reponse = generer(construire_messages(question, formater_contexte(resultats)))
    return {"question": question, "reponse": reponse, "sources": sources(resultats)}


if __name__ == "__main__":
    import logging
    logging.getLogger("httpx").setLevel(logging.WARNING)

    resultat = repondre("À quelle fréquence faut-il changer l'huile de la poupée ?")
    print(resultat["reponse"], "\n")
    for s in resultat["sources"]:
        print(f"[{s['numero']}] {s['fichier']} p.{s['page']} ({s['type']}) score {s['score']}")
