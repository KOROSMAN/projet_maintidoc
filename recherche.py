"""Recherche multimodale : trois recherches, une fusion, puis un reranker.

    question ─┬─► texte et tableaux        (bge-m3) ─┐
              ├─► descriptions des figures (bge-m3) ─┼─► fusion RRF ─► reranker ─► les k meilleurs
              └─► figures elles-mêmes      (CLIP)   ─┘

- Les scores des trois recherches ne se comparent pas (échelles différentes) : la fusion utilise donc les RANGS.
- Les droits d'accès, les versions et la marque sont filtrés par Qdrant dans chacune des trois recherches.
"""
from llama_index.core.schema import NodeWithScore
from llama_index.core.vector_stores import VectorStoreQuery

from config import CANDIDATS_FIGURES, CANDIDATS_TEXTE, MODELE_RERANKER
from images import rechercher_images_clip
from indexation import filtres, modele_embedding, vector_store
from lexique import traduire_termes
from parc import equipement_cite, sans_identifiant
from reranker import reclasser

K_RRF = 60      # valeur habituelle : un premier rang compte un peu plus qu'un dixième, sans écraser les autres


def _cle(noeud):
    """Le même passage trouvé par deux recherches ne doit apparaître qu'une fois."""
    m = noeud.metadata
    return m.get("image_path") if m["type"] == "image" else (m["fichier"], m["page"], noeud.text)


def fusionner(*listes):
    """Reciprocal Rank Fusion : chaque liste donne 1 / (60 + rang) à ses résultats, et on additionne.
    Un passage bien placé dans deux listes passe devant un passage bien placé dans une seule."""
    noeuds, scores = {}, {}
    for liste in listes:
        for rang, noeud in enumerate(liste, start=1):
            cle = _cle(noeud)
            noeuds.setdefault(cle, noeud)
            scores[cle] = scores.get(cle, 0) + 1 / (K_RRF + rang)
    return [NodeWithScore(node=noeuds[c], score=scores[c]) for c in sorted(scores, key=scores.get, reverse=True)]


def rechercher(question, k=5, type_=None, fichier=None, utilisateur=None, famille=None, anciennes=False,
               marque=None, manuel=None, reranker=MODELE_RERANKER):
    """Les k passages les plus utiles, parmi ceux que l'utilisateur a le droit de lire.
    Filtres optionnels : type ("texte", "tableau" ou "image"), fichier, famille d'équipements, anciennes versions.
    Si une marque, un modèle ou une machine du parc est nommé, les manuels des autres machines sont exclus.
    reranker=None : s'arrête après la fusion (pour comparer)."""
    communs = {"utilisateur": utilisateur, "fichier": fichier, "famille": famille, "anciennes": anciennes,
               **({"marque": marque, "manuel": manuel} if marque or manuel else equipement_cite(question))}
    question = traduire_termes(sans_identifiant(question))
    vecteur = modele_embedding().get_query_embedding(question)

    def par_le_sens(types, nombre):
        return vector_store().query(VectorStoreQuery(query_embedding=vecteur, similarity_top_k=nombre,
                                                     filters=filtres(type_=types, **communs))).nodes

    listes = []
    if type_ != "image":
        listes.append(par_le_sens([type_] if type_ else ["texte", "tableau"], CANDIDATS_TEXTE))
    if type_ in (None, "image"):
        listes.append(par_le_sens(["image"], CANDIDATS_FIGURES))
        listes.append([noeud for noeud, _ in rechercher_images_clip(question, CANDIDATS_FIGURES, **communs)])
    resultats = fusionner(*listes)              # tout est relu par le reranker : une figure n'évince aucun texte
    return (reclasser(question, resultats, reranker) if reranker else resultats)[:k]
