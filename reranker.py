"""Reranker : relit chaque passage AVEC la question, puis les remet dans l'ordre.

    recherche vectorielle : la question et le passage sont transformés en vecteurs séparément -> rapide, approximatif
    reranker              : le modèle lit la question et le passage ensemble                  -> lent, plus précis

On cherche donc large avec les vecteurs (une vingtaine de passages), puis le reranker choisit les meilleurs.
Modèle : petit (118 millions de paramètres), multilingue, à poids ouverts ; il tourne sur le processeur
pour laisser la carte graphique à Ollama.
"""
from functools import lru_cache

from config import MODELE_RERANKER

LONGUEUR_MAX = 384      # tokens lus : question + passage
TAILLE_LOT = 4          # petits lots de textes de longueur proche : deux fois plus rapide sur processeur que 32


@lru_cache(maxsize=2)
def modele(nom=MODELE_RERANKER):
    from sentence_transformers import CrossEncoder
    import torch
    torch.set_num_threads(min(6, torch.get_num_threads()))      # au-delà, les cœurs lents ralentissent les autres
    return CrossEncoder(nom, max_length=LONGUEUR_MAX, device="cpu")


def texte_a_lire(noeud):
    """Le titre du document dit de quelle machine parle le passage : le reranker en a besoin."""
    return f"{noeud.metadata['document']}\n{noeud.text.replace('<br>', ' ')}"


def reclasser(question, resultats, nom=MODELE_RERANKER):
    """Les mêmes résultats, du plus au moins pertinent. Leur score devient celui du reranker (0 à 1)."""
    if not resultats:
        return []
    import torch
    scores = modele(nom).predict([(question, texte_a_lire(r.node)) for r in resultats],
                                 activation_fn=torch.nn.Sigmoid(), batch_size=TAILLE_LOT, show_progress_bar=False)
    for r, score in zip(resultats, scores):
        r.score = float(score)
    return sorted(resultats, key=lambda r: r.score, reverse=True)
