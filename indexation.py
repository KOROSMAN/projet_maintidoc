"""Indexation : découpage en chunks, calcul des embeddings, stockage dans Qdrant.

Chaîne :  extraction.py  ->  chunks (TextNode)  ->  bge-m3 (Ollama)  ->  Qdrant
"""
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import FilterCondition, FilterOperator, MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from config import (CHEVAUCHEMENT, COLLECTION_TEXTE, DIMENSION_EMBEDDING, MODELE_EMBEDDING,
                    OLLAMA_URL, QDRANT_URL, TAILLE_CHUNK)
from corpus import EN_VIGUEUR, autres_manuels, etiquettes
from extraction import extraire_tout
from utilisateurs import niveaux_accessibles

# Étiquettes utiles pour filtrer et citer, mais qu'on ne mélange pas au texte
# transformé en vecteur (elles n'aident pas à trouver le bon passage).
# Le titre du document, lui, reste mélangé au texte : il dit de quelle machine parle le passage.
CLES_HORS_EMBEDDING = ["fichier", "page", "type", "image_path", "ocr", "famille", "marque", "version",
                       "statut", "acces"]
MOTS_MIN_PASSAGE = 8
ETIQUETTES_FILTRES = ["fichier", "type", "famille", "marque", "statut", "acces"]


@lru_cache(maxsize=1)
def client_qdrant():
    """Connexion à Qdrant, ouverte une seule fois."""
    return QdrantClient(url=QDRANT_URL, timeout=30)


def modele_embedding():
    """bge-m3, servi par Ollama : transforme un texte en vecteur de 1024 nombres."""
    return OllamaEmbedding(model_name=MODELE_EMBEDDING, base_url=OLLAMA_URL)


def vector_store(collection=COLLECTION_TEXTE, dimension=DIMENSION_EMBEDDING):
    """La collection Qdrant, créée si besoin. Une collection = des points (vecteur + étiquettes)."""
    client = client_qdrant()
    if not client.collection_exists(collection):
        # Qdrant construit un index HNSW : recherche rapide des vecteurs proches, en distance cosinus
        client.create_collection(collection, vectors_config=models.VectorParams(
            size=dimension, distance=models.Distance.COSINE))
        for etiquette in ETIQUETTES_FILTRES:
            client.create_payload_index(collection, etiquette, models.PayloadSchemaType.KEYWORD)
    return QdrantVectorStore(client=client, collection_name=collection)


def preparer_noeuds(contenu):
    """Transforme le contenu extrait en morceaux (TextNode) prêts à être vectorisés.

    - Texte : découpé en chunks d'environ TAILLE_CHUNK tokens. Les fragments presque sans mots
      (numéros de pièces isolés d'un schéma) sont écartés.
    - Tableaux : gardés entiers (couper un tableau séparerait un symptôme de sa solution).
    """
    decoupeur = SentenceSplitter(chunk_size=TAILLE_CHUNK, chunk_overlap=CHEVAUCHEMENT)
    noeuds = [n for n in decoupeur.get_nodes_from_documents(contenu["texte"])
              if len(re.findall(r"[^\W\d_]{3,}", n.text)) >= MOTS_MIN_PASSAGE]
    noeuds += [TextNode(text=t.text, metadata=dict(t.metadata)) for t in contenu["tableaux"]]
    for noeud in noeuds:
        noeud.metadata.update(etiquettes(noeud.metadata["fichier"]))     # version, droits d'accès...
        noeud.excluded_embed_metadata_keys = CLES_HORS_EMBEDDING
        noeud.excluded_llm_metadata_keys = ["image_path"]
    return noeuds


def supprimer_fichier(nom_fichier, collection=COLLECTION_TEXTE, types=None):
    """Supprime les points d'un PDF déjà indexé (éventuellement seulement certains types),
    pour pouvoir le réindexer sans doublons."""
    if not client_qdrant().collection_exists(collection):
        return
    conditions = [models.FieldCondition(key="fichier", match=models.MatchValue(value=nom_fichier))]
    if types:
        conditions.append(models.FieldCondition(key="type", match=models.MatchAny(any=list(types))))
    client_qdrant().delete(collection, points_selector=models.Filter(must=conditions), wait=True)


def indexer_noeuds(noeuds, collection=COLLECTION_TEXTE):
    """Calcule les embeddings des nœuds et les enregistre dans Qdrant."""
    contexte = StorageContext.from_defaults(vector_store=vector_store(collection))
    return VectorStoreIndex(noeuds, storage_context=contexte,
                            embed_model=modele_embedding(), show_progress=True)


def indexer_pdf(chemin_pdf, pages=None):
    """Extraction + découpage + indexation d'un PDF. Renvoie le contenu extrait et les nœuds."""
    contenu = extraire_tout(chemin_pdf, pages, images=False)
    noeuds = preparer_noeuds(contenu)
    supprimer_fichier(Path(chemin_pdf).name, types=["texte", "tableau"])
    indexer_noeuds(noeuds)
    return contenu, noeuds


def filtres(utilisateur=None, type_=None, fichier=None, famille=None, anciennes=False, marque=None,
            manuel=None):
    """Filtres appliqués PAR QDRANT, avant la recherche : un passage interdit n'arrive jamais au LLM.
    Sans utilisateur, seuls les documents généraux sont visibles."""
    conditions = [MetadataFilter(key="acces", value=niveaux_accessibles(utilisateur), operator=FilterOperator.IN)]
    if not anciennes:                          # par défaut, on ignore les versions remplacées
        conditions.append(MetadataFilter(key="statut", value=EN_VIGUEUR))
    if type_:                                  # un type, ou une liste de types
        conditions.append(MetadataFilter(key="type", value=[type_] if isinstance(type_, str) else type_,
                                         operator=FilterOperator.IN))
    if fichier:
        conditions.append(MetadataFilter(key="fichier", value=fichier))
    if famille:
        conditions.append(MetadataFilter(key="famille", value=[famille, "commun"], operator=FilterOperator.IN))
    if marque or manuel:       # question sur un LeBlond : jamais l'huile du manuel South Bend
        conditions.append(MetadataFilter(key="fichier", value=autres_manuels(marque, manuel), operator=FilterOperator.NIN))
    return MetadataFilters(filters=conditions, condition=FilterCondition.AND)


def charger_index(collection=COLLECTION_TEXTE):
    """Ouvre l'index déjà rempli dans Qdrant (sans rien recalculer)."""
    return VectorStoreIndex.from_vector_store(vector_store(collection), embed_model=modele_embedding())


def statistiques(collection=COLLECTION_TEXTE):
    """[(fichier, type, nombre de points)], trié."""
    if not client_qdrant().collection_exists(collection):
        return []
    compte, suite = Counter(), None
    while True:       # Qdrant renvoie les points par pages de 1000
        points, suite = client_qdrant().scroll(collection, limit=1000, offset=suite,
                                               with_payload=["fichier", "type"], with_vectors=False)
        compte.update((p.payload["fichier"], p.payload["type"]) for p in points)
        if suite is None:
            return [(fichier, type_, nombre) for (fichier, type_), nombre in sorted(compte.items())]


if __name__ == "__main__":
    from config import PAGES_PAR_DEFAUT, PDF_ARTICLE, PDF_PAR_DEFAUT

    indexer_pdf(PDF_PAR_DEFAUT, PAGES_PAR_DEFAUT)
    indexer_pdf(PDF_ARTICLE)
    for fichier, type_, nombre in statistiques():
        print(f"{fichier:35s} {type_:8s} {nombre}")
