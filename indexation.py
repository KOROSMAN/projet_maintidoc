"""Indexation : découpage en chunks, calcul des embeddings, stockage dans PGVector.

Chaîne :  extraction.py  ->  chunks (TextNode)  ->  bge-m3 (Ollama)  ->  PostgreSQL + pgvector
"""
from pathlib import Path

import psycopg
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

from config import (CHEVAUCHEMENT, DIMENSION_EMBEDDING, MODELE_EMBEDDING, OLLAMA_URL,
                    PG_BASE, PG_HOTE, PG_MOT_DE_PASSE, PG_PORT, PG_UTILISATEUR,
                    TABLE_TEXTE, TAILLE_CHUNK)
from extraction import extraire_tout

# Étiquettes utiles pour filtrer et citer, mais qu'on ne mélange pas au texte
# transformé en vecteur (elles n'aident pas à trouver le bon passage).
CLES_HORS_EMBEDDING = ["fichier", "page", "type", "image_path"]


def connexion_sql():
    """Connexion directe à PostgreSQL (pour compter ou supprimer des lignes)."""
    return psycopg.connect(host=PG_HOTE, port=PG_PORT, user=PG_UTILISATEUR,
                           password=PG_MOT_DE_PASSE, dbname=PG_BASE, autocommit=True)


def modele_embedding():
    """bge-m3, servi par Ollama : transforme un texte en vecteur de 1024 nombres."""
    return OllamaEmbedding(model_name=MODELE_EMBEDDING, base_url=OLLAMA_URL)


def vector_store(table=TABLE_TEXTE, dimension=DIMENSION_EMBEDDING):
    """La table PGVector. LlamaIndex la crée si besoin (nom réel : data_<table>)."""
    return PGVectorStore.from_params(
        host=PG_HOTE, port=str(PG_PORT), user=PG_UTILISATEUR,
        password=PG_MOT_DE_PASSE, database=PG_BASE,
        table_name=table, embed_dim=dimension, use_jsonb=True,
        # Index HNSW : recherche rapide des vecteurs proches, mesurée en distance cosinus
        hnsw_kwargs={"hnsw_m": 16, "hnsw_ef_construction": 64, "hnsw_ef_search": 40,
                     "hnsw_dist_method": "vector_cosine_ops"},
    )


def preparer_noeuds(contenu):
    """Transforme le contenu extrait en morceaux (TextNode) prêts à être vectorisés.

    - Texte : découpé en chunks d'environ TAILLE_CHUNK tokens.
    - Tableaux : gardés entiers (couper un tableau séparerait un symptôme de sa solution).
    """
    decoupeur = SentenceSplitter(chunk_size=TAILLE_CHUNK, chunk_overlap=CHEVAUCHEMENT)
    noeuds = decoupeur.get_nodes_from_documents(contenu["texte"])
    noeuds += [TextNode(text=t.text, metadata=dict(t.metadata)) for t in contenu["tableaux"]]
    for noeud in noeuds:
        noeud.excluded_embed_metadata_keys = CLES_HORS_EMBEDDING
        noeud.excluded_llm_metadata_keys = ["image_path"]
    return noeuds


def supprimer_fichier(nom_fichier, table=TABLE_TEXTE, types=None):
    """Supprime les lignes d'un PDF déjà indexé (éventuellement seulement certains types),
    pour pouvoir le réindexer sans doublons."""
    with connexion_sql() as conn:
        existe = conn.execute("SELECT to_regclass(%s)", (f"public.data_{table}",)).fetchone()[0]
        if not existe:
            return
        if types:
            conn.execute(f"DELETE FROM data_{table} WHERE metadata_->>'fichier' = %s "
                         "AND metadata_->>'type' = ANY(%s)", (nom_fichier, list(types)))
        else:
            conn.execute(f"DELETE FROM data_{table} WHERE metadata_->>'fichier' = %s",
                         (nom_fichier,))


def indexer_noeuds(noeuds, table=TABLE_TEXTE):
    """Calcule les embeddings des nœuds et les enregistre dans PGVector."""
    contexte = StorageContext.from_defaults(vector_store=vector_store(table))
    return VectorStoreIndex(noeuds, storage_context=contexte,
                            embed_model=modele_embedding(), show_progress=True)


def indexer_pdf(chemin_pdf, pages=None):
    """Extraction + découpage + indexation d'un PDF. Renvoie le contenu extrait et les nœuds."""
    contenu = extraire_tout(chemin_pdf, pages)
    noeuds = preparer_noeuds(contenu)
    supprimer_fichier(Path(chemin_pdf).name, types=["texte", "tableau"])
    indexer_noeuds(noeuds)
    return contenu, noeuds


def charger_index(table=TABLE_TEXTE):
    """Ouvre l'index déjà rempli dans PGVector (sans rien recalculer)."""
    return VectorStoreIndex.from_vector_store(vector_store(table), embed_model=modele_embedding())


def statistiques(table=TABLE_TEXTE):
    """Nombre de lignes par fichier et par type dans la table."""
    with connexion_sql() as conn:
        return conn.execute(
            f"SELECT metadata_->>'fichier', metadata_->>'type', count(*) FROM data_{table} "
            "GROUP BY 1, 2 ORDER BY 1, 2").fetchall()


if __name__ == "__main__":
    from config import PAGES_PAR_DEFAUT, PDF_ARTICLE, PDF_PAR_DEFAUT

    indexer_pdf(PDF_PAR_DEFAUT, PAGES_PAR_DEFAUT)
    indexer_pdf(PDF_ARTICLE)
    for fichier, type_, nombre in statistiques():
        print(f"{fichier:35s} {type_:8s} {nombre}")
