"""Traitement des images : deux représentations complémentaires.

1. Description textuelle : un modèle de vision (Qwen2.5-VL via Ollama) décrit l'image.
   La description est indexée comme du texte (bge-m3, collection maintidoc, type "image").
   -> l'image devient interrogeable par des questions normales.

2. Vecteur CLIP : CLIP place images et textes dans le MÊME espace de 512 dimensions.
   -> on peut chercher une image directement avec une phrase ("réservoir d'huile").
   Les vecteurs sont rangés dans une collection séparée (maintidoc_clip).
"""
import json
import logging
from functools import lru_cache
from pathlib import Path

import ollama
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import VectorStoreQuery

from config import (COLLECTION_CLIP, DIMENSION_CLIP, DOSSIER_DATA, MODELE_CLIP, MODELE_CLIP_TEXTE,
                    MODELE_VISION, OLLAMA_URL)
from corpus import etiquettes
from extraction import extraire_images
from indexation import (CLES_HORS_EMBEDDING, filtres, indexer_noeuds, supprimer_fichier,
                        vector_store)

CONSIGNE_DESCRIPTION = """Tu es un technicien de maintenance. Cette image provient d'un manuel de maintenance.
Légende de l'image : "{legende}"
Décris précisément ce qu'on voit, en français, en 3 à 5 phrases :
- les composants et pièces visibles,
- les textes et étiquettes lisibles sur l'image,
- à quoi sert l'image pour un technicien (où se trouve quoi, quelle opération).
Ne mentionne que ce qui est visible. N'invente rien."""


# ---------------------------------------------------------------- 1. Descriptions

def decrire_image(chemin_image, legende=""):
    """Demande au modèle de vision de décrire une image."""
    client = ollama.Client(host=OLLAMA_URL)
    reponse = client.chat(
        model=MODELE_VISION,
        messages=[{"role": "user",
                   "content": CONSIGNE_DESCRIPTION.format(legende=legende or "aucune"),
                   "images": [str(chemin_image)]}],
        options={"temperature": 0},   # réponse stable : même image -> même description
    )
    return reponse["message"]["content"].strip()


def question_avec_photo(question, chemin_image):
    """Le LLM ne voit pas la photo : on ajoute sa description à la question."""
    return f"{question}\n\nDescription de la photo jointe : {decrire_image(chemin_image)}"


def decrire_images(images, nom_pdf, afficher=print, decrire=True):
    """Décrit toutes les images, avec un cache JSON : une image déjà décrite n'est pas
    redécrite (le modèle de vision est lent, ~20-60 s par image sur processeur)."""
    fichier_cache = DOSSIER_DATA / "cache" / f"descriptions_{Path(nom_pdf).stem}.json"
    fichier_cache.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(fichier_cache.read_text(encoding="utf-8")) if fichier_cache.exists() else {}

    for numero, image in enumerate(images, start=1):
        cle = Path(image.image_path).name
        if cle not in cache and not decrire:
            image.metadata["description"] = ""      # mode rapide : légende seule
            continue
        if cle not in cache:
            afficher(f"[{numero}/{len(images)}] description de {cle} ...")
            cache[cle] = decrire_image(image.image_path, image.metadata.get("legende", ""))
            fichier_cache.write_text(json.dumps(cache, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        image.metadata["description"] = cache[cle]
    return images


def noeuds_descriptions(images):
    """Un TextNode par image : légende + description, prêts pour bge-m3."""
    noeuds = []
    for image in images:
        m = image.metadata
        legende = (m.get("legende") or "aucune").rstrip(".")
        texte = (f"Image page {m['page']}. Légende : {legende}.\n"
                 f"Description : {m.get('description', '')}")
        noeud = TextNode(text=texte, metadata={k: m[k] for k in
                                               ("fichier", "page", "type", "legende", "image_path")}
                         | etiquettes(m["fichier"]))
        noeud.excluded_embed_metadata_keys = CLES_HORS_EMBEDDING + ["legende"]
        noeud.excluded_llm_metadata_keys = ["image_path"]
        noeuds.append(noeud)
    return noeuds


# ---------------------------------------------------------------- 2. CLIP

# Moins de messages techniques lors du chargement des modèles CLIP
for _nom in ("httpx", "sentence_transformers", "huggingface_hub"):
    logging.getLogger(_nom).setLevel(logging.WARNING)


@lru_cache(maxsize=1)
def modele_clip_image():
    """CLIP ViT-B/32 : encode une image en vecteur de 512 nombres (chargé une seule fois)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODELE_CLIP)


@lru_cache(maxsize=1)
def modele_clip_texte():
    """Encodeur de texte multilingue aligné sur CLIP ViT-B/32 : une question en français
    tombe à côté des images qui lui correspondent."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODELE_CLIP_TEXTE)


def vecteurs_clip_images(chemins):
    from PIL import Image
    images_pil = [Image.open(c).convert("RGB") for c in chemins]
    return modele_clip_image().encode(images_pil, normalize_embeddings=True).tolist()


def vecteur_clip_texte(texte):
    return modele_clip_texte().encode([texte], normalize_embeddings=True)[0].tolist()


def indexer_clip(images):
    """Range les vecteurs CLIP des images dans la collection maintidoc_clip."""
    if not images:
        return
    vecteurs = vecteurs_clip_images([img.image_path for img in images])
    noeuds = []
    for image, vecteur in zip(images, vecteurs):
        m = image.metadata
        noeuds.append(TextNode(
            text=m.get("legende") or f"Image page {m['page']}",
            metadata={k: m[k] for k in ("fichier", "page", "type", "legende", "image_path")} | etiquettes(m["fichier"]),
            embedding=vecteur,           # vecteur déjà calculé par CLIP
        ))
    vector_store(COLLECTION_CLIP, DIMENSION_CLIP).add(noeuds)


def rechercher_images_clip(question, k=3, utilisateur=None, fichier=None, marque=None):
    """Cherche les images les plus proches d'une phrase, directement avec CLIP,
    parmi celles que l'utilisateur a le droit de voir."""
    store = vector_store(COLLECTION_CLIP, DIMENSION_CLIP)
    resultat = store.query(VectorStoreQuery(query_embedding=vecteur_clip_texte(question),
                                            similarity_top_k=k, filters=filtres(utilisateur, fichier=fichier, marque=marque)))
    return list(zip(resultat.nodes, resultat.similarities))


# ---------------------------------------------------------------- Pipeline

def indexer_images(chemin_pdf, pages=None, afficher=print, decrire=True):
    """Extraction des images + descriptions + indexation (texte et CLIP).
    decrire=False : mode rapide, sans modèle de vision (légendes seules)."""
    nom = Path(chemin_pdf).name
    images = extraire_images(chemin_pdf, DOSSIER_DATA / "images" / Path(chemin_pdf).stem, pages)
    decrire_images(images, nom, afficher, decrire)

    supprimer_fichier(nom, types=["image"])          # descriptions (collection texte)
    indexer_noeuds(noeuds_descriptions(images))
    supprimer_fichier(nom, collection=COLLECTION_CLIP)          # vecteurs CLIP
    indexer_clip(images)
    return images


if __name__ == "__main__":
    from config import PAGES_PAR_DEFAUT, PDF_PAR_DEFAUT

    images = indexer_images(PDF_PAR_DEFAUT, PAGES_PAR_DEFAUT)
    print(f"\n{len(images)} images indexées. Exemple :")
    print(images[0].metadata["legende"])
    print(images[0].metadata["description"])
    print("\nRecherche CLIP 'réservoir d'huile' :")
    for noeud, score in rechercher_images_clip("réservoir d'huile"):
        print(f"  {score:.2f}  page {noeud.metadata['page']}  {noeud.metadata['legende']}")
