"""Traitement des images : deux représentations complémentaires.

1. Description textuelle : un modèle de vision (Qwen2.5-VL via Ollama) décrit l'image.
   La description est indexée comme du texte (bge-m3, collection maintidoc, type "image").
   -> l'image devient interrogeable par des questions normales.

2. Vecteur CLIP : CLIP place images et textes dans le MÊME espace de 512 dimensions.
   -> on peut chercher une image directement avec une phrase ("réservoir d'huile").
   Les vecteurs sont rangés dans une collection séparée (maintidoc_clip).
"""
import io
import json
import logging
import time
from functools import lru_cache
from pathlib import Path

import httpx
import ollama
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import VectorStoreQuery

from config import (COLLECTION_CLIP, DIMENSION_CLIP, DOSSIER_DATA, MODELE_CLIP, MODELE_CLIP_TEXTE,
                    MODELE_VISION, OLLAMA_URL)
from corpus import etiquettes
from extraction import extraire_images
from indexation import (CLES_HORS_EMBEDDING, filtres, indexer_noeuds, supprimer_fichier,
                        vector_store)

CONSIGNE_DESCRIPTION = """Tu es un technicien de maintenance. Cette image vient du document "{document}" (sujet : {sujet}).
Légende : "{legende}"
Textes lus sur l'image : "{textes_lus}"
Texte voisin dans la page : "{contexte}"
Décris en français, en une ou deux phrases courtes, ce que montre l'image.
Appuie-toi d'abord sur la légende et les textes lus. Ne nomme pas une pièce si tu n'en es pas sûr. N'invente rien."""


# ---------------------------------------------------------------- 1. Descriptions

def _reduite(chemin_image, cote=800):
    """Image en JPEG de 800 pixels au plus : trois fois plus rapide, et les petits textes sont déjà lus par OCR."""
    from PIL import Image
    image = Image.open(chemin_image).convert("RGB")
    image.thumbnail((cote, cote))
    tampon = io.BytesIO()
    image.save(tampon, "JPEG", quality=90)
    return tampon.getvalue()


def decrire_image(chemin_image, legende="", textes_lus="", contexte="", fichier=""):
    """Demande au modèle de vision de décrire une image, avec ce qu'on sait déjà d'elle."""
    doc = etiquettes(fichier)
    consigne = CONSIGNE_DESCRIPTION.format(document=doc["document"] or "inconnu", sujet=doc["famille"],
                                           legende=legende or "aucune", textes_lus=textes_lus or "aucun",
                                           contexte=contexte or "aucun")
    client = ollama.Client(host=OLLAMA_URL, timeout=180)      # si la carte graphique tombe en panne, on n'attend pas sans fin
    reponse = client.chat(
        model=MODELE_VISION,
        messages=[{"role": "user", "content": consigne, "images": [_reduite(chemin_image)]}],
        # température 0 : même image -> même description. repeat_penalty : ce petit modèle peut répéter un mot en boucle
        options={"temperature": 0, "num_predict": 120, "repeat_penalty": 1.3},
    )
    return reponse["message"]["content"].strip()


def _decrire_ou_passer(*arguments):
    """Une figure que le modèle n'arrive pas à décrire ne doit pas arrêter l'indexation de tout un document :
    deux essais, puis None (il reste sa légende, ses textes et son vecteur CLIP)."""
    for _ in range(2):
        try:
            return decrire_image(*arguments)
        except (ollama.ResponseError, httpx.TimeoutException) as erreur:
            logging.warning("Description impossible : %s (%s)", arguments[0], str(erreur)[:100])
            time.sleep(5)                               # le temps qu'Ollama redémarre son moteur
    return None


def question_avec_photo(question, chemin_image):
    """Le LLM ne voit pas la photo : on ajoute sa description à la question."""
    return f"{question}\n\nDescription de la photo jointe : {decrire_image(chemin_image)}"


def decrire_images(images, nom_pdf, afficher=print, decrire=True):
    """Décrit toutes les images, avec un cache JSON : une image déjà décrite n'est pas
    redécrite (1 à 3 s par image sur carte graphique, 20 à 60 s sur processeur)."""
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
            m = image.metadata
            description = _decrire_ou_passer(image.image_path, m.get("legende", ""), m.get("etiquettes", ""),
                                             m.get("contexte", ""), m["fichier"])
            if description is None:                     # pas mise en cache : elle sera retentée la prochaine fois
                m["description"] = ""
                continue
            cache[cle] = description
            fichier_cache.write_text(json.dumps(cache, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        image.metadata["description"] = cache[cle]
    return images


def noeuds_descriptions(images):
    """Un TextNode par image, prêt pour bge-m3 : légende, textes lus dans la figure, texte voisin et description.
    La description vient d'un petit modèle de vision, qui se trompe parfois de pièce : elle est placée en dernier
    et signalée comme automatique, pour qu'on ne la confonde pas avec le texte du constructeur."""
    noeuds = []
    for image in images:
        m = image.metadata
        parties = [("Légende", m.get("legende")), ("Écrit sur la figure", m.get("etiquettes")),
                   ("Texte voisin", m.get("contexte")), ("Description automatique", m.get("description"))]
        texte = f"Figure de la page {m['page']}.\n" + "\n".join(f"{nom} : {valeur}" for nom, valeur in parties if valeur)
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
    vecteurs = []
    for debut in range(0, len(chemins), 16):          # par paquets, pour ne pas ouvrir 150 images d'un coup
        images_pil = [Image.open(c).convert("RGB") for c in chemins[debut:debut + 16]]
        vecteurs += modele_clip_image().encode(images_pil, normalize_embeddings=True, show_progress_bar=False).tolist()
    return vecteurs


def vecteur_clip_texte(texte):
    return modele_clip_texte().encode([texte], normalize_embeddings=True)[0].tolist()


def indexer_clip(images):
    """Range les vecteurs CLIP des images dans la collection maintidoc_clip, avec le même texte que
    dans l'autre collection : la fusion et le reranker en ont besoin."""
    if not images:
        return
    vecteurs = vecteurs_clip_images([img.image_path for img in images])
    noeuds = noeuds_descriptions(images)
    for noeud, vecteur in zip(noeuds, vecteurs):
        noeud.embedding = vecteur            # vecteur déjà calculé par CLIP
    vector_store(COLLECTION_CLIP, DIMENSION_CLIP).add(noeuds)


def _chercher_clip(vecteur, k, criteres):
    store = vector_store(COLLECTION_CLIP, DIMENSION_CLIP)
    resultat = store.query(VectorStoreQuery(query_embedding=vecteur, similarity_top_k=k, filters=filtres(**criteres)))
    return list(zip(resultat.nodes, resultat.similarities))


def rechercher_images_clip(question, k=3, **criteres):
    """Cherche les images les plus proches d'une phrase, directement avec CLIP,
    parmi celles que l'utilisateur a le droit de voir (critères : ceux de indexation.filtres)."""
    return _chercher_clip(vecteur_clip_texte(question), k, criteres)


def figures_ressemblantes(chemin_photo, k=3, **criteres):
    """Figures du corpus qui ressemblent à une photo : CLIP compare directement les deux images."""
    return _chercher_clip(vecteurs_clip_images([chemin_photo])[0], k, criteres)


# ---------------------------------------------------------------- Pipeline

def indexer_images(chemin_pdf, pages=None, afficher=print, decrire=True):
    """Extraction des images + descriptions + indexation (texte et CLIP).
    decrire=False : mode rapide, sans modèle de vision (légendes seules)."""
    nom = Path(chemin_pdf).name
    images = extraire_images(chemin_pdf, DOSSIER_DATA / "images" / Path(chemin_pdf).stem, pages)
    decrire_images(images, nom, afficher, decrire)

    supprimer_fichier(nom, types=["image"])          # descriptions (collection texte)
    if images:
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
