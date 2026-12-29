"""Extraction du contenu d'un PDF : texte, images et tableaux.

Chaque élément extrait devient un objet LlamaIndex (Document ou ImageDocument)
avec les mêmes métadonnées de base :
    fichier : nom du PDF            -> pour citer la source
    page    : numéro de page (1..N) -> pour citer la page
    type    : "texte" | "image" | "tableau" -> pour filtrer la recherche
"""
import json
import re
from functools import lru_cache
from pathlib import Path

import pymupdf
from llama_index.core import Document
from llama_index.core.schema import ImageDocument
from llama_index.readers.file import PyMuPDFReader

from config import DOSSIER_DATA

TAILLE_MIN_IMAGE = 100  # pixels : on ignore logos et icônes
TEXTE_MIN_PAGE = 50     # caractères : en dessous, la page est sans doute un scan
MOTS_MIN_OCR = 25       # en dessous, c'est un dessin avec des repères (1, 2, A...), pas du texte
ZOOM_TABLEAU = 3        # 3 x 72 dpi = 216 dpi : captures lisibles par le modèle de vision


def _bloc_proche(page, prefixe, rect, au_dessus):
    """Texte du bloc commençant par `prefixe` le plus proche de `rect`,
    cherché au-dessus (titres de tableaux) ou en dessous (légendes de figures),
    dans la même colonne (utile pour les documents en deux colonnes)."""
    candidats = []
    for x0, y0, x1, y1, texte, *_ in page.get_text("blocks"):
        if not texte.strip().startswith(prefixe):
            continue
        if x1 <= rect.x0 or x0 >= rect.x1:   # pas dans la même colonne que l'élément
            continue
        if au_dessus and y1 <= rect.y0 + 5:
            candidats.append((rect.y0 - y1, texte))   # distance au haut du tableau
        elif not au_dessus and y0 >= rect.y0 + rect.height / 2:
            # La légende est sous l'image, ou chevauche sa moitié basse
            # (certaines images sont recadrées et "dépassent" sous leur légende).
            candidats.append((abs(y0 - rect.y1), texte))
    if not candidats:
        return ""
    return _nettoyer(" ".join(min(candidats)[1].split()))


def _nettoyer(texte):
    """Retire les caractères nuls (\x00) présents dans certains PDF : PostgreSQL les refuse."""
    return texte.replace("\x00", "")


def _garder(numero_page, pages):
    """True si la page doit être traitée (pages=None -> toutes les pages)."""
    return pages is None or numero_page in pages


@lru_cache(maxsize=1)
def _moteur_ocr():
    """RapidOCR : reconnaissance de texte locale, sur processeur (chargée seulement si besoin)."""
    from rapidocr import RapidOCR
    return RapidOCR(params={"Global.log_level": "error",
                            "EngineConfig.onnxruntime.intra_op_num_threads": 4})   # pas plus rapide au-delà


def lire_page_scannee(chemin_pdf, numero_page):
    """Texte d'une page scannée, ou "" si c'est un dessin. Résultat gardé en cache (5 à 15 s par page)."""
    fichier_cache = DOSSIER_DATA / "cache" / f"ocr_{Path(chemin_pdf).stem}.json"
    fichier_cache.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(fichier_cache.read_text(encoding="utf-8")) if fichier_cache.exists() else {}
    cle = str(numero_page)
    if cle not in cache:
        with pymupdf.open(chemin_pdf) as pdf:
            image = pdf[numero_page - 1].get_pixmap(dpi=150).tobytes("png")
        cache[cle] = "\n".join(_moteur_ocr()(image).txts or [])
        fichier_cache.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    texte = cache[cle]
    return texte if len(re.findall(r"[A-Za-zÀ-ÿ]{3,}", texte)) >= MOTS_MIN_OCR else ""


def extraire_texte(chemin_pdf, pages=None):
    """Un Document par page (PyMuPDFReader de LlamaIndex). Une page scannée est lue par OCR."""
    chemin_pdf = Path(chemin_pdf)
    documents = PyMuPDFReader().load_data(file_path=chemin_pdf)
    resultats = []
    for doc in documents:
        numero_page = int(doc.metadata["source"])
        if not _garder(numero_page, pages):
            continue
        doc.metadata = {"fichier": chemin_pdf.name, "page": numero_page, "type": "texte", "ocr": False}
        doc.set_content(_nettoyer(doc.text))
        if len(doc.text.strip()) < TEXTE_MIN_PAGE:
            doc.set_content(lire_page_scannee(chemin_pdf, numero_page))
            doc.metadata["ocr"] = True
            if not doc.text:             # page blanche ou dessin : rien à indexer
                continue
        resultats.append(doc)
    return resultats


def extraire_images(chemin_pdf, dossier_sortie, pages=None):
    """Enregistre les images bitmap du PDF et renvoie un ImageDocument par image."""
    chemin_pdf, dossier = Path(chemin_pdf), Path(dossier_sortie)
    dossier.mkdir(parents=True, exist_ok=True)
    pdf = pymupdf.open(chemin_pdf)
    resultats = []
    for page in pdf:
        numero_page = page.number + 1
        if not _garder(numero_page, pages):
            continue
        for index, info in enumerate(page.get_images(full=True)):
            xref, largeur, hauteur = info[0], info[2], info[3]
            if largeur < TAILLE_MIN_IMAGE or hauteur < TAILLE_MIN_IMAGE:
                continue
            emplacements = page.get_image_rects(xref)
            if not emplacements:          # image déclarée dans le PDF mais jamais affichée
                continue
            image = pdf.extract_image(xref)
            chemin = dossier / f"page{numero_page}_img{index + 1}.{image['ext']}"
            chemin.write_bytes(image["image"])
            rect = emplacements[0]
            resultats.append(ImageDocument(
                image_path=str(chemin),
                metadata={
                    "fichier": chemin_pdf.name,
                    "page": numero_page,
                    "type": "image",
                    "legende": _bloc_proche(page, "Figure", rect, au_dessus=False),
                    "image_path": str(chemin),
                },
            ))
    return resultats


def extraire_tableaux(chemin_pdf, dossier_sortie, pages=None):
    """Détecte les tableaux : Document (titre + Markdown brut) + capture image de la zone."""
    chemin_pdf, dossier = Path(chemin_pdf), Path(dossier_sortie)
    dossier.mkdir(parents=True, exist_ok=True)
    pdf = pymupdf.open(chemin_pdf)
    resultats = []
    for page in pdf:
        numero_page = page.number + 1
        if not _garder(numero_page, pages):
            continue
        for index, tableau in enumerate(page.find_tables().tables):
            rect = pymupdf.Rect(tableau.bbox)
            titre = (_bloc_proche(page, "Table", rect, au_dessus=True)
                     or f"Tableau de la page {numero_page}")
            capture = page.get_pixmap(clip=rect + (-5, -5, 5, 5),
                                      matrix=pymupdf.Matrix(ZOOM_TABLEAU, ZOOM_TABLEAU))
            chemin_image = dossier / f"page{numero_page}_tableau{index + 1}.png"
            capture.save(chemin_image)
            resultats.append(Document(
                text=_nettoyer(f"{titre}\n\n{tableau.to_markdown()}"),
                metadata={
                    "fichier": chemin_pdf.name,
                    "page": numero_page,
                    "type": "tableau",
                    "titre": titre,
                    "image_path": str(chemin_image),
                },
            ))
    return resultats


def extraire_tout(chemin_pdf, pages=None, images=True):
    """Point d'entrée unique utilisé par l'indexation.
    pages : liste de numéros de pages à traiter (None = tout le PDF).
    images=False : texte et tableaux seulement (images.py extrait lui-même les images)."""
    nom = Path(chemin_pdf).stem
    contenu = {
        "texte": extraire_texte(chemin_pdf, pages),
        "tableaux": extraire_tableaux(chemin_pdf, DOSSIER_DATA / "tableaux" / nom, pages),
    }
    if images:
        contenu["images"] = extraire_images(chemin_pdf, DOSSIER_DATA / "images" / nom, pages)
    return contenu


if __name__ == "__main__":
    from config import PAGES_PAR_DEFAUT, PDF_PAR_DEFAUT

    contenu = extraire_tout(PDF_PAR_DEFAUT, PAGES_PAR_DEFAUT)
    for categorie, elements in contenu.items():
        print(f"{categorie:9s} : {len(elements)} éléments")
    print()
    for img in contenu["images"]:
        print(f"image   p.{img.metadata['page']} : {img.metadata['legende'][:70]}")
    for tab in contenu["tableaux"]:
        print(f"tableau p.{tab.metadata['page']} : {tab.metadata['titre'][:70]}")
