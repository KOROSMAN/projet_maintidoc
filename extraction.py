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
from PIL import Image, ImageFilter, ImageStat

from config import DOSSIER_DATA

PART_MIN_PAGE = 0.03    # une figure occupe au moins 3 % de la page
ALLONGEMENT_MAX = 5     # au-delà (5 fois plus large que haute), c'est un bandeau, pas une figure
TEXTE_MAX_FIGURE = 1800 # caractères : au-delà, c'est un encart de texte sur un fond coloré, déjà lu comme texte
DETAILS_MIN = 4         # contours moyens de l'image : en dessous, c'est un dégradé décoratif ou une zone vide
# « Figure 6-4.—Speed index », « FIGURE 1. LATHE », « Fig. 11 », mais pas « figure 49 on the following page »
LEGENDE = re.compile(r"(?i:figure|fig\.)\s*\d[\d\s.-]*([.:—–]|[A-Z(]|$)")
FIGURE_RETIREE = "granted for electronic copy"      # certains manuels publics ont perdu des figures sous droits
CONTEXTE_FIGURE = 400   # caractères gardés du texte voisin, quand la figure n'a pas de légende
TEXTE_MIN_PAGE = 50     # caractères : en dessous, la page est sans doute un scan
MOTS_MIN_OCR = 25       # en dessous, c'est un dessin avec des repères (1, 2, A...), pas du texte
ZOOM_TABLEAU = 3        # 3 x 72 dpi = 216 dpi : captures lisibles par le modèle de vision


def _blocs(page, motif):
    """[(rectangle, texte)] des textes qui commencent par `motif`. On lit ligne par ligne : dans certains PDF,
    un seul bloc couvre toute la page et la légende se trouve au milieu."""
    trouves = []
    for bloc in page.get_text("dict")["blocks"]:
        lignes = [("".join(s["text"] for s in ligne["spans"]).strip(), ligne["bbox"]) for ligne in bloc.get("lines", [])]
        for n, (texte, rect) in enumerate(lignes):
            if motif.match(texte):
                suite = " ".join(x for x, _ in lignes[n:n + 4])          # une légende tient sur quelques lignes
                trouves.append((pymupdf.Rect(rect), _nettoyer(" ".join(suite.split()))[:250]))
    return trouves


def _bloc_proche(page, motif, rect, au_dessus):
    """Texte commençant par `motif` (expression régulière) le plus proche de `rect`,
    cherché au-dessus (titres de tableaux) ou en dessous (légendes de figures),
    dans la même colonne (utile pour les documents en deux colonnes)."""
    candidats = []
    for zone, texte in _blocs(page, motif):
        if zone.x1 <= rect.x0 or zone.x0 >= rect.x1:   # pas dans la même colonne que l'élément
            continue
        if not au_dessus and rect.contains(zone):          # légende écrite dans l'image
            candidats.append((0, texte))
        elif au_dessus and zone.y1 <= rect.y0 + 5:
            candidats.append((rect.y0 - zone.y1, texte))   # distance au haut du tableau
        elif not au_dessus and zone.y0 >= rect.y0 + rect.height / 2:
            # La légende est sous l'image, ou chevauche sa moitié basse
            # (certaines images sont recadrées et "dépassent" sous leur légende).
            candidats.append((abs(zone.y0 - rect.y1), texte))
    return min(candidats)[1] if candidats else ""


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


def _contexte(page, rect):
    """Texte le plus proche de la figure : il dit souvent ce qu'elle montre quand elle n'a pas de légende."""
    blocs = sorted((max(rect.y0 - y1, y0 - rect.y1, 0), texte) for _, y0, _, y1, texte, *_ in page.get_text("blocks")
                   if len(re.findall(r"[A-Za-zÀ-ÿ]{3,}", texte)) >= 3)
    return _nettoyer(" ".join(" ".join(texte.split()) for _, texte in blocs))[:CONTEXTE_FIGURE]


def _zones_de_figures(page):
    """Rectangles des figures affichées dans la page. Une figure est parfois collée en plusieurs morceaux :
    ceux qui se touchent sont réunis. On écarte les logos, les bandeaux et les pages scannées en entier."""
    zones = []
    for info in page.get_image_info():
        zone = pymupdf.Rect(info["bbox"]) & page.rect
        if zone.is_empty:
            continue
        proches = [z for z in zones if z.intersects(zone + (-3, -3, 3, 3))]
        for z in proches:
            zones.remove(z)
            zone |= z
        zones.append(zone)
    return [z for z in zones if PART_MIN_PAGE <= z.get_area() / page.rect.get_area() <= 0.85
            and not (z.width >= 0.95 * page.rect.width and z.height < page.rect.height / 2)      # en-tête décoratif
            and len(page.get_text(clip=z).strip()) <= TEXTE_MAX_FIGURE
            and max(z.width, z.height) <= ALLONGEMENT_MAX * min(z.width, z.height)]


def _photographier(page, zone, chemin):
    """Enregistre la zone telle qu'elle est affichée (bon sens, morceaux réunis). False si elle est presque vide."""
    vue = page.get_pixmap(clip=zone, dpi=150, colorspace=pymupdf.csRGB)
    image = Image.frombytes("RGB", (vue.width, vue.height), vue.samples)
    if ImageStat.Stat(image.convert("L").filter(ImageFilter.FIND_EDGES)).mean[0] < DETAILS_MIN:
        return False
    image.save(chemin)
    return True


def lire_figure(chemin_image):
    """Textes écrits dans la figure (légende, noms des pièces), lus par OCR. Résultat gardé en cache."""
    chemin_image = Path(chemin_image)
    fichier_cache = DOSSIER_DATA / "cache" / f"ocr_figures_{chemin_image.parent.name}.json"
    fichier_cache.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(fichier_cache.read_text(encoding="utf-8")) if fichier_cache.exists() else {}
    if chemin_image.name not in cache:
        cache[chemin_image.name] = list(_moteur_ocr()(str(chemin_image)).txts or [])
        fichier_cache.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return cache[chemin_image.name]


def extraire_images(chemin_pdf, dossier_sortie, pages=None):
    """Enregistre les figures du PDF et renvoie un ImageDocument par figure, avec :
    légende (texte du PDF, ou lue par OCR dans la figure), étiquettes (noms de pièces lus dans la figure)
    et contexte (texte voisin, seulement s'il n'y a pas de légende).

    Figure dessinée en traits (sans image) ou page scannée sans texte : photo de la page entière."""
    chemin_pdf, dossier = Path(chemin_pdf), Path(dossier_sortie)
    dossier.mkdir(parents=True, exist_ok=True)
    resultats = []
    for page in pymupdf.open(chemin_pdf):
        numero_page = page.number + 1
        if not _garder(numero_page, pages):
            continue
        figures = []                                   # [(chemin, légende, contexte)]
        for numero, zone in enumerate(_zones_de_figures(page), start=1):
            chemin = dossier / f"page{numero_page}_fig{numero}.png"
            if _photographier(page, zone, chemin):
                legende = _bloc_proche(page, LEGENDE, zone, au_dessus=False)
                figures.append((chemin, legende, "" if legende else _contexte(page, zone)))
        if not figures:
            texte, legendes = page.get_text(), [x for _, x in _blocs(page, LEGENDE)]
            scan_sans_texte = (len(texte.strip()) < TEXTE_MIN_PAGE and page.get_images()
                               and not lire_page_scannee(chemin_pdf, numero_page))
            chemin = dossier / f"page{numero_page}.png"
            if ((legendes and FIGURE_RETIREE not in " ".join(texte.split())) or scan_sans_texte) \
                    and _photographier(page, page.rect, chemin):
                figures.append((chemin, " ".join(legendes)[:CONTEXTE_FIGURE], ""))
        for chemin, legende, contexte in figures:
            lignes = lire_figure(chemin)
            if not legende:                            # légende écrite dans la figure elle-même
                legende = next((x for x in lignes if LEGENDE.match(x)), "")
            etiquettes = [x for x in dict.fromkeys(lignes) if re.search(r"[A-Za-zÀ-ÿ]{3,}", x) and x != legende]
            resultats.append(ImageDocument(image_path=str(chemin), metadata={
                "fichier": chemin_pdf.name, "page": numero_page, "type": "image", "legende": legende,
                "etiquettes": " · ".join(etiquettes)[:CONTEXTE_FIGURE] if chemin.stem != f"page{numero_page}" else "",
                "contexte": "" if legende else contexte, "image_path": str(chemin)}))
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
            titre = (_bloc_proche(page, re.compile("Table"), rect, au_dessus=True)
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
