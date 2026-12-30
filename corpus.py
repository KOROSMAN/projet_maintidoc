"""Corpus documentaire : 37 documents sur deux familles d'équipements, tours et compresseurs d'air.

Le catalogue data/corpus.csv décrit chaque document : titre, famille, marque, version, statut, niveau d'accès,
pages utiles, source, licence et empreinte SHA-256. Les PDF ne sont pas dans Git : on les télécharge.

    python corpus.py telecharger    -> télécharge les PDF manquants et vérifie leur empreinte
    python corpus.py indexer        -> extrait et indexe tout le corpus dans Qdrant
    python corpus.py figures        -> décrit et indexe les figures (long la première fois, puis en cache)
    python corpus.py                -> affiche l'état du corpus
"""
import csv
import hashlib
import re
import sys
import urllib.request
from functools import lru_cache

from config import CATALOGUE, DOSSIER_CORPUS, DOSSIER_DATA

EN_VIGUEUR = "en vigueur"
# Document absent du catalogue (PDF chargé dans Streamlit) : réservé à l'atelier par prudence
PAR_DEFAUT = {"document": "", "famille": "non classé", "marque": "",
              "version": "inconnue", "statut": EN_VIGUEUR, "acces": "atelier"}


@lru_cache(maxsize=1)
def catalogue():
    """{nom du fichier: ligne du catalogue}"""
    with open(CATALOGUE, newline="", encoding="utf-8") as f:
        return {d["fichier"]: d for d in csv.DictReader(f)}


def etiquettes(fichier):
    """Étiquettes ajoutées à chaque passage du document dans Qdrant."""
    doc = catalogue().get(fichier)
    if doc is None:
        return {**PAR_DEFAUT, "document": fichier}
    return {"document": doc["titre"], **{c: doc[c] for c in ("famille", "marque", "version", "statut", "acces")}}


def marque_citee(texte):
    """Marque nommée dans une question (« south bend », « Southbend », « le blond »...), ou None."""
    compact = re.sub(r"[^a-z0-9]", "", texte.lower())
    return next((m for m in marques() if re.sub(r"[^a-z0-9]", "", m.lower()) in compact), None)


def manuel_cite(texte):
    """Manuel dont le modèle est nommé (« South Bend EVS », « LeBlond 19 pouces »), ou None. Le modèle seul
    ne suffit pas pour « 9 pouces » : il faut aussi la marque."""
    marque = marque_citee(texte)
    trouves = [d["fichier"] for d in catalogue().values() if d["marque"] and d["marque"] == marque and d["modeles"]
               and re.search(rf"(?<![\d.,])({d['modeles']})", texte, re.IGNORECASE)]
    return trouves[0] if len(trouves) == 1 else None


def autres_manuels(marque=None, manuel=None):
    """Manuels de constructeur à exclure quand la question porte sur une machine précise.
    Les cours et les règlements (sans marque) restent toujours consultables."""
    return [d["fichier"] for d in catalogue().values() if d["marque"]
            and (d["fichier"] != manuel if manuel else d["marque"] != marque)]


def marques():
    """Marques des manuels du corpus. Un cours ou un règlement n'a pas de marque."""
    return sorted({d["marque"] for d in catalogue().values() if d["marque"]})


def chemin(fichier):
    """Le manuel South Bend est resté dans data/, les autres documents sont dans data/corpus/."""
    return DOSSIER_DATA / fichier if (DOSSIER_DATA / fichier).exists() else DOSSIER_CORPUS / fichier


def lire_pages(texte):
    """'56-66, 76-78' -> [56, ..., 66, 76, 77, 78] ; vide -> None (toutes les pages)."""
    pages = []
    for morceau in texte.replace(" ", "").split(","):
        if morceau:
            debut, _, fin = morceau.partition("-")
            pages += range(int(debut), int(fin or debut) + 1)
    return pages or None


def _intact(doc):
    """True si le PDF est présent et identique à celui du catalogue."""
    fichier = chemin(doc["fichier"])
    return fichier.is_file() and hashlib.sha256(fichier.read_bytes()).hexdigest() == doc["sha256"]


def telecharger():
    """Télécharge les PDF manquants. Un fichier qui a changé à la source est refusé."""
    DOSSIER_CORPUS.mkdir(parents=True, exist_ok=True)
    for doc in catalogue().values():
        if _intact(doc):
            continue
        if not doc["url"]:
            print(f"À télécharger à la main (voir README) : {doc['fichier']}")
            continue
        try:
            with urllib.request.urlopen(doc["url"], timeout=120) as reponse:
                contenu = reponse.read()
        except OSError as erreur:
            print(f"Échec : {doc['fichier']} ({erreur})")
            continue
        if hashlib.sha256(contenu).hexdigest() != doc["sha256"]:
            print(f"Refusé, contenu différent du catalogue : {doc['fichier']}")
            continue
        (DOSSIER_CORPUS / doc["fichier"]).write_bytes(contenu)
        print(f"Téléchargé : {doc['fichier']} ({len(contenu) // 1024} Ko)")


def _a_indexer(fichiers):
    """Documents demandés (tous par défaut) dont le PDF est présent et conforme au catalogue."""
    for doc in catalogue().values():
        if fichiers and doc["fichier"] not in fichiers:
            continue
        if _intact(doc):
            yield doc["fichier"], lire_pages(doc["pages"])
        else:
            print(f"Ignoré, absent ou différent du catalogue : {doc['fichier']}")


def indexer(fichiers=None):
    """Indexe le texte et les tableaux du corpus (ou de quelques fichiers)."""
    from indexation import indexer_pdf
    for fichier, pages in _a_indexer(fichiers):
        _, noeuds = indexer_pdf(chemin(fichier), pages)
        print(f"{fichier:48s} {len(noeuds):4d} passages", flush=True)


def indexer_figures(fichiers=None):
    """Indexe les figures du corpus : OCR et descriptions, longs la première fois, sont gardés en cache."""
    from images import indexer_images
    for fichier, pages in _a_indexer(fichiers):
        images = indexer_images(chemin(fichier), pages, afficher=lambda message: None)
        print(f"{fichier:48s} {len(images):4d} figures", flush=True)


def etat():
    from indexation import statistiques
    nombres = {}
    for fichier, _, nombre in statistiques():
        nombres[fichier] = nombres.get(fichier, 0) + nombre
    for doc in catalogue().values():
        print(f"{doc['fichier']:48s} {doc['famille']:12s} {doc['acces']:12s} {doc['version']:10s} {doc['statut']:11s} "
              f"{'PDF ok ' if _intact(doc) else 'absent '} {nombres.get(doc['fichier'], 0):4d} passages")


if __name__ == "__main__":
    commandes = {"telecharger": telecharger, "indexer": lambda: indexer(sys.argv[2:]),
                 "figures": lambda: indexer_figures(sys.argv[2:]), "etat": etat}
    commandes[sys.argv[1] if len(sys.argv) > 1 else "etat"]()
