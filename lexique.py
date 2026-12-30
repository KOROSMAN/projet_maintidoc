"""Lexique d'atelier français -> anglais (data/lexique.csv).

Les manuels sont en anglais. Les modèles multilingues comprennent la phrase, mais ratent des mots de métier :
« poupée » (headstock) était confondu avec d'autres organes, et l'huile donnée n'était pas la bonne.
On ajoute donc le terme anglais à côté du mot français, avant la recherche et avant la rédaction.
"""
import csv
import re
from functools import lru_cache

from config import LEXIQUE


@lru_cache(maxsize=1)
def _termes():
    """{terme français: (terme anglais, est-ce une pièce ?)}, et l'expression régulière qui les trouve tous.
    Les plus longs d'abord : « poupée mobile » (tailstock) avant « poupée » (headstock)."""
    with open(LEXIQUE, newline="", encoding="utf-8") as f:
        termes = {mot: (l["anglais"], l["piece"] == "oui") for l in csv.DictReader(f) for mot in l["francais"].split("|")}
    mots = "|".join(re.escape(mot) for mot in sorted(termes, key=len, reverse=True))
    return termes, re.compile(rf"(?<!\w)({mots})(?!\w)", re.IGNORECASE)


def traduire_termes(texte):
    """« changer l'huile de la poupée » -> « changer l'huile de la poupée (headstock) »"""
    termes, motif = _termes()
    deja = set()

    def ajouter(trouve):
        anglais = termes[trouve[0].lower()][0]
        if anglais in deja or anglais in texte.lower():      # une seule fois, et pas si la personne l'a déjà écrit
            return trouve[0]
        deja.add(anglais)
        return f"{trouve[0]} ({anglais})"

    return motif.sub(ajouter, texte)


def vocabulaire(texte):
    """Les pièces nommées en anglais dans les passages, avec leur nom français : « headstock = poupée ; apron = tablier ».
    Sans cela, le LLM traduit lui-même et se trompe de mot (« capot » pour headstock)."""
    francais = {}
    for mot, (anglais, piece) in _termes()[0].items():
        if piece and re.search(rf"\b{re.escape(anglais)}\b", texte, re.IGNORECASE):
            francais.setdefault(anglais, mot)                # le premier terme de la ligne du lexique
    return " ; ".join(f"{anglais} = {mot}" for anglais, mot in francais.items())


def piece_citee(texte):
    """True si une pièce est nommée, en français ou en anglais."""
    termes, motif = _termes()
    return (any(termes[mot.lower()][1] for mot in motif.findall(texte))
            or any(piece and re.search(rf"\b{re.escape(anglais)}s?\b", texte, re.IGNORECASE) for anglais, piece in termes.values()))
