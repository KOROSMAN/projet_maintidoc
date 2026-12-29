"""Utilisateurs fictifs de l'atelier (data/utilisateurs.csv) et leurs droits.

    lecteur      -> consulte
    technicien   -> consulte et approuve des tickets
    responsable  -> consulte et approuve des tickets
"""
import csv

from config import UTILISATEURS

ROLES_APPROBATION = ("technicien", "responsable")


def utilisateurs():
    """{identifiant: ligne du fichier}"""
    with open(UTILISATEURS, newline="", encoding="utf-8") as f:
        return {u["identifiant"]: u for u in csv.DictReader(f)}


def verifier_droit_approbation(identifiant):
    """Renvoie l'utilisateur s'il a le droit d'approuver un ticket, sinon lève PermissionError."""
    utilisateur = utilisateurs().get(identifiant.strip().lower())
    if utilisateur is None:
        raise PermissionError(f"Utilisateur « {identifiant} » inconnu.")
    if utilisateur["role"] not in ROLES_APPROBATION:
        raise PermissionError(f"{utilisateur['nom']} ({utilisateur['role']}) n'a pas le droit d'approuver un ticket.")
    return utilisateur
