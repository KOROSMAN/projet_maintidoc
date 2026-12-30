"""Utilisateurs fictifs de l'atelier (data/utilisateurs.csv) et leurs droits.

    lecteur      -> lit les documents généraux
    technicien   -> lit aussi les documents d'atelier, approuve des tickets
    responsable  -> lit tout (y compris les cahiers des charges), approuve des tickets
"""
import csv

from config import UTILISATEURS

ROLES_APPROBATION = ("technicien", "responsable")
# Niveaux d'accès des documents (colonne "acces" de data/corpus.csv) lisibles par chaque rôle
NIVEAUX = {"lecteur": ["general"],
           "technicien": ["general", "atelier"],
           "responsable": ["general", "atelier", "responsable"]}


def utilisateurs():
    """{identifiant: ligne du fichier}"""
    with open(UTILISATEURS, newline="", encoding="utf-8") as f:
        return {u["identifiant"]: u for u in csv.DictReader(f)}


def trouver(identifiant):
    """Ligne de l'utilisateur, ou PermissionError s'il n'existe pas."""
    utilisateur = utilisateurs().get(identifiant.strip().lower())
    if utilisateur is None:
        raise PermissionError(f"Utilisateur « {identifiant} » inconnu.")
    return utilisateur


def verifier_droit_approbation(identifiant):
    """Renvoie l'utilisateur s'il a le droit d'approuver un ticket, sinon lève PermissionError."""
    utilisateur = trouver(identifiant)
    if utilisateur["role"] not in ROLES_APPROBATION:
        raise PermissionError(f"{utilisateur['nom']} ({utilisateur['role']}) n'a pas le droit d'approuver un ticket.")
    return utilisateur


def niveaux_accessibles(identifiant=None):
    """Niveaux de documents lisibles. Personne non identifiée : documents généraux seulement."""
    if not identifiant:
        return NIVEAUX["lecteur"]
    return NIVEAUX.get(trouver(identifiant)["role"], NIVEAUX["lecteur"])
