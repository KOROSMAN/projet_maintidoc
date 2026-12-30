"""Jetons signés échangés entre l'application et le serveur MCP.

  approbation -> la preuve qu'une personne a approuvé UN contenu précis
                 (identifiant du brouillon, empreinte du contenu, personne, expiration)
  identité    -> la preuve de qui pose la question, pour que le serveur applique ses droits
                 (personne, expiration)

Ils sont signés (HMAC-SHA256) avec un secret que seuls l'application et le serveur MCP connaissent.
Un LLM ne voit jamais ce secret : il ne peut fabriquer ni approbation, ni identité.
Changer une seule lettre du ticket, ou du jeton, le rend invalide.
"""
import base64
import hashlib
import hmac
import json
import time

from config import DUREE_APPROBATION, DUREE_IDENTITE, SECRET_APPROBATION
from utilisateurs import trouver, verifier_droit_approbation

ENTETE_IDENTITE = "X-MaintiDoc-Identite"       # en-tête HTTP des appels au serveur MCP


def _signature(usage, texte):
    """L'usage fait partie du texte signé : un jeton d'identité ne peut pas servir d'approbation."""
    if len(SECRET_APPROBATION) < 32:
        raise RuntimeError("SECRET_APPROBATION est absent ou trop court : voir .env.example")
    return hmac.new(SECRET_APPROBATION.encode(), f"{usage}.{texte}".encode(), hashlib.sha256).hexdigest()


def _sceller(usage, contenu, duree):
    corps = base64.urlsafe_b64encode(json.dumps({**contenu, "expire": int(time.time()) + duree}).encode()).decode()
    return f"{corps}.{_signature(usage, corps)}"


def _ouvrir(usage, jeton):
    """Contenu du jeton, ou PermissionError si la signature est fausse ou le délai dépassé."""
    corps, _, signature = jeton.partition(".")
    # On compare des octets : compare_digest refuse les textes avec accents
    if not hmac.compare_digest(_signature(usage, corps).encode(), signature.encode()):
        raise PermissionError(f"Jeton d'{usage} invalide.")
    contenu = json.loads(base64.urlsafe_b64decode(corps))
    if contenu["expire"] < time.time():
        raise PermissionError(f"Jeton d'{usage} expiré.")
    return contenu


def _empreinte(equipment_id, title, description):
    """Résumé du contenu exact du ticket."""
    return hashlib.sha256(json.dumps([equipment_id, title, description]).encode()).hexdigest()


def signer(brouillon, identifiant):
    """À appeler uniquement quand une PERSONNE a approuvé le brouillon affiché."""
    utilisateur = verifier_droit_approbation(identifiant)
    contenu = {"brouillon": brouillon["id"], "par": utilisateur["identifiant"],
               "empreinte": _empreinte(brouillon["equipment_id"], brouillon["title"], brouillon["description"])}
    return _sceller("approbation", contenu, DUREE_APPROBATION)


def verifier(jeton, equipment_id, title, description):
    """Côté serveur : renvoie le contenu du jeton, ou lève PermissionError."""
    try:
        contenu = _ouvrir("approbation", jeton)
    except PermissionError as erreur:
        raise PermissionError(f"{erreur} Une personne doit approuver le ticket.") from None
    if contenu["empreinte"] != _empreinte(equipment_id, title, description):
        raise PermissionError("Le contenu du ticket n'est pas celui qui a été approuvé.")
    verifier_droit_approbation(contenu["par"])      # ses droits ont pu changer depuis
    return contenu


def signer_identite(identifiant):
    """À appeler uniquement pour une personne CONNECTÉE (voir comptes.py)."""
    return _sceller("identité", {"par": trouver(identifiant)["identifiant"]}, DUREE_IDENTITE)


def verifier_identite(jeton):
    """Côté serveur : identifiant de la personne qui pose la question, ou PermissionError."""
    return trouver(_ouvrir("identité", jeton)["par"])["identifiant"]
