"""Jeton d'approbation : la preuve qu'une personne a approuvé UN contenu précis.

Le jeton est signé (HMAC-SHA256) avec un secret que seuls l'application et le serveur MCP connaissent.
Un LLM ne voit jamais ce secret : il ne peut donc pas fabriquer d'approbation.

Le jeton contient :  l'identifiant du brouillon, l'empreinte du contenu, la personne, l'expiration.
Changer une seule lettre du ticket, ou du jeton, le rend invalide.
"""
import base64
import hashlib
import hmac
import json
import time

from config import DUREE_APPROBATION, SECRET_APPROBATION
from utilisateurs import verifier_droit_approbation


def _signature(texte):
    if len(SECRET_APPROBATION) < 32:
        raise RuntimeError("SECRET_APPROBATION est absent ou trop court : voir .env.example")
    return hmac.new(SECRET_APPROBATION.encode(), texte.encode(), hashlib.sha256).hexdigest()


def _empreinte(equipment_id, title, description):
    """Résumé du contenu exact du ticket."""
    return hashlib.sha256(json.dumps([equipment_id, title, description]).encode()).hexdigest()


def signer(brouillon, identifiant):
    """À appeler uniquement quand une PERSONNE a approuvé le brouillon affiché."""
    utilisateur = verifier_droit_approbation(identifiant)
    contenu = {"brouillon": brouillon["id"], "par": utilisateur["identifiant"],
               "empreinte": _empreinte(brouillon["equipment_id"], brouillon["title"], brouillon["description"]),
               "expire": int(time.time()) + DUREE_APPROBATION}
    corps = base64.urlsafe_b64encode(json.dumps(contenu).encode()).decode()
    return f"{corps}.{_signature(corps)}"


def verifier(jeton, equipment_id, title, description):
    """Côté serveur : renvoie le contenu du jeton, ou lève PermissionError."""
    corps, _, signature = jeton.partition(".")
    # On compare des octets : compare_digest refuse les textes avec accents
    if not hmac.compare_digest(_signature(corps).encode(), signature.encode()):
        raise PermissionError("Jeton d'approbation invalide : une personne doit approuver le ticket.")
    contenu = json.loads(base64.urlsafe_b64decode(corps))
    if contenu["expire"] < time.time():
        raise PermissionError("Jeton d'approbation expiré : le ticket doit être approuvé à nouveau.")
    if contenu["empreinte"] != _empreinte(equipment_id, title, description):
        raise PermissionError("Le contenu du ticket n'est pas celui qui a été approuvé.")
    verifier_droit_approbation(contenu["par"])      # ses droits ont pu changer depuis
    return contenu
