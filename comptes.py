"""Comptes et sessions, enregistrés dans PostgreSQL.

    identifiant + mot de passe ─► connecter() ─► jeton de session ─► utilisateur_de(jeton) à chaque requête

- Les personnes et leurs rôles viennent de data/utilisateurs.csv ; ici, on garde seulement leurs mots de passe.
- Un mot de passe n'est jamais enregistré : la base contient son empreinte Argon2, impossible à inverser.
- Le jeton de session est tiré au hasard. La base garde son empreinte : la lire ne permet pas de se connecter.
- Se déconnecter supprime la session : le jeton ne vaut plus rien.
- Un compte Discord est relié à une personne avec un code à usage unique, demandé une fois connecté.

Choisir les mots de passe (rien ne s'affiche pendant la saisie) :
    python comptes.py            -> demande un mot de passe pour chaque personne (Entrée = ne pas changer)
    python comptes.py sam        -> seulement pour Sam
"""
import hashlib
import secrets
import sys
import time

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from psycopg import sql

from config import DUREE_CODE, DUREE_SESSION, ECHECS_CONNEXION, TABLE_COMPTES, TABLE_LIAISONS, TABLE_SESSIONS
from tickets import connexion_sql
from utilisateurs import utilisateurs

LONGUEUR_MIN = 10

CREATION = """CREATE TABLE IF NOT EXISTS {comptes} (
    identifiant TEXT PRIMARY KEY,
    empreinte   TEXT NOT NULL                -- empreinte Argon2 du mot de passe
);
CREATE TABLE IF NOT EXISTS {sessions} (
    empreinte   TEXT PRIMARY KEY,            -- empreinte SHA-256 du jeton
    identifiant TEXT NOT NULL,
    expire_le   TIMESTAMPTZ NOT NULL
);
CREATE TABLE IF NOT EXISTS {liaisons} (
    compte      TEXT PRIMARY KEY,            -- « discord:123456 »
    identifiant TEXT NOT NULL UNIQUE         -- un seul compte de messagerie par personne
)"""

_argon2 = PasswordHasher()
# Vérifiée quand l'identifiant n'existe pas : la réponse prend le même temps dans les deux cas,
# donc le délai ne révèle pas quels comptes existent.
_EMPREINTE_FACTICE = _argon2.hash(secrets.token_hex(16))


class TropDeDemandes(Exception):
    """Limite d'appels dépassée."""


class Limite:
    """Au plus `nombre` appels par personne pendant `duree` secondes."""

    def __init__(self, nombre, duree):
        self.nombre, self.duree, self.appels = nombre, duree, {}

    def _recents(self, cle):
        self.appels[cle] = [t for t in self.appels.get(cle, []) if t > time.monotonic() - self.duree]
        return self.appels[cle]

    def verifier(self, cle):
        recents = self._recents(cle)
        if len(recents) >= self.nombre:
            attente = int(recents[0] + self.duree - time.monotonic()) + 1
            raise TropDeDemandes(f"Trop de demandes : réessayez dans {attente} secondes.")

    def noter(self, cle):
        self._recents(cle).append(time.monotonic())


_echecs = Limite(ECHECS_CONNEXION, duree=300)


def _executer(requete, valeurs=()):
    """Exécute une requête et renvoie ses lignes. Les tables sont créées au premier appel."""
    tables = {"comptes": sql.Identifier(TABLE_COMPTES), "sessions": sql.Identifier(TABLE_SESSIONS),
              "liaisons": sql.Identifier(TABLE_LIAISONS)}
    with connexion_sql() as connexion:
        connexion.execute(sql.SQL(CREATION).format(**tables))
        curseur = connexion.execute(sql.SQL(requete).format(**tables), valeurs)
        return curseur.fetchall() if curseur.description else []


def _empreinte_jeton(jeton):
    return hashlib.sha256(jeton.encode()).hexdigest()


def definir_mot_de_passe(identifiant, mot_de_passe):
    """Crée le compte ou change son mot de passe. Les sessions déjà ouvertes sont fermées
    et le compte Discord n'est plus relié : c'est le geste à faire en cas de vol."""
    if identifiant not in utilisateurs():
        raise ValueError(f"« {identifiant} » n'est pas dans data/utilisateurs.csv.")
    if len(mot_de_passe) < LONGUEUR_MIN:
        raise ValueError(f"Il faut au moins {LONGUEUR_MIN} caractères.")
    _executer("INSERT INTO {comptes} VALUES (%s, %s) ON CONFLICT (identifiant) DO UPDATE SET empreinte = EXCLUDED.empreinte",
              (identifiant, _argon2.hash(mot_de_passe)))
    _executer("DELETE FROM {sessions} WHERE identifiant = %s", (identifiant,))
    _executer("DELETE FROM {liaisons} WHERE identifiant = %s", (identifiant,))


def connecter(identifiant, mot_de_passe):
    """Renvoie un jeton de session, ou lève PermissionError. Même message dans tous les cas d'échec."""
    identifiant = identifiant.strip().lower()
    connu = identifiant in utilisateurs()
    cle = identifiant if connu else "(inconnu)"
    _echecs.verifier(cle)
    lignes = _executer("SELECT empreinte FROM {comptes} WHERE identifiant = %s", (identifiant,)) if connu else []
    try:
        _argon2.verify(lignes[0][0] if lignes else _EMPREINTE_FACTICE, mot_de_passe)
    except VerifyMismatchError:
        _echecs.noter(cle)
        raise PermissionError("Identifiant ou mot de passe incorrect.") from None
    return _ouvrir_session(identifiant)


def _ouvrir_session(identifiant):
    jeton = secrets.token_urlsafe(32)
    _executer("DELETE FROM {sessions} WHERE expire_le < now()")
    _executer("INSERT INTO {sessions} VALUES (%s, %s, now() + make_interval(secs => %s))",
              (_empreinte_jeton(jeton), identifiant, DUREE_SESSION))
    return jeton


def utilisateur_de(jeton):
    """Personne connectée avec ce jeton, avec son rôle actuel ; None si la session n'existe pas ou a expiré."""
    lignes = _executer("SELECT identifiant FROM {sessions} WHERE empreinte = %s AND expire_le > now()",
                       (_empreinte_jeton(jeton),))
    return utilisateurs().get(lignes[0][0]) if lignes else None


def deconnecter(jeton):
    _executer("DELETE FROM {sessions} WHERE empreinte = %s", (_empreinte_jeton(jeton),))


# ---------------------------------------------------------------- Comptes de messagerie (Discord)

_codes = {}          # {empreinte du code: (identifiant, expiration)}, en mémoire : un code ne vit que 10 minutes


def creer_code(identifiant):
    """Code à usage unique, pour une personne CONNECTÉE. Le précédent n'est plus valable."""
    for empreinte in [e for e, (personne, _) in _codes.items() if personne == identifiant]:
        del _codes[empreinte]
    code = secrets.token_hex(4).upper()
    _codes[_empreinte_jeton(code)] = (identifiant, time.monotonic() + DUREE_CODE)
    return code


def relier(compte, code):
    """Relie un compte de messagerie à la personne qui a demandé ce code, ou lève PermissionError."""
    _echecs.verifier(compte)
    identifiant, expire = _codes.pop(_empreinte_jeton(code.strip().upper()), ("", 0))
    if not identifiant or expire < time.monotonic():
        _echecs.noter(compte)
        raise PermissionError("Code incorrect ou expiré : demandez-en un nouveau dans l'application web.")
    _executer("DELETE FROM {liaisons} WHERE compte = %s OR identifiant = %s", (compte, identifiant))
    _executer("INSERT INTO {liaisons} VALUES (%s, %s)", (compte, identifiant))


def connecter_messagerie(compte):
    """Ouvre une session pour la personne reliée à ce compte, ou lève PermissionError."""
    lignes = _executer("SELECT identifiant FROM {liaisons} WHERE compte = %s", (compte,))
    if not lignes or lignes[0][0] not in utilisateurs():
        raise PermissionError("Ce compte n'est relié à personne.")
    return _ouvrir_session(lignes[0][0])


if __name__ == "__main__":
    from getpass import getpass

    existants = {ligne[0] for ligne in _executer("SELECT identifiant FROM {comptes}")}
    for identifiant in sys.argv[1:] or utilisateurs():
        etat = "déjà un mot de passe" if identifiant in existants else "pas encore de mot de passe"
        while mot_de_passe := getpass(f"{identifiant} ({etat}), nouveau mot de passe : "):
            try:
                definir_mot_de_passe(identifiant, mot_de_passe)
                print("  ✔ enregistré")
                break
            except ValueError as erreur:
                print(" ", erreur)
