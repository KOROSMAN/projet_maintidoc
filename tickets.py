"""Tickets de maintenance, enregistrés dans PostgreSQL.

    brouillon ─► une personne approuve ─► jeton signé ─► creer() ─► ticket ouvert

Un brouillon n'est PAS enregistré ici : rien n'existe dans la base avant l'approbation.
creer() exige le jeton de approbation.py : sans lui, aucun agent ne peut créer de ticket.
"""
import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from approbation import verifier
from config import PG_BASE, PG_HOTE, PG_MOT_DE_PASSE, PG_PORT, PG_UTILISATEUR, TABLE_TICKETS
from parc import verifier_machine

TITRE_MAX, DESCRIPTION_MAX = 120, 2000

CREATION = """CREATE TABLE IF NOT EXISTS {table} (
    id           SERIAL PRIMARY KEY,
    brouillon    TEXT NOT NULL UNIQUE,       -- un brouillon approuvé ne donne qu'un seul ticket
    equipment_id TEXT NOT NULL,
    title        TEXT NOT NULL,
    description  TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'ouvert',
    approved_by  TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
)"""
COLONNES = "id, equipment_id, title, description, status, approved_by, created_at"


def connexion_sql():
    """Connexion à PostgreSQL. Chaque requête est enregistrée immédiatement (autocommit)."""
    return psycopg.connect(host=PG_HOTE, port=PG_PORT, user=PG_UTILISATEUR,
                           password=PG_MOT_DE_PASSE, dbname=PG_BASE, autocommit=True, connect_timeout=5)


def _executer(requete, valeurs):
    """Exécute une requête et renvoie les lignes. La table est créée au premier appel."""
    table = sql.Identifier(TABLE_TICKETS)
    with connexion_sql() as connexion, connexion.cursor(row_factory=dict_row) as curseur:
        curseur.execute(sql.SQL(CREATION).format(table=table))
        # Les valeurs passent par %s : elles ne sont jamais collées dans le texte de la requête
        curseur.execute(sql.SQL(requete).format(table=table, colonnes=sql.SQL(COLONNES)), valeurs)
        return [{**ligne, "created_at": ligne["created_at"].astimezone().strftime("%Y-%m-%d %H:%M")}
                for ligne in curseur.fetchall()]


def verifier_contenu(equipment_id, title, description):
    """Contrôles communs au brouillon et à la création."""
    verifier_machine(equipment_id)
    if not title.strip() or not description.strip():
        raise ValueError("Le titre et la description sont obligatoires.")
    if len(title) > TITRE_MAX or len(description) > DESCRIPTION_MAX:
        raise ValueError(f"Titre ({TITRE_MAX} caractères) ou description ({DESCRIPTION_MAX}) trop long.")


def creer(equipment_id, title, description, approval_token):
    """Crée le ticket approuvé. Rejouer le même jeton renvoie le même ticket, sans doublon (idempotence)."""
    approuve = verifier(approval_token, equipment_id, title, description)
    verifier_contenu(equipment_id, title, description)
    lignes = _executer("INSERT INTO {table} (brouillon, equipment_id, title, description, approved_by) "
                       "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (brouillon) DO NOTHING RETURNING {colonnes}",
                       (approuve["brouillon"], equipment_id, title, description, approuve["par"]))
    return (lignes or _executer("SELECT {colonnes} FROM {table} WHERE brouillon = %s", (approuve["brouillon"],)))[0]


def ouverts(equipment_id):
    """Tickets ouverts d'une machine, ou de tout le parc avec TOUTES. Les plus récents d'abord."""
    if equipment_id != "TOUTES":
        verifier_machine(equipment_id)
    return _executer("SELECT {colonnes} FROM {table} WHERE status = 'ouvert' AND (%s = 'TOUTES' OR equipment_id = %s) "
                     "ORDER BY id DESC LIMIT 50", (equipment_id, equipment_id))
