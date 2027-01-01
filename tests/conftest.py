"""Préparation commune aux tests.

Les tests utilisent de vraies tables PostgreSQL, mais des tables À PART : vos comptes et vos tickets ne sont pas touchés.
Le LLM est remplacé par une réponse fixe : les tests sont rapides et donnent toujours le même résultat.
Les vrais modèles sont mesurés par evaluation.py.
"""
import os
import secrets

os.environ.update(TABLE_COMPTES="comptes_test", TABLE_SESSIONS="sessions_test", TABLE_LIAISONS="liaisons_test",
                  TABLE_TICKETS="tickets_test", SECRET_APPROBATION=secrets.token_hex(32), SECRET_BOT=secrets.token_hex(32),
                  QUESTIONS_PAR_MINUTE="1000")

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql

import api
import comptes
import orchestrateur
import parc
import tickets
from tickets import connexion_sql

TABLES = ("comptes_test", "sessions_test", "liaisons_test", "tickets_test")


def _supprimer_tables():
    with connexion_sql() as connexion:
        for table in TABLES:
            connexion.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(table)))


@pytest.fixture(scope="session", autouse=True)
def base():
    try:
        _supprimer_tables()
    except psycopg.OperationalError:
        pytest.exit("PostgreSQL ne répond pas : docker compose up -d db qdrant", 1)
    yield
    _supprimer_tables()


@pytest.fixture(autouse=True)
def remise_a_zero():
    """Chaque test repart de zéro : compteurs, codes, brouillons et tickets."""
    for memoire in (api._brouillons, api._a_preciser, comptes._codes, comptes._echecs.appels, api._questions.appels):
        memoire.clear()
    tickets._executer("DELETE FROM {table} RETURNING {colonnes}", ())


@pytest.fixture(scope="session")
def client():
    with TestClient(api.app) as c:
        yield c


@pytest.fixture(scope="session")
def mots_de_passe(base):
    valeurs = {nom: secrets.token_urlsafe(12) for nom in ("lea", "sam", "alex")}
    for nom, mot in valeurs.items():
        comptes.definir_mot_de_passe(nom, mot)
    return valeurs


@pytest.fixture
def entetes(mots_de_passe):
    """{personne: en-tête de session}. lea : lecteur ; sam : technicien ; alex : responsable."""
    return {nom: {"Authorization": f"Bearer {comptes.connecter(nom, mot)}"} for nom, mot in mots_de_passe.items()}


class FauxLLM:
    """Comprend toujours « créer un ticket »."""
    def with_structured_output(self, forme):
        return self

    async def ainvoke(self, messages):
        return orchestrateur.DemandeTicket(justification="test", action="creer", titre="Vibration de la broche")


@pytest.fixture
def atelier(monkeypatch):
    """Vrai graphe, vrais contrôles, vraie table ; seuls le LLM et le transport réseau du serveur MCP sont remplacés."""
    outils = {"get_equipment_history": lambda equipment_id: parc.historique(equipment_id.upper()),
              "get_open_tickets": lambda equipment_id: tickets.ouverts(equipment_id.upper()),
              "create_ticket": lambda **champs: [tickets.creer(**champs)]}

    async def appeler(nom, arguments, utilisateur=None):
        try:
            return outils[nom](**arguments)
        except (ValueError, PermissionError) as erreur:      # comme le serveur MCP : un refus devient une ToolException
            raise orchestrateur.ToolException(str(erreur)) from None

    monkeypatch.setattr(orchestrateur, "llm", FauxLLM())
    monkeypatch.setattr(orchestrateur, "_appeler_mcp", appeler)
