"""Serveur MCP de MaintiDoc, accessible en streamable-http.

MCP (Model Context Protocol) publie nos outils sur le réseau : un agent LangChain, n8n ou
l'Inspector peuvent les découvrir et les appeler sans connaître notre code.

Outils :
  rechercher_documentation -> les passages BRUTS du manuel (fichier, page), sans LLM
  rag_maintidoc            -> la RÉPONSE sourcée de l'agent MaintiDoc, avec une photo en option
  get_equipment_history    -> la fiche d'une machine et ses interventions passées
  get_open_tickets         -> les tickets ouverts d'une machine
  create_ticket            -> crée un ticket, SEULEMENT avec le jeton signé d'une approbation humaine

Lancement (depuis la racine du projet) :   python mcp_server.py
Adresse :                                  http://127.0.0.1:24001/mcp
"""
import asyncio
import uuid
from pathlib import Path

from mcp.server.fastmcp import FastMCP

import parc
import tickets
from agent import repondre_agent
from config import MCP_HOTE, MCP_PORT
from images import decrire_image
from rag import rechercher

mcp = FastMCP("maintidoc", host=MCP_HOTE, port=MCP_PORT)

EXTENSIONS_IMAGES = {".png", ".jpg", ".jpeg", ".webp"}
# agent.py garde les sources de la question en cours dans une variable partagée :
# on traite donc une seule question à la fois.
_verrou = asyncio.Lock()


def _passages(requete, nombre):
    """Passages trouvés dans Qdrant, prêts à être envoyés en JSON."""
    return [{"fichier": r.metadata["fichier"], "page": r.metadata["page"], "type": r.metadata["type"],
             "document": r.metadata["document"], "version": r.metadata["version"],
             "score": round(r.score or 0, 3), "texte": r.text.replace("<br>", " ")}
            for r in rechercher(requete, k=nombre)]


def _repondre(question, chemin_image):
    """Réponse de l'agent, suivie des pages consultées."""
    if chemin_image:
        chemin = Path(chemin_image)
        if chemin.suffix.lower() not in EXTENSIONS_IMAGES or not chemin.is_file():
            return f"Photo introuvable ou format non accepté : {chemin_image}"
        question += f"\n\nDescription de la photo jointe : {decrire_image(chemin)}"

    # Un fil neuf à chaque appel : deux clients ne partagent pas leur conversation
    resultat = repondre_agent(question, fil=str(uuid.uuid4()))
    pages = sorted({(s["fichier"], s["page"]) for s in resultat["sources"]})
    if not pages:
        return resultat["reponse"]
    return resultat["reponse"] + "\n\nPages consultées : " + ", ".join(f"{f} p. {p}" for f, p in pages)


def _identifiant(texte):
    return parc.ecrire_identifiants(texte.strip().upper())


# Les outils sont asynchrones et le travail se fait dans un thread (to_thread) :
# le serveur reste disponible pendant que le LLM rédige.

@mcp.tool()
async def rechercher_documentation(requete: str, nombre: int = 4) -> list[dict]:
    """Cherche dans la documentation technique indexée et renvoie les passages bruts
    (texte, tableaux, descriptions d'images) avec leur fichier, leur page et leur score.
    Deux familles de machines : tours et compresseurs d'air. Documents en anglais : des mots-clés
    en anglais marchent mieux. Seuls les documents généraux sont accessibles ici.
    `nombre` : nombre de passages, de 1 à 10."""
    return await asyncio.to_thread(_passages, requete, max(1, min(nombre, 10)))


@mcp.tool()
async def rag_maintidoc(question: str, chemin_image: str = "") -> str:
    """Répond à une question de maintenance à partir de la documentation technique,
    avec une réponse rédigée qui cite le fichier et la page.
    `chemin_image` (optionnel) : chemin, sur la machine du serveur, d'une photo à décrire."""
    async with _verrou:
        return await asyncio.to_thread(_repondre, question, chemin_image)


@mcp.tool()
async def get_equipment_history(equipment_id: str) -> list[dict]:
    """Historique d'une machine de l'atelier (lecture seule) : modèle, atelier, dernière vidange, prochaine
    échéance, retard et interventions passées. `equipment_id` : identifiant au format TOUR-01
    ou COMP-01 (« tour 3 » s'écrit TOUR-03, « compresseur 2 » COMP-02), ou TOUTES pour la fiche de chaque machine
    (utile aussi pour les lister, les compter ou chercher celles d'un atelier)."""
    return await asyncio.to_thread(parc.historique, _identifiant(equipment_id))


@mcp.tool()
async def get_open_tickets(equipment_id: str) -> list[dict]:
    """Tickets de maintenance ouverts (lecture seule), les plus récents d'abord.
    `equipment_id` : identifiant au format TOUR-01 ou COMP-01, ou TOUTES."""
    return await asyncio.to_thread(tickets.ouverts, _identifiant(equipment_id))


@mcp.tool()
async def create_ticket(equipment_id: str, title: str, description: str, approval_token: str) -> dict:
    """Crée un ticket de maintenance déjà approuvé par une personne. `approval_token` est fourni par
    l'application après l'approbation : il ne peut pas être inventé ni demandé à l'utilisateur."""
    return await asyncio.to_thread(tickets.creer, equipment_id, title, description, approval_token)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
