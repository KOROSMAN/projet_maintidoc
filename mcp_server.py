"""Serveur MCP de MaintiDoc, accessible en streamable-http.

MCP (Model Context Protocol) publie nos outils sur le réseau : un agent LangChain, n8n ou
l'Inspector peuvent les découvrir et les appeler sans connaître notre code.

Outils :
  rechercher_documentation -> les passages BRUTS du manuel (fichier, page), sans LLM
  rag_maintidoc            -> la RÉPONSE sourcée du RAG multimodal, avec une photo en option
  get_equipment_history    -> la fiche d'une machine et ses interventions passées
  get_open_tickets         -> les tickets ouverts d'une machine
  create_ticket            -> crée un ticket, SEULEMENT avec le jeton signé d'une approbation humaine

Droits : l'application joint l'identité signée de la personne connectée (en-tête HTTP, voir approbation.py).
Sans elle (n8n, Inspector), seuls les documents généraux sont lus.

Lancement (depuis la racine du projet) :   python mcp_server.py
Adresse :                                  http://127.0.0.1:24001/mcp
"""
import asyncio
from pathlib import Path

from langchain_core.messages import HumanMessage

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent

import parc
import tickets
from agent import MESSAGE_REFUS, garde_fou_securite
from approbation import ENTETE_IDENTITE, verifier_identite
from config import DOSSIER_PHOTOS, MCP_HOTE, MCP_PORT
from rag import repondre
from recherche import rechercher

mcp = FastMCP("maintidoc", host=MCP_HOTE, port=MCP_PORT)

EXTENSIONS_IMAGES = {".png", ".jpg", ".jpeg", ".webp"}


def _demandeur():
    """Personne qui fait la demande, prouvée par l'en-tête signé. Sans en-tête : None.
    Un en-tête faux ou expiré est refusé, il n'est pas traité comme une demande anonyme."""
    jeton = mcp.get_context().request_context.request.headers.get(ENTETE_IDENTITE)
    return verifier_identite(jeton) if jeton else None


def _passages(requete, nombre, utilisateur):
    """Passages trouvés dans Qdrant, prêts à être envoyés en JSON."""
    return [{"fichier": r.metadata["fichier"], "page": r.metadata["page"], "type": r.metadata["type"],
             "document": r.metadata["document"], "version": r.metadata["version"],
             "score": round(r.score or 0, 3), "texte": r.text.replace("<br>", " ")}
            for r in rechercher(requete, k=nombre, utilisateur=utilisateur)]


def _repondre(question, chemin_image, utilisateur):
    """Réponse sourcée. Le texte est lisible par n'importe quel client MCP ; les champs détaillés
    (sources, incertitude, question à poser...) sont joints à part, pour l'application."""
    if garde_fou_securite.before_agent({"messages": [HumanMessage(question)]}, None):
        return CallToolResult(content=[TextContent(type="text", text=MESSAGE_REFUS)], structuredContent={"sources": []})
    chemin = None
    if chemin_image:
        # Seul le dossier des photos est lisible : un client ne peut pas faire ouvrir un autre fichier du PC
        chemin = Path(chemin_image).resolve()
        if (chemin.suffix.lower() not in EXTENSIONS_IMAGES or not chemin.is_relative_to(DOSSIER_PHOTOS.resolve())
                or not chemin.is_file()):
            raise ValueError("Photo introuvable ou format non accepté.")

    r = repondre(question, utilisateur=utilisateur, photo=chemin)
    parties = [r["reponse"]]
    if r["citations"]:
        parties.append("Sources : " + ", ".join(f"[{s['numero']}] {s['fichier']} p. {s['page']}"
                                                for s in r["sources"] if s["numero"] in r["citations"]))
    if r["incertitude"] != "faible" and r["a_verifier"]:
        parties.append(f"⚠️ Incertitude {r['incertitude']}. {r['a_verifier']}")
    if r["clarification"]:
        parties.append(f"❓ {r['clarification']}")
    details = {c: r[c] for c in ("reponse", "sources", "citations", "incertitude", "a_verifier", "clarification")}
    return CallToolResult(content=[TextContent(type="text", text="\n\n".join(parties))], structuredContent=details)


def _identifiant(texte):
    return parc.ecrire_identifiants(texte.strip().upper())


# Les outils sont asynchrones et le travail se fait dans un thread (to_thread) :
# le serveur reste disponible pendant que le LLM rédige.

@mcp.tool()
async def rechercher_documentation(requete: str, nombre: int = 4) -> list[dict]:
    """Cherche dans la documentation technique indexée et renvoie les passages bruts
    (texte, tableaux, descriptions d'images) avec leur fichier, leur page et leur score.
    Deux familles de machines : tours et compresseurs d'air. Documents en anglais : des mots-clés
    en anglais marchent mieux.
    `nombre` : nombre de passages, de 1 à 10."""
    return await asyncio.to_thread(_passages, requete, max(1, min(nombre, 10)), _demandeur())


@mcp.tool()
async def rag_maintidoc(question: str, chemin_image: str = "") -> CallToolResult:
    """Répond à une question de maintenance à partir de la documentation technique,
    avec une réponse rédigée qui cite le fichier et la page.
    `chemin_image` (optionnel) : chemin d'une photo déposée dans data/uploads/photos, sur la machine du serveur."""
    return await asyncio.to_thread(_repondre, question, chemin_image, _demandeur())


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
