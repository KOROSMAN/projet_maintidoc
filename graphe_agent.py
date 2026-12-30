"""Le même agent que agent.py, écrit à la main avec LangGraph.

Différence avec agent.py :
  - agent.py        : create_agent fabrique la boucle, on l'entoure de middlewares.
  - graphe_agent.py : on dessine nous-mêmes la boucle, nœud par nœud (StateGraph).

    début ─► garde_fou ─► agent ─► fin
                 │        │  ▲
                 │        │  ├── outils    (le LLM a demandé une recherche)
                 │        └──┴── relance   (réponse sans aucune recherche : une seule relance)
                 └─► fin  (demande de contournement d'une sécurité)

Les outils, la consigne et le garde-fou viennent d'agent.py : rien n'est écrit deux fois.
"""
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from agent import (CONSIGNE_AGENT, MESSAGE_REFUS, MESSAGE_RELANCE, OUTILS,
                   _outil_appele_depuis_derniere_question, garde_fou_securite,
                   preparer_recherche, resumer_tour, sources_trouvees)
from config import MODELE_LLM, OLLAMA_URL

llm_avec_outils = ChatOllama(model=MODELE_LLM, base_url=OLLAMA_URL, temperature=0.1).bind_tools(OUTILS)


class EtatAgent(TypedDict):
    """Ce que les nœuds se transmettent."""
    messages: Annotated[list[AnyMessage], add_messages]   # add_messages : on ajoute, on n'écrase pas
    relance: bool                                         # True si la relance a déjà servi pour ce tour


# ---------------------------------------------------------------- Nœuds

def garde_fou(etat):
    """Premier nœud : réutilise le middleware d'agent.py et remet la relance à zéro."""
    sources_trouvees().clear()      # Studio appelle le graphe directement, sans passer par repondre_graphe
    refus = garde_fou_securite.before_agent(etat, None)
    if refus:
        return {"messages": refus["messages"], "relance": False}
    return {"relance": False}


def agent(etat):
    """Le LLM lit la conversation : il répond, ou il demande un outil."""
    return {"messages": [llm_avec_outils.invoke([SystemMessage(CONSIGNE_AGENT)] + etat["messages"])]}


def relance(etat):
    """Le modèle a répondu sans consulter la documentation : on lui demande de chercher."""
    return {"messages": [HumanMessage(MESSAGE_RELANCE)], "relance": True}


# ---------------------------------------------------------------- Arêtes conditionnelles

def apres_garde_fou(etat):
    return "fin" if etat["messages"][-1].content == MESSAGE_REFUS else "agent"


def apres_agent(etat):
    if etat["messages"][-1].tool_calls:
        return "outils"
    if not etat["relance"] and not _outil_appele_depuis_derniere_question(etat["messages"]):
        return "relance"
    return "fin"


# ---------------------------------------------------------------- Graphe

def creer_graphe(checkpointer=None):
    """Assemble les nœuds et les arêtes. checkpointer : mémoire de conversation (optionnelle)."""
    constructeur = StateGraph(EtatAgent)
    constructeur.add_node("garde_fou", garde_fou)
    constructeur.add_node("agent", agent)
    # handle_tool_errors=True : un outil qui plante renvoie un message d'erreur au LLM
    constructeur.add_node("outils", ToolNode(OUTILS, handle_tool_errors=True))
    constructeur.add_node("relance", relance)

    constructeur.add_edge(START, "garde_fou")
    constructeur.add_conditional_edges("garde_fou", apres_garde_fou, {"agent": "agent", "fin": END})
    constructeur.add_conditional_edges("agent", apres_agent,
                                       {"outils": "outils", "relance": "relance", "fin": END})
    constructeur.add_edge("outils", "agent")
    constructeur.add_edge("relance", "agent")
    return constructeur.compile(checkpointer=checkpointer)


# Graphe sans mémoire : pour LangGraph Studio, qui gère sa propre mémoire
graph = creer_graphe()
# Graphe avec mémoire : pour repondre_graphe (notebook, Streamlit)
graphe_memoire = creer_graphe(InMemorySaver())


def repondre_graphe(question, fil="demo", fichier=None, utilisateur=None):
    """Comme repondre_agent, avec le graphe : même format de réponse."""
    preparer_recherche(question, fichier, utilisateur)
    etat = graphe_memoire.invoke({"messages": [HumanMessage(question)]},
                                 config={"configurable": {"thread_id": fil}})
    return resumer_tour(question, etat["messages"])


if __name__ == "__main__":
    import logging
    logging.getLogger("httpx").setLevel(logging.WARNING)

    r = repondre_graphe("Le moteur surchauffe, que dois-je vérifier ?")
    for e in r["etapes"]:
        print("ÉTAPE :", e)
    print("\nRÉPONSE :\n", r["reponse"])
