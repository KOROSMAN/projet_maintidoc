"""MaintiDoc multi-agents : un orchestrateur envoie chaque demande vers UN agent spécialisé.

Différence avec graphe_agent.py :
  - graphe_agent.py  : un seul agent, qui choisit ses outils.
  - orchestrateur.py : un nœud classe la demande, puis passe la main à l'agent compétent.

    début ─► orchestrateur ─► fin   (réponse finale prête, ou demande refusée)
               │  ▲    │  ▲
               ▼  │    ▼  │
    agent_documentaire  agent_historique
       outil DISTANT      outil LOCAL
       rag_maintidoc      consulter_historique
       (serveur MCP)      (parc_machines.csv, lecture seule)

Lancement (le serveur doit déjà tourner : python mcp_server.py) :   python orchestrateur.py
"""
import calendar
import csv
import re
from datetime import date
from typing import Annotated, Literal, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from agent import MESSAGE_REFUS, gerer_erreurs_outils, garde_fou_securite
from client_mcp import _texte, client
from config import MODELE_LLM, OLLAMA_URL, PARC_MACHINES

llm = ChatOllama(model=MODELE_LLM, base_url=OLLAMA_URL, temperature=0)


# ---------------------------------------------------------------- 1. État partagé

class EtatMaintenance(TypedDict):
    """Ce que l'orchestrateur et les agents se transmettent."""
    messages: Annotated[list[AnyMessage], add_messages]
    chemin_image: str                 # photo jointe (chemin sur la machine du serveur MCP), "" sinon
    categorie: str | None             # "documentation" ou "historique"
    agent: str | None                 # agent choisi par l'orchestrateur
    etapes: list[dict]                # ce qui s'est passé, pour l'affichage
    reponse_finale: str | None        # dès qu'elle existe, le graphe s'arrête


# ---------------------------------------------------------------- 2. Orchestrateur

class Classification(BaseModel):
    """Sortie structurée : le LLM ne peut répondre qu'avec une de ces deux catégories."""
    # La justification vient en premier : le LLM explique, puis choisit
    justification: str = Field(description="Une phrase, en français, expliquant le choix")
    categorie: Literal["documentation", "historique"] = Field(
        description="documentation = manuel du constructeur ; historique = registre des machines de l'atelier")


CONSIGNE_ORCHESTRATEUR = """Tu es l'orchestrateur d'un service de maintenance. Classe la demande dans UNE seule catégorie :
- documentation : ce qu'on lit dans le manuel du constructeur. Panne, symptôme, procédure, type ou quantité
  d'huile, emplacement d'une pièce, fréquence d'entretien conseillée en général ;
- historique : ce qu'on lit dans le registre de l'atelier, qui contient pour chaque machine (TOUR-01, TOUR-02…)
  son modèle, son atelier, sa dernière vidange et sa prochaine échéance. Compter ou lister ces machines aussi.
Le manuel ne connaît pas les machines de l'atelier : il ne dit ni leur modèle, ni où elles sont, ni si elles
sont en retard. À l'inverse, le registre ne contient ni panne, ni symptôme, ni procédure : « TOUR-01 ne démarre
pas » ou « comment vidanger TOUR-01 » relèvent de la documentation.
Demande hors sujet, salutation ou doute : documentation."""

classifieur = llm.with_structured_output(Classification)


def _derniere_question(etat):
    return next(m.content for m in reversed(etat["messages"]) if isinstance(m, HumanMessage))


def orchestrateur(etat):
    """Passe deux fois : à la question (il choisit un agent), puis au retour de l'agent (il termine)."""
    if isinstance(etat["messages"][-1], AIMessage):        # un agent a rendu la main avec sa réponse
        return {}

    # Nouvelle question : même garde-fou que les autres modes, avant tout appel au LLM
    if garde_fou_securite.before_agent(etat, None):
        return {"messages": [AIMessage(MESSAGE_REFUS, name="orchestrateur")], "categorie": None, "agent": None,
                "etapes": [{"orchestrateur": "demande refusée par le garde-fou"}],
                "reponse_finale": MESSAGE_REFUS}

    choix = classifieur.invoke([SystemMessage(CONSIGNE_ORCHESTRATEUR), HumanMessage(_derniere_question(etat))])
    agent = "agent_documentaire" if choix.categorie == "documentation" else "agent_historique"
    return {"categorie": choix.categorie, "agent": agent, "reponse_finale": None,
            "etapes": [{"orchestrateur": agent, "justification": choix.justification}]}


def router(etat):
    """Arête conditionnelle : fin dès qu'une réponse finale existe, sinon l'agent choisi."""
    return "fin" if etat.get("reponse_finale") else etat["agent"]


def _rendre_la_main(etat, nom, messages, reponse):
    """Mise à jour de l'état commune aux deux agents : outils appelés + réponse finale."""
    appels = [{"agent": nom, "outil": a["name"], "arguments": a["args"]}
              for m in messages if isinstance(m, AIMessage) for a in m.tool_calls]
    return {"messages": [AIMessage(reponse, name=nom)], "etapes": etat["etapes"] + appels,
            "reponse_finale": reponse}


# ---------------------------------------------------------------- 3. Agent documentaire (outil DISTANT, via MCP)

CONSIGNE_DOCUMENTAIRE = """Tu es l'agent documentaire d'un atelier de maintenance. Tu ne connais pas les machines :
appelle TOUJOURS rag_maintidoc, avec la question du technicien recopiée en entier, en français."""

MESSAGE_INACCESSIBLE = ("La documentation est momentanément inaccessible : le serveur MCP ne répond pas. "
                        "Réessayez plus tard ou consultez le manuel papier.")


async def agent_documentaire(etat):
    question, photo = _derniere_question(etat), etat.get("chemin_image") or ""

    @wrap_tool_call
    async def imposer_photo(request, handler):
        """Le chemin de la photo vient de l'état, jamais du LLM : il lui arrive d'en inventer un."""
        request.tool_call["args"]["chemin_image"] = photo
        return await handler(request)

    messages = []
    try:
        outil = next(o for o in await client.get_tools() if o.name == "rag_maintidoc")
        # La réponse du serveur est déjà rédigée et sourcée : on la transmet telle quelle,
        # sans qu'un deuxième LLM la réécrive et perde une page au passage.
        outil.return_direct = True
        agent = create_agent(llm, tools=[outil], system_prompt=CONSIGNE_DOCUMENTAIRE, middleware=[imposer_photo])
        messages = (await agent.ainvoke({"messages": [HumanMessage(question)]}))["messages"]
        if not isinstance(messages[-1], ToolMessage):
            # Le LLM a répondu de lui-même : on écarte sa réponse et on consulte la documentation
            appel = {"name": outil.name, "args": {"question": question, "chemin_image": photo},
                     "id": "appel_impose", "type": "tool_call"}
            messages = [AIMessage("", tool_calls=[appel]), await outil.ainvoke(appel)]
        reponse = _texte(messages[-1])
    except Exception:
        reponse = MESSAGE_INACCESSIBLE
    return _rendre_la_main(etat, "agent_documentaire", messages, reponse)


# ---------------------------------------------------------------- 4. Agent historique (outil LOCAL, lecture seule)

def _ajouter_mois(jour, mois):
    """31 août + 6 mois = 28 février : on s'arrête au dernier jour du mois."""
    annees, reste = divmod(jour.month - 1 + mois, 12)
    annee, mois_final = jour.year + annees, reste + 1
    return date(annee, mois_final, min(jour.day, calendar.monthrange(annee, mois_final)[1]))


def _fiche(machine):
    """Fiche d'une machine, avec l'échéance et le retard calculés ici :
    un LLM de 7B se trompe facilement dans un calcul de dates."""
    echeance = _ajouter_mois(date.fromisoformat(machine["derniere_vidange"]), int(machine["intervalle_mois"]))
    jours = (echeance - date.today()).days
    statut = f"EN RETARD de {-jours} jours" if jours < 0 else f"à jour, prochaine vidange dans {jours} jours"
    return {**machine, "prochaine_echeance": echeance.isoformat(), "statut": statut}


@tool
def consulter_historique(machine_id: str) -> list[dict]:
    """Consulte le registre des machines de l'atelier (lecture seule) : modèle, atelier, dernière vidange,
    intervalle, prochaine échéance et statut. `machine_id` : identifiant au format TOUR-01
    (« tour 3 » s'écrit TOUR-03), ou TOUTES pour une question sur l'ensemble des machines."""
    with open(PARC_MACHINES, newline="", encoding="utf-8") as f:      # ouverture en lecture uniquement
        machines = {m["machine_id"]: m for m in csv.DictReader(f)}
    machine_id = machine_id.strip().upper()
    if machine_id == "TOUTES":
        return [_fiche(m) for m in machines.values()]
    if machine_id not in machines:
        return [{"erreur": f"Machine « {machine_id} » introuvable.", "machines_connues": list(machines)}]
    return [_fiche(machines[machine_id])]


CONSIGNE_HISTORIQUE = """Tu es l'agent historique d'un atelier de maintenance.
- La demande contient un identifiant : appelle TOUJOURS consulter_historique, même si la machine te semble
  inconnue. S'il y a plusieurs machines, appelle l'outil une fois pour chacune.
- La demande porte sur l'ensemble des machines (« quelles machines… ») : appelle-le avec TOUTES.
- La demande parle d'une seule machine sans donner son identifiant : demande-le, en une phrase.
Tu ne connais pas la liste des machines : ne cite jamais une machine que l'outil n'a pas renvoyée.
Réponds en français, en une ou deux phrases par machine, uniquement avec ce que l'outil a renvoyé.
Recopie les dates et le statut sans rien recalculer. Si la machine est introuvable, dis-le et donne
les machines_connues renvoyées par l'outil.
Tu ne connais que ce registre. Si la demande contient aussi une question sur le manuel (huile, panne,
procédure…), n'y réponds pas : invite à la poser séparément. Si elle est hors sujet, dis que tu ne peux pas y répondre."""

_agent_historique = create_agent(llm, tools=[consulter_historique], system_prompt=CONSIGNE_HISTORIQUE,
                                 middleware=[gerer_erreurs_outils])


IDENTIFIANT = re.compile(r"\btour[\s-]*(?:n°\s*)?0*(\d+)\b", re.IGNORECASE)      # « tour 3 », « Tour n°3 »...


def agent_historique(etat):
    # « tour 3 » devient « TOUR-03 » : le LLM reconnaît mieux l'identifiant
    question = IDENTIFIANT.sub(lambda m: f"TOUR-{int(m[1]):02d}", _derniere_question(etat))
    messages = _agent_historique.invoke({"messages": [HumanMessage(question)]})["messages"]
    if IDENTIFIANT.search(question) and not any(isinstance(m, ToolMessage) for m in messages):
        # Une machine est citée mais le registre n'a pas été lu : une seule relance
        messages = _agent_historique.invoke({"messages": messages + [HumanMessage(
            "Tu n'as pas consulté le registre. Appelle consulter_historique, puis réponds à ma question.")]})["messages"]
    return _rendre_la_main(etat, "agent_historique", messages, messages[-1].content)


# ---------------------------------------------------------------- 5. Graphe

constructeur = StateGraph(EtatMaintenance)
constructeur.add_node("orchestrateur", orchestrateur)
constructeur.add_node("agent_documentaire", agent_documentaire)
constructeur.add_node("agent_historique", agent_historique)

constructeur.add_edge(START, "orchestrateur")
constructeur.add_conditional_edges("orchestrateur", router,
                                   {"agent_documentaire": "agent_documentaire",
                                    "agent_historique": "agent_historique", "fin": END})
constructeur.add_edge("agent_documentaire", "orchestrateur")      # chaque agent rend la main
constructeur.add_edge("agent_historique", "orchestrateur")
graph = constructeur.compile()


async def traiter_demande(question, chemin_image=""):
    """Pose une question au système. Renvoie la réponse, l'agent choisi et les étapes."""
    etat = await graph.ainvoke({"messages": [HumanMessage(question)], "chemin_image": chemin_image})
    return {"question": question, "reponse": etat["reponse_finale"], "categorie": etat["categorie"],
            "agent": etat["agent"], "etapes": etat["etapes"]}


if __name__ == "__main__":
    import asyncio
    import logging
    for nom in ("httpx", "mcp"):
        logging.getLogger(nom).setLevel(logging.WARNING)

    async def demo():
        for question in ["Quelle huile faut-il utiliser pour la poupée (headstock) ?",
                         "La vidange de TOUR-02 est-elle en retard ?"]:
            r = await traiter_demande(question)
            print("\nQUESTION :", question)
            for e in r["etapes"]:
                print("ÉTAPE :", e)
            print("RÉPONSE :", r["reponse"])

    asyncio.run(demo())
