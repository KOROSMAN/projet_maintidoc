"""Agent LangChain CLIENT du serveur MCP de MaintiDoc.

Différence avec agent.py :
  - agent.py      : les outils sont des fonctions Python, dans le même programme.
  - client_mcp.py : les outils sont DÉCOUVERTS sur le serveur MCP et exécutés là-bas.
                    Le client ne touche ni à Qdrant, ni au manuel : il ne connaît qu'une adresse.

    question ─► agent client ─► serveur MCP ─► agent MaintiDoc ─► Qdrant

Lancement (le serveur doit déjà tourner : python mcp_server.py) :   python client_mcp.py
"""
import asyncio

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

from agent import garde_fou_securite
from approbation import ENTETE_IDENTITE, signer_identite
from config import MCP_URL, MODELE_LLM, OLLAMA_URL

CONSIGNE_CLIENT = """Tu es l'assistant d'un atelier de maintenance. Tu ne connais pas les machines :
tu dois TOUJOURS appeler un outil avant de répondre, y compris pour une question de suivi.

- rag_maintidoc pour répondre à une question : c'est l'outil à utiliser par défaut ;
- rechercher_documentation seulement si on te demande les passages ou les extraits du manuel.
  La page à citer est le champ "page" de chaque passage. Ignore les numéros écrits dans le texte
  (« -61- », « see Page N ») : ce sont les numéros imprimés du manuel, pas ceux du fichier.

Les outils ne voient PAS notre conversation : envoie toujours une question complète, qui nomme la
pièce concernée (« À quelle fréquence changer l'huile de la poupée ? », jamais « Et la fréquence ? »).
Réponds en français, uniquement avec ce que l'outil a renvoyé, en gardant les sources (fichier, page).
Si l'outil ne trouve pas ou renvoie une erreur, dis-le simplement. N'invente rien."""


def client_pour(utilisateur=None):
    """Client MCP au nom d'une personne connectée. Son identité signée voyage dans un en-tête HTTP : le LLM
    ne la voit pas et ne peut pas la changer. Sans personne : documents généraux seulement."""
    connexion = {"url": MCP_URL, "transport": "streamable_http"}
    if utilisateur:
        connexion["headers"] = {ENTETE_IDENTITE: signer_identite(utilisateur)}
    return MultiServerMCPClient({"maintidoc": connexion})


client = client_pour()
_agent = None


@wrap_tool_call
async def gerer_serveur_injoignable(request, handler):
    """Le serveur MCP s'arrête en pleine conversation : on prévient le LLM au lieu de planter.
    (Les erreurs des outils eux-mêmes sont déjà transmises au LLM par langchain-mcp-adapters.)"""
    try:
        return await handler(request)
    except Exception:
        return ToolMessage(
            content="Erreur : le serveur MCP ne répond pas. "
                    "Explique à l'utilisateur que la documentation est momentanément inaccessible.",
            tool_call_id=request.tool_call["id"], name=request.tool_call["name"], status="error")


async def agent_client():
    """Construit l'agent une seule fois. get_tools() demande au serveur la liste de ses outils."""
    global _agent
    if _agent is None:
        try:
            outils = await client.get_tools()
        except Exception as erreur:
            raise ConnectionError(f"Serveur MCP injoignable ({MCP_URL}). "
                                  "Lancez-le d'abord : python mcp_server.py") from erreur
        llm = ChatOllama(model=MODELE_LLM, base_url=OLLAMA_URL, temperature=0.1)
        # Le garde-fou est aussi placé ici : le client reformule la question avant de l'envoyer,
        # et le mot interdit pourrait disparaître avant d'arriver au serveur.
        _agent = create_agent(llm, tools=outils, system_prompt=CONSIGNE_CLIENT,
                              middleware=[garde_fou_securite, gerer_serveur_injoignable],
                              checkpointer=InMemorySaver())
    return _agent


def _texte(message):
    """Un outil MCP renvoie une liste de blocs {"type": "text", "text": ...} : on garde le texte."""
    if isinstance(message.content, str):
        return message.content
    return "\n".join(bloc.get("text", "") for bloc in message.content if isinstance(bloc, dict))


async def repondre_client(question, fil="demo"):
    """Pose une question à l'agent client. Renvoie la réponse et les outils appelés sur le serveur."""
    agent = await agent_client()
    etat = await agent.ainvoke({"messages": [HumanMessage(question)]},
                               config={"configurable": {"thread_id": fil}})
    messages = etat["messages"]
    debut = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    etapes = []
    for m in messages[debut + 1:]:
        if isinstance(m, AIMessage):
            etapes += [{"outil": a["name"], "arguments": a["args"]} for a in m.tool_calls]
        elif isinstance(m, ToolMessage):
            etapes.append({"resultat_de": m.name, "extrait": _texte(m)[:500]})
    return {"question": question, "reponse": messages[-1].content, "etapes": etapes}


if __name__ == "__main__":
    import logging
    for nom in ("httpx", "mcp"):
        logging.getLogger(nom).setLevel(logging.WARNING)

    async def demo():
        for question in ["Quelle huile faut-il utiliser pour la poupée (headstock) ?",
                         "Et à quelle fréquence faut-il la changer ?"]:
            r = await repondre_client(question)
            print("\nQUESTION :", question)
            for e in r["etapes"]:
                print("ÉTAPE :", e)
            print("RÉPONSE :", r["reponse"])

    asyncio.run(demo())
