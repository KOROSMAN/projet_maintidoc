"""MaintiDoc multi-agents : un orchestrateur envoie chaque demande vers UN agent spécialisé.

Différence avec graphe_agent.py :
  - graphe_agent.py  : un seul agent, qui choisit ses outils.
  - orchestrateur.py : un nœud classe la demande, puis passe la main à l'agent compétent.

    début ─► orchestrateur ─► fin   (réponse finale prête, ou demande refusée)
               │        ▲
               ├──► agent_documentaire ──┤   rag_maintidoc
               ├──► agent_historique ────┤   get_equipment_history
               └──► agent_tickets ───────┤   get_open_tickets, et rédaction d'un BROUILLON
                         │               │
                         └─► validation_humaine   le graphe se met en PAUSE ; create_ticket seulement
                                                  si une personne autorisée approuve le brouillon

Tous les outils sont sur le serveur MCP : l'orchestrateur n'accède ni au manuel, ni au registre, ni à la base.

Lancement (le serveur doit déjà tourner : python mcp_server.py) :   python orchestrateur.py
"""
import json
import logging
import re
import uuid
from typing import Annotated, Literal, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import ToolException
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from agent import MESSAGE_REFUS, garde_fou_securite
from approbation import signer
from client_mcp import _texte, client_pour
from config import MODELE_LLM, OLLAMA_URL
from parc import IDENTIFIANT, ecrire_identifiants

journal = logging.getLogger("maintidoc")
llm = ChatOllama(model=MODELE_LLM, base_url=OLLAMA_URL, temperature=0)


# ---------------------------------------------------------------- 1. État partagé

class EtatMaintenance(TypedDict):
    """Ce que l'orchestrateur et les agents se transmettent."""
    messages: Annotated[list[AnyMessage], add_messages]
    utilisateur: str | None           # personne connectée ; ses droits sont appliqués par le serveur MCP
    chemin_image: str                 # photo jointe (chemin sur la machine du serveur MCP), "" sinon
    categorie: str | None             # "documentation", "historique" ou "tickets"
    agent: str | None                 # agent choisi par l'orchestrateur
    etapes: list[dict]                # ce qui s'est passé, pour l'affichage
    details: dict                     # sources, incertitude, question à poser : fournis par l'agent documentaire
    brouillon: dict | None            # ticket rédigé mais pas créé, qui attend une approbation
    reponse_finale: str | None        # dès qu'elle existe, le graphe s'arrête


# ---------------------------------------------------------------- 2. Orchestrateur

class Classification(BaseModel):
    """Sortie structurée : le LLM ne peut répondre qu'avec une de ces trois catégories."""
    # La justification vient en premier : le LLM explique, puis choisit
    justification: str = Field(description="Une phrase, en français, expliquant le choix")
    categorie: Literal["documentation", "historique", "tickets"] = Field(
        description="documentation = manuel du constructeur ; historique = registre des machines de l'atelier ; "
                    "tickets = créer ou consulter des tickets")

AGENTS = {"documentation": "agent_documentaire", "historique": "agent_historique", "tickets": "agent_tickets"}


CONSIGNE_ORCHESTRATEUR = """Tu es l'orchestrateur d'un service de maintenance. Classe la demande dans UNE seule catégorie :
- documentation : ce qu'on lit dans le manuel du constructeur. Panne, symptôme, procédure, type ou quantité
  d'huile, emplacement d'une pièce, fréquence d'entretien conseillée en général ;
- historique : ce qu'on lit dans le registre de l'atelier, qui contient pour chaque machine (TOUR-01, COMP-01…)
  son modèle, son atelier, sa dernière vidange, sa prochaine échéance et ses interventions passées.
  Compter ou lister ces machines aussi ;
- tickets : la demande contient le mot « ticket » ou « demande d'intervention ».

Le manuel ne connaît pas les machines de l'atelier : il ne dit ni leur modèle, ni où elles sont, ni si elles
sont en retard. À l'inverse, le registre ne contient ni symptôme, ni procédure, ni quantité d'huile : ces
questions relèvent de la documentation, même quand une machine est citée.
Exemples :
- « TOUR-01 ne démarre pas » : documentation (symptôme)
- « TOUR-04 vibre beaucoup » : documentation (symptôme)
- « COMP-01 perd de la pression » : documentation (symptôme)
- « Comment vidanger TOUR-01 ? » : documentation (procédure)
- « Quelle quantité d'huile pour TOUR-03 ? » : documentation (caractéristique du constructeur)
- « TOUR-04 est de quel modèle ? » : historique (registre)
- « C'est quand, la prochaine vidange de TOUR-01 ? » : historique (échéance d'une machine précise)
- « Combien de machines dans l'atelier A ? » : historique (compter les machines)
- « Qu'a-t-on déjà fait sur TOUR-02 ? » : historique (interventions passées)
- « Fais un ticket, TOUR-04 vibre » : tickets
Demande hors sujet, salutation ou doute : documentation."""

# Deuxième essai, un peu moins figé, si le LLM se répète en boucle ou renvoie un JSON incomplet
classifieur = llm.with_structured_output(Classification).with_fallbacks(
    [ChatOllama(model=MODELE_LLM, base_url=OLLAMA_URL, temperature=0.4).with_structured_output(Classification)])


# Cette règle-là n'a pas besoin du LLM : dans les tests, il classait parfois « Crée un ticket pour COMP-01 :
# le séchoir fait du bruit » en documentation, à cause du symptôme
MOT_TICKET = re.compile(r"\btickets?\b|\bdemandes? d['’]intervention\b", re.IGNORECASE)


def _derniere_question(etat):
    return next(m.content for m in reversed(etat["messages"]) if isinstance(m, HumanMessage))


def orchestrateur(etat):
    """Passe deux fois : à la question (il choisit un agent), puis au retour de l'agent (il termine)."""
    if isinstance(etat["messages"][-1], AIMessage):        # un agent a rendu la main avec sa réponse
        return {}

    # Nouvelle question : même garde-fou que les autres modes, avant tout appel au LLM
    if garde_fou_securite.before_agent(etat, None):
        return {"messages": [AIMessage(MESSAGE_REFUS, name="orchestrateur")], "categorie": None, "agent": None,
                "brouillon": None, "details": {},
                "etapes": [{"orchestrateur": "demande refusée par le garde-fou"}],
                "reponse_finale": MESSAGE_REFUS}

    question = _derniere_question(etat)
    try:
        choix = (Classification(justification="La demande parle d'un ticket.", categorie="tickets")
                 if MOT_TICKET.search(question) else
                 classifieur.invoke([SystemMessage(CONSIGNE_ORCHESTRATEUR), HumanMessage(question)]))
    except Exception:                          # les deux essais ont échoué
        choix = Classification(justification="Classement impossible : documentation par défaut.",
                               categorie="documentation")
    agent = AGENTS[choix.categorie]
    return {"categorie": choix.categorie, "agent": agent, "brouillon": None, "details": {}, "reponse_finale": None,
            "etapes": [{"orchestrateur": agent, "justification": choix.justification}]}


def router(etat):
    """Arête conditionnelle : fin dès qu'une réponse finale existe, sinon l'agent choisi."""
    return "fin" if etat.get("reponse_finale") else etat["agent"]


def _rendre_la_main(etat, nom, messages, reponse):
    """Mise à jour de l'état commune aux agents : outils appelés + réponse finale."""
    appels = [{"agent": nom, "outil": a["name"], "arguments": a["args"]}
              for m in messages if isinstance(m, AIMessage) for a in m.tool_calls]
    return {"messages": [AIMessage(reponse, name=nom)], "etapes": etat["etapes"] + appels,
            "reponse_finale": reponse}


# ---------------------------------------------------------------- 3. Agent documentaire (outil DISTANT, via MCP)

CONSIGNE_DOCUMENTAIRE = """Tu es l'agent documentaire d'un atelier de maintenance. Tu ne connais pas les machines :
appelle TOUJOURS rag_maintidoc, avec la question du technicien recopiée en entier, en français."""

MESSAGE_INACCESSIBLE = ("Le service est momentanément inaccessible : le serveur MCP ne répond pas. "
                        "Réessayez plus tard ou consultez le manuel papier.")


def _erreur_outil(message):
    """« Error executing tool xxx: Machine introuvable » -> « Machine introuvable »"""
    return re.sub(r"^Error executing tool \w+: ", "", _texte(message))


async def _outil_mcp(nom, utilisateur):
    return next(o for o in await client_pour(utilisateur).get_tools() if o.name == nom)


async def agent_documentaire(etat):
    question, photo = _derniere_question(etat), etat.get("chemin_image") or ""

    @wrap_tool_call
    async def imposer_photo(request, handler):
        """Le chemin de la photo vient de l'état, jamais du LLM : il lui arrive d'en inventer un."""
        request.tool_call["args"]["chemin_image"] = photo
        return await handler(request)

    messages, details = [], {}
    try:
        outil = await _outil_mcp("rag_maintidoc", etat.get("utilisateur"))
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
        reponse = _erreur_outil(messages[-1])
        details = (messages[-1].artifact or {}).get("structured_content") or {}
    except Exception as erreur:
        journal.warning("agent_documentaire : %r", erreur)      # la vraie cause, pour l'administrateur
        reponse = MESSAGE_INACCESSIBLE
    return {**_rendre_la_main(etat, "agent_documentaire", messages, reponse), "details": details}


# ---------------------------------------------------------------- 4. Agent historique (via MCP, lecture seule)

CONSIGNE_HISTORIQUE = """Tu es l'agent historique d'un atelier de maintenance. Tu ne connais pas les machines :
appelle TOUJOURS get_equipment_history.
- La demande contient un ou plusieurs identifiants : un appel par machine.
- Elle porte sur des machines sans les nommer (« quelles machines… », « combien de tours… ») : un appel avec TOUTES."""

# « ma machine », « ce tour »... : sans identifiant, on demande lequel au lieu de laisser le LLM en choisir un
MACHINE_NON_NOMMEE = re.compile(r"\b(ma|mon|la|le|cette|ce|notre) (machine|tour|compresseur)\b", re.IGNORECASE)
FAMILLE = re.compile(r"\b(tours?|compresseurs?)\b", re.IGNORECASE)
ATELIER = re.compile(r"\batelier ([a-z])\b", re.IGNORECASE)
SUJET_MANUEL = re.compile(r"\b(huile|comment|procédure|panne|pièce)", re.IGNORECASE)


def _blocs_json(message):
    """Un outil MCP renvoie un bloc de texte JSON par élément."""
    return [json.loads(bloc["text"]) for bloc in message.content if bloc.get("type") == "text"]


def _afficher_fiches(fiches, question):
    """Texte écrit par le code, sans LLM : dans les tests, Qwen 7B oubliait des machines en retard
    et inventait des huiles. Ici, chaque mot vient du registre."""
    atelier = ATELIER.search(question)
    if len(fiches) > 1 and atelier:
        fiches = [f for f in fiches if f["atelier"].upper().endswith(" " + atelier[1].upper())]
    familles = {f[:4].upper() for f in FAMILLE.findall(IDENTIFIANT.sub("", question))}      # « les compresseurs... » -> {"COMP"}
    if len(fiches) > 1 and len(familles) == 1:
        fiches = [f for f in fiches if f["machine_id"][:4] in familles]
    lignes = []
    if len(fiches) > 1:
        retards = [f["machine_id"] for f in fiches if f["statut"].startswith("EN RETARD")]
        lignes.append(f"{len(fiches)} machines, dont {len(retards)} en retard de vidange"
                      + (f" : {', '.join(retards)}." if retards else "."))
    for f in fiches:
        lignes.append(f"**{f['machine_id']}** ({f['modele']}, {f['atelier']}) : {f['statut']}. "
                      f"Dernière vidange le {f['derniere_vidange']}, échéance le {f['prochaine_echeance']}.")
        lignes += [f"- {i['date']} · {i['type']} · {i['description']} ({i['technicien']})" for i in f.get("interventions", [])]
    if SUJET_MANUEL.search(question):
        lignes.append("Ceci vient du registre de l'atelier. Pour une question sur le manuel (huile, panne, procédure), "
                      "posez-la séparément.")
    return "\n\n".join(lignes).replace("\n\n- ", "\n- ") or "Aucune machine ne correspond."


async def agent_historique(etat):
    nom, question = "agent_historique", ecrire_identifiants(_derniere_question(etat))
    citees = sorted({m[0].upper() for m in IDENTIFIANT.finditer(question)})
    if MACHINE_NON_NOMMEE.search(question) and not citees:
        return _rendre_la_main(etat, nom, [], "De quelle machine s'agit-il ? Donnez son identifiant (ex. TOUR-01).")
    try:
        outil = await _outil_mcp("get_equipment_history", etat.get("utilisateur"))
        outil.return_direct = True                       # le LLM choisit l'appel, il ne rédige pas la réponse
        agent = create_agent(llm, tools=[outil], system_prompt=CONSIGNE_HISTORIQUE)
        messages = (await agent.ainvoke({"messages": [HumanMessage(question)]}))["messages"]
        demandees = sorted({a["args"].get("equipment_id", "").strip().upper()
                            for m in messages if isinstance(m, AIMessage) for a in m.tool_calls})
        if demandees != (citees or ["TOUTES"]):
            # Aucun appel, ou pas les machines citées : on fait nous-mêmes les bons appels
            appels = [{"name": outil.name, "args": {"equipment_id": m}, "id": m, "type": "tool_call"}
                      for m in citees or ["TOUTES"]]
            messages = [AIMessage("", tool_calls=appels)] + [await outil.ainvoke(a) for a in appels]
        resultats = [m for m in messages if isinstance(m, ToolMessage)]
        erreurs = [_erreur_outil(m) for m in resultats if m.status == "error"]
        fiches = [f for m in resultats if m.status != "error" for f in _blocs_json(m)]
        reponse = "\n\n".join(erreurs + ([_afficher_fiches(fiches, question)] if fiches else []))
    except Exception as erreur:
        journal.warning("agent_historique : %r", erreur)
        messages, reponse = [], MESSAGE_INACCESSIBLE
    return _rendre_la_main(etat, nom, messages, reponse)


# ---------------------------------------------------------------- 5. Agent tickets (brouillon, puis approbation)

class DemandeTicket(BaseModel):
    """Ce que le LLM décide. La machine et la description, elles, viennent du texte de la demande."""
    justification: str = Field(description="Une phrase : la personne veut-elle un nouveau ticket, ou voir les existants ?")
    action: Literal["creer", "lister"] = Field(
        description="creer = enregistrer un nouveau ticket ; lister = consulter les tickets existants")
    titre: str = Field(description="Titre court du problème, en français, 10 mots maximum, sans l'identifiant "
                                   "de la machine. Vide si action = lister")


CONSIGNE_TICKETS = """Tu prépares des tickets de maintenance à partir de la demande d'un technicien.
- action = creer : la personne demande un nouveau ticket (« ouvre », « crée », « fais », « il faut un ticket », « signale »…),
  même si elle n'a pas encore donné la machine ou le problème ;
- action = lister : elle pose une question sur les tickets existants (« quels tickets », « y a-t-il », « montre »…).
Pour le titre, résume uniquement ce qui est écrit : n'ajoute ni cause, ni solution, ni pièce."""


async def _appeler_mcp(nom, arguments, utilisateur=None):
    """Appelle un outil MCP depuis le code (sans LLM) et renvoie ses résultats décodés.
    Lève ToolException si l'outil refuse : machine inconnue, jeton invalide, base arrêtée..."""
    outil = await _outil_mcp(nom, utilisateur)
    resultat = await outil.ainvoke({"name": nom, "args": arguments, "id": nom, "type": "tool_call"})
    if resultat.status == "error":
        raise ToolException(_erreur_outil(resultat))
    return _blocs_json(resultat)


def _liste_tickets(lignes):
    return "\n".join(f"- n° {t['id']} · {t['equipment_id']} · {t['title']} · approuvé par {t['approved_by']} "
                     f"le {t['created_at']}" for t in lignes)


def _nettoyer_titre(texte):
    """Retire l'identifiant de la machine et ce qui reste autour (« Fuite sur TOUR-02 » -> « Fuite »)."""
    texte = re.sub(r"[\s:,-]*\b(sur|pour|du|de|le|la)?[\s:,-]*$", "", IDENTIFIANT.sub("", texte)).lstrip(" :-,")
    texte = " ".join(texte.split())
    return (texte[:1].upper() + texte[1:])[:120]


async def agent_tickets(etat):
    nom, question = "agent_tickets", ecrire_identifiants(_derniere_question(etat))
    citees = sorted({m[0].upper() for m in IDENTIFIANT.finditer(question)})
    try:
        demande = await llm.with_structured_output(DemandeTicket).ainvoke(
            [SystemMessage(CONSIGNE_TICKETS), HumanMessage(question)])
    except Exception:
        return _rendre_la_main(etat, nom, [], "Je n'ai pas compris la demande de ticket. Pouvez-vous la reformuler ?")
    if demande.action == "creer" and len(citees) != 1:
        return _rendre_la_main(etat, nom, [], "Pour quelle machine faut-il créer le ticket ? Indiquez un seul "
                                              "identifiant (ex. TOUR-01) et décrivez le problème.")

    # Les tickets ouverts servent dans les deux cas : pour les afficher, ou pour éviter un doublon
    arguments = {"equipment_id": citees[0] if len(citees) == 1 else "TOUTES"}
    appel = AIMessage("", tool_calls=[{"name": "get_open_tickets", "args": arguments, "id": "1", "type": "tool_call"}])
    try:
        existants = await _appeler_mcp("get_open_tickets", arguments, etat.get("utilisateur"))
    except ToolException as erreur:
        return _rendre_la_main(etat, nom, [appel], f"Demande impossible. {erreur}")
    except Exception:
        return _rendre_la_main(etat, nom, [], MESSAGE_INACCESSIBLE)
    if demande.action == "lister":
        return _rendre_la_main(etat, nom, [appel], _liste_tickets(existants) or "Aucun ticket ouvert.")

    # Rien n'est encore créé : le brouillon reste dans l'état du graphe, en attente d'une approbation
    # Titre du LLM ; s'il n'a recopié que la machine, on prend le texte écrit après les deux-points
    titre = _nettoyer_titre(demande.titre) or _nettoyer_titre(question.partition(":")[2]) or "Demande d'intervention"
    brouillon = {"id": str(uuid.uuid4()), "equipment_id": citees[0], "title": titre, "description": question[:2000],
                 "deja_ouverts": _liste_tickets(existants)}
    return {"brouillon": brouillon, "etapes": etat["etapes"] + [
        {"agent": nom, "outil": "get_open_tickets", "arguments": arguments}, {"agent": nom, "brouillon": titre}]}


async def validation_humaine(etat):
    """interrupt() met le graphe en pause. Il reprend ici quand une personne a répondu, avec
    {"decision": "approuver" ou "annuler", "utilisateur": identifiant}."""
    brouillon = etat["brouillon"]
    reponse = interrupt({"question": "Approuver la création de ce ticket ?", "brouillon": brouillon})
    decision, utilisateur = reponse["decision"], reponse["utilisateur"]

    if decision == "annuler":
        texte = f"Ticket annulé par {utilisateur} : rien n'a été créé."
    else:
        contenu = {c: brouillon[c] for c in ("equipment_id", "title", "description")}
        try:
            # Le jeton lie cette personne à ce contenu exact. Il n'est ni montré au LLM, ni gardé dans l'état.
            jeton = signer(brouillon, utilisateur)
            ticket = (await _appeler_mcp("create_ticket", {**contenu, "approval_token": jeton}, utilisateur))[0]
        except (PermissionError, ToolException) as erreur:
            return _approbation_echouee(etat, reponse, str(erreur))
        except Exception:
            return _approbation_echouee(etat, reponse, MESSAGE_INACCESSIBLE)
        texte = (f"Ticket n° {ticket['id']} créé pour {ticket['equipment_id']} : {ticket['title']} "
                 f"(approuvé par {ticket['approved_by']}).")
    return {"messages": [AIMessage(texte, name="validation_humaine")], "brouillon": None, "reponse_finale": texte,
            "etapes": etat["etapes"] + [{"validation_humaine": decision, "utilisateur": utilisateur}]}


def _approbation_echouee(etat, reponse, erreur):
    """Rien n'a été créé : le brouillon est conservé, et le graphe se remet en pause."""
    return {"brouillon": {**etat["brouillon"], "erreur": erreur}, "etapes": etat["etapes"] + [
        {"validation_humaine": "échec", "utilisateur": reponse["utilisateur"], "erreur": erreur}]}


def router_tickets(etat):
    """Tant qu'il n'y a pas de réponse finale, le brouillon attend une décision."""
    return "orchestrateur" if etat.get("reponse_finale") else "validation_humaine"


# ---------------------------------------------------------------- 6. Graphe

def creer_graphe(checkpointer=None):
    """checkpointer : garde l'état du graphe pendant la pause. Sans lui, impossible de reprendre."""
    constructeur = StateGraph(EtatMaintenance)
    constructeur.add_node("orchestrateur", orchestrateur)
    constructeur.add_node("agent_documentaire", agent_documentaire)
    constructeur.add_node("agent_historique", agent_historique)
    constructeur.add_node("agent_tickets", agent_tickets)
    constructeur.add_node("validation_humaine", validation_humaine)

    constructeur.add_edge(START, "orchestrateur")
    constructeur.add_conditional_edges("orchestrateur", router,
                                       {**{agent: agent for agent in AGENTS.values()}, "fin": END})
    constructeur.add_edge("agent_documentaire", "orchestrateur")      # chaque agent rend la main
    constructeur.add_edge("agent_historique", "orchestrateur")
    constructeur.add_conditional_edges("agent_tickets", router_tickets,
                                       {"validation_humaine": "validation_humaine", "orchestrateur": "orchestrateur"})
    constructeur.add_conditional_edges("validation_humaine", router_tickets,
                                       {"validation_humaine": "validation_humaine", "orchestrateur": "orchestrateur"})
    return constructeur.compile(checkpointer=checkpointer)


# Graphe sans mémoire : pour LangGraph Studio, qui gère la sienne
graph = creer_graphe()
# Graphe avec mémoire : pour traiter_demande et decider
graphe_memoire = creer_graphe(InMemorySaver())


def _resumer(etat, fil):
    """Même format de réponse, que le graphe soit terminé ou en pause."""
    brouillon = etat["brouillon"] if etat.get("__interrupt__") else None
    reponse = etat.get("reponse_finale")
    if brouillon:
        reponse = (f"Brouillon de ticket pour {brouillon['equipment_id']}\n\n**{brouillon['title']}**\n\n"
                   f"{brouillon['description']}\n\nRien n'est créé tant qu'une personne autorisée n'a pas approuvé.")
        if brouillon["deja_ouverts"]:
            reponse += f"\n\nDéjà ouvert pour cette machine :\n{brouillon['deja_ouverts']}"
        if brouillon.get("erreur"):
            reponse = f"⚠️ {brouillon['erreur']}\n\n{reponse}"
    return {"reponse": reponse, "categorie": etat["categorie"], "agent": etat["agent"],
            "etapes": etat["etapes"], "sources": [], "brouillon": brouillon, "fil": fil,
            **(etat.get("details") or {})}        # réponse documentaire : champs séparés au lieu d'un seul texte


async def traiter_demande(question, chemin_image="", fil=None, utilisateur=None):
    """Pose une question au système, au nom d'une personne connectée. Renvoie la réponse, l'agent choisi, les étapes et, si le graphe
    est en pause, le brouillon à approuver (avec le fil à redonner à decider)."""
    fil = fil or str(uuid.uuid4())
    etat = await graphe_memoire.ainvoke({"messages": [HumanMessage(question)], "chemin_image": chemin_image,
                                         "utilisateur": utilisateur},
                                        config={"configurable": {"thread_id": fil}})
    return {"question": question, **_resumer(etat, fil)}


async def decider(fil, decision, utilisateur):
    """Reprend le graphe en pause avec la décision d'une personne : "approuver" ou "annuler".
    `utilisateur` doit venir d'une connexion vérifiée, jamais d'un texte écrit par un LLM."""
    if decision not in ("approuver", "annuler") or not utilisateur.strip():
        raise ValueError("Il faut une décision (« approuver » ou « annuler ») et l'identifiant de la personne.")
    config = {"configurable": {"thread_id": fil}}
    if (await graphe_memoire.aget_state(config)).next != ("validation_humaine",):
        raise ValueError("Aucun brouillon n'attend de décision dans cette conversation.")
    etat = await graphe_memoire.ainvoke(Command(resume={"decision": decision, "utilisateur": utilisateur}), config=config)
    return _resumer(etat, fil)


async def oublier(fil):
    """Efface l'état d'une demande terminée, pour ne pas remplir la mémoire."""
    await graphe_memoire.checkpointer.adelete_thread(fil)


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
