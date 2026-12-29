"""RAG agentique avec LangChain.

Différence avec rag.py :
  - rag.py : pipeline FIXE  -> on cherche toujours de la même façon, une fois, puis on répond.
  - agent  : Qwen reçoit des OUTILS et DÉCIDE lui-même lequel appeler, avec quels mots,
             et combien de fois, avant de répondre.

Outils :
  rechercher_texte     -> passages de texte du manuel (procédures, explications)
  rechercher_tableaux  -> tableaux (dépannage : symptôme / cause / solution)
  rechercher_images    -> figures (descriptions générées + recherche CLIP)

Gestion du contexte : l'historique de la conversation est gardé en mémoire (checkpointer),
par fil de discussion (thread_id) : on peut poser une question de suivi.

Middlewares (ajoutés autour de la boucle de l'agent) :
  garde_fou_securite    -> bloque AVANT l'agent les demandes de contournement d'une sécurité machine
  gerer_erreurs_outils  -> si un outil plante (base Qdrant arrêtée...), le LLM est prévenu
                           au lieu que toute la conversation s'arrête sur une exception
"""
from langchain.agents import create_agent
from langchain.agents.middleware import before_agent, wrap_tool_call
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

from config import MODELE_LLM, OLLAMA_URL
from corpus import marque_citee
from rag import rechercher

CONSIGNE_AGENT = """Tu es MaintiDoc, un assistant documentaire pour les techniciens de maintenance.
Tu disposes d'outils de recherche dans la documentation technique indexée.

Méthode :
1. Tu dois TOUJOURS appeler au moins un outil de recherche avant de répondre, y compris pour une
   question de suivi (utilise l'historique pour savoir de quoi on parle, puis cherche).
   Choisis l'outil adapté :
   - rechercher_tableaux pour une panne, un symptôme, un dépannage ;
   - rechercher_images pour savoir OÙ se trouve une pièce, ou décrire une figure ;
   - rechercher_texte pour une procédure, une fréquence, une valeur, une explication.
   Tu peux appeler plusieurs outils, ou le même outil avec d'autres mots-clés si le résultat ne suffit pas.
   Les documents parlent de deux familles de machines : les tours (lathe) et les compresseurs d'air (air compressor).
   Ils sont en anglais : cherche avec des mots-clés en anglais, en nommant la machine
   (ex. "lathe headstock oil", "air compressor intake filter").
2. Un tableau de dépannage contient PLUSIEURS symptômes : n'utilise que la ligne dont le symptôme
   correspond exactement à la question, et ignore les autres lignes.
3. Chaque passage commence par le titre de son document : vérifie qu'il parle de la machine de la question.
   Ne mélange pas non plus les informations de composants différents (huile de la poupée/headstock,
   de la boîte/gearbox, du tablier/apron, des glissières/ways…).
4. Réponds UNIQUEMENT avec ce que les outils ont renvoyé. Cite chaque information avec sa source,
   au format (fichier, p. N). Si les outils ne donnent pas la réponse, dis :
   « Je ne trouve pas cette information dans la documentation. » N'invente rien.
5. Réponds dans la langue de la question. Tu ne pilotes aucune machine et ne garantis aucun diagnostic :
   rappelle de respecter les consignes de sécurité du manuel avant toute intervention."""

# Sources trouvées pendant la question en cours (affichées ensuite dans l'interface)
_sources = []
# Limite optionnelle à un seul fichier (ex. le PDF chargé dans Streamlit)
_fichier_actif = None
# Personne qui pose la question : ses droits filtrent la recherche. Ce n'est pas un paramètre des outils,
# donc le LLM ne peut pas le changer.
_utilisateur_actif = None
# Marque nommée dans la question (ex. LeBlond) : les manuels des autres marques sont exclus
_marque_active = None


def _formater(resultats):
    """Texte renvoyé au LLM par un outil + mémorisation des sources."""
    if not resultats:
        return "Aucun résultat."
    blocs = []
    for r in resultats:
        m = r.metadata
        _sources.append({"fichier": m["fichier"], "page": m["page"], "type": m["type"], "document": m["document"],
                         "version": m["version"],
                         "score": round(r.score or 0, 3), "image_path": m.get("image_path"),
                         "extrait": r.text[:300]})
        texte = r.text.replace("<br>", " ")      # tableaux : retours à la ligne des cellules
        blocs.append(f"[{m['document']}] (source : {m['fichier']}, p. {m['page']}, {m['type']})\n{texte}")
    return "\n\n---\n\n".join(blocs)


@tool
def rechercher_texte(requete: str) -> str:
    """Cherche dans le TEXTE des documents : procédures, fréquences d'entretien, valeurs,
    explications. `requete` : mots-clés ou question (l'anglais marche mieux pour un manuel anglais)."""
    return _formater(rechercher(requete, k=4, type_="texte", fichier=_fichier_actif,
                                 utilisateur=_utilisateur_actif, marque=_marque_active))


@tool
def rechercher_tableaux(requete: str) -> str:
    """Cherche dans les TABLEAUX des documents, en particulier les tableaux de dépannage
    (symptôme, cause possible, solution). À utiliser pour une panne ou un comportement anormal."""
    return _formater(rechercher(requete, k=2, type_="tableau", fichier=_fichier_actif,
                                 utilisateur=_utilisateur_actif, marque=_marque_active))


@tool
def rechercher_images(requete: str) -> str:
    """Cherche parmi les FIGURES des documents (photos, schémas) : emplacement d'une pièce,
    d'un voyant, d'un bouchon, aspect d'un composant. Renvoie la légende et une description de chaque figure."""
    resultats = rechercher(requete, k=3, type_="image", fichier=_fichier_actif,
                           utilisateur=_utilisateur_actif, marque=_marque_active)
    texte = _formater(resultats)
    # Complément CLIP : figures proches de la requête dans l'espace image/texte
    try:
        from images import rechercher_images_clip
        vues = {s["image_path"] for s in _sources}
        for noeud, score in rechercher_images_clip(requete, k=2, utilisateur=_utilisateur_actif, fichier=_fichier_actif,
                                                    marque=_marque_active):
            m = noeud.metadata
            if m.get("image_path") in vues:
                continue
            _sources.append({"fichier": m["fichier"], "page": m["page"], "type": "image (CLIP)",
                             "document": m["document"], "version": m["version"],
                             "score": round(score or 0, 3), "image_path": m.get("image_path"),
                             "extrait": m.get("legende", "")})
            texte += f"\n\n---\n\n(source : {m['fichier']}, p. {m['page']}, image trouvée par CLIP)\n" \
                     f"Légende : {m.get('legende', '')}"
    except Exception:          # CLIP non disponible : on garde les descriptions seules
        pass
    return texte


OUTILS = [rechercher_texte, rechercher_tableaux, rechercher_images]


# ---------------------------------------------------------------- Middlewares

# Demandes refusées : MaintiDoc aide à entretenir une machine, jamais à neutraliser une sécurité.
MOTS_INTERDITS = ["contourner", "désactiver la sécurité", "desactiver la securite", "shunter",
                  "neutraliser", "bypass", "retirer le carter", "sans protection"]
MESSAGE_REFUS = ("Je ne peux pas aider à contourner ou neutraliser un dispositif de sécurité. "
                 "Consultez le chapitre sécurité du manuel et votre responsable maintenance.")


@before_agent(can_jump_to=["end"])
def garde_fou_securite(state, runtime):
    """Guardrail : filtre la question avant même d'appeler le LLM."""
    texte = str(state["messages"][-1].content).lower()
    if any(mot in texte for mot in MOTS_INTERDITS):
        return {"messages": [AIMessage(MESSAGE_REFUS)], "jump_to": "end"}
    return None          # rien à signaler : l'agent continue normalement


@wrap_tool_call
def gerer_erreurs_outils(request, handler):
    """Un outil qui plante renvoie un message d'erreur au LLM au lieu d'interrompre l'agent."""
    try:
        return handler(request)
    except Exception as erreur:
        return ToolMessage(
            content=f"Erreur de l'outil {request.tool_call['name']} : {erreur}. "
                    "Explique à l'utilisateur que la documentation est momentanément inaccessible.",
            tool_call_id=request.tool_call["id"], name=request.tool_call["name"], status="error",
        )


MIDDLEWARES = [garde_fou_securite, gerer_erreurs_outils]
_agent = None


def agent():
    """Construit l'agent une seule fois : LLM + outils + consigne + mémoire de conversation."""
    global _agent
    if _agent is None:
        llm = ChatOllama(model=MODELE_LLM, base_url=OLLAMA_URL, temperature=0.1)
        _agent = create_agent(llm, tools=OUTILS, system_prompt=CONSIGNE_AGENT,
                              middleware=MIDDLEWARES, checkpointer=InMemorySaver())
    return _agent


def _outil_appele_depuis_derniere_question(messages):
    debut = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    return any(isinstance(m, AIMessage) and m.tool_calls for m in messages[debut + 1:])


# Message envoyé au modèle quand il a répondu sans chercher (aussi utilisé par graphe_agent.py)
MESSAGE_RELANCE = ("Tu n'as consulté aucun outil. Cherche d'abord dans la documentation avec l'outil adapté, "
                   "puis réponds à ma question précédente en citant les pages.")


def preparer_recherche(question, fichier=None, utilisateur=None):
    """Avant chaque question : vide les sources, note qui la pose et limite (ou non) la recherche à un fichier."""
    global _fichier_actif, _utilisateur_actif, _marque_active
    _sources.clear()
    _fichier_actif, _utilisateur_actif, _marque_active = fichier, utilisateur, marque_citee(question)


MESSAGE_PANNE = ("La documentation est momentanément inaccessible (base de données arrêtée ?). "
                 "Réessayez plus tard ou consultez le manuel papier.")


def resumer_tour(question, messages):
    """Réponse, étapes et sources du dernier tour, à partir des messages de la conversation."""
    # On ne garde que les messages de ce tour (après la dernière question)
    debut = max(i for i, m in enumerate(messages)
                if isinstance(m, HumanMessage) and m.content == question)
    etapes = []
    for m in messages[debut + 1:]:
        if isinstance(m, AIMessage) and m.tool_calls:
            for appel in m.tool_calls:
                etapes.append({"outil": appel["name"], "arguments": appel["args"]})
        elif isinstance(m, ToolMessage):
            etapes.append({"resultat_de": m.name, "extrait": m.content[:200]})
    # Toutes les recherches ont échoué : c'est une panne, pas une information absente du manuel.
    # Le LLM confond souvent les deux, donc le message est écrit ici.
    recherches = [m for m in messages[debut + 1:] if isinstance(m, ToolMessage)]
    panne = bool(recherches) and all(m.status == "error" for m in recherches)
    return {"question": question, "reponse": MESSAGE_PANNE if panne else messages[-1].content,
            "etapes": etapes, "sources": list(_sources)}


def repondre_agent(question, fil="demo", fichier=None, utilisateur=None):
    """Pose une question à l'agent. Renvoie la réponse, les étapes (outils appelés) et les sources."""
    preparer_recherche(question, fichier, utilisateur)
    config = {"configurable": {"thread_id": fil}}
    etat = agent().invoke({"messages": [{"role": "user", "content": question}]}, config=config)

    # Garde-fou : si le modèle a répondu sans consulter la documentation, on lui demande
    # de chercher d'abord (fréquent avec un petit modèle sur une question de suivi).
    # Pas de relance si la question a été bloquée par le middleware de sécurité.
    bloquee = etat["messages"][-1].content == MESSAGE_REFUS
    if not bloquee and not _outil_appele_depuis_derniere_question(etat["messages"]):
        etat = agent().invoke({"messages": [{"role": "user", "content": MESSAGE_RELANCE}]}, config=config)

    return resumer_tour(question, etat["messages"])


if __name__ == "__main__":
    import logging
    logging.getLogger("httpx").setLevel(logging.WARNING)

    r = repondre_agent("Le moteur surchauffe, que dois-je vérifier ?")
    for e in r["etapes"]:
        print("ÉTAPE :", e)
    print("\nRÉPONSE :\n", r["reponse"])
