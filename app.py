"""Interface Streamlit de MaintiDoc.

Lancement (l'API et le serveur MCP doivent déjà tourner) :   streamlit run app.py

Streamlit n'est qu'un client de l'API : il ne touche ni à Qdrant, ni aux tickets, ni au LLM.
Les droits sont vérifiés par l'API ; ici, on se contente de cacher les boutons inutiles.

- Connexion : identifiant et mot de passe (python comptes.py pour les choisir).
- Barre latérale : documents accessibles, ajout d'un PDF, mode de réponse.
- Zone principale : conversation, photo jointe, sources, figures, et tickets à approuver.
"""
import time
import uuid

import httpx
import streamlit as st

from config import API_URL

st.set_page_config(page_title="MaintiDoc", page_icon="🔧", layout="wide")

MODES = {"assistant": "Assistant (documentation, historique, tickets)",
         "agent": "Agent LangChain (documentation, avec suivi)",
         "graphe": "Agent LangGraph (documentation, avec suivi)",
         "rag": "RAG simple"}


# ---------------------------------------------------------------- Appels à l'API

class ErreurApi(Exception):
    """Message de l'API à montrer à l'utilisateur."""


def appeler(methode, chemin, **options):
    """Appelle l'API avec la session en cours. Renvoie la réponse HTTP, ou lève ErreurApi."""
    entetes = {"Authorization": f"Bearer {st.session_state.jeton}"} if "jeton" in st.session_state else {}
    try:
        # 5 minutes : le LLM local est lent, surtout au premier appel
        reponse = httpx.request(methode, API_URL + chemin, headers=entetes, timeout=300, **options)
    except httpx.HTTPError:
        raise ErreurApi(f"L'API ne répond pas ({API_URL}). Lancez-la : python api.py") from None
    if reponse.status_code == 401 and "jeton" in st.session_state:
        st.session_state.clear()                       # session expirée : retour à la connexion
        st.session_state.message = "Session expirée : reconnectez-vous."
        st.rerun()
    if reponse.is_error:
        try:
            detail = reponse.json()["detail"]
        except (ValueError, KeyError):
            detail = "Erreur inattendue."
        raise ErreurApi(detail if isinstance(detail, str) else "Demande refusée : vérifiez la question et les fichiers.")
    return reponse


# ---------------------------------------------------------------- Connexion

def page_connexion():
    st.title("🔧 MaintiDoc")
    st.caption("Assistant documentaire pour la maintenance")
    if message := st.session_state.pop("message", None):
        st.info(message)
    with st.form("connexion"):
        identifiant = st.text_input("Identifiant")
        mot_de_passe = st.text_input("Mot de passe", type="password")
        if st.form_submit_button("Se connecter") and identifiant and mot_de_passe:
            try:
                jeton = appeler("POST", "/connexion", data={"username": identifiant, "password": mot_de_passe})
                st.session_state.jeton = jeton.json()["access_token"]
                st.session_state.moi = appeler("GET", "/moi").json()
                st.rerun()
            except ErreurApi as erreur:
                st.error(str(erreur))


if "moi" not in st.session_state:
    page_connexion()
    st.stop()

moi = st.session_state.moi
st.session_state.setdefault("messages", [])
st.session_state.setdefault("conversation", str(uuid.uuid4()))


def nouvelle_conversation():
    st.session_state.messages, st.session_state.conversation = [], str(uuid.uuid4())


# ---------------------------------------------------------------- Barre latérale

def ajouter_pdf():
    """Envoi d'un PDF, puis suivi de l'indexation qui continue côté API."""
    pdf = st.file_uploader("Ajouter un PDF", type="pdf")
    pages = st.text_input("Pages à indexer (vide = toutes)", placeholder="ex. 56-66, 76-78")
    decrire = st.checkbox("Décrire les images avec le modèle de vision (lent)", value=True)
    if st.button("Indexer ce PDF", disabled=pdf is None, use_container_width=True):
        try:
            appeler("POST", "/documents", files={"pdf": (pdf.name, pdf.getvalue(), "application/pdf")},
                    data={"pages": pages, "decrire": decrire})
            with st.status(f"Indexation de {pdf.name}…", expanded=True) as statut:
                ligne = st.empty()
                while (avancement := appeler("GET", "/indexation").json())["statut"] == "en cours":
                    ligne.write(avancement["message"])
                    time.sleep(2)
                ligne.write(avancement["message"])
                reussie = avancement["statut"] == "terminée"
                statut.update(label=f"Indexation {avancement['statut']}", state="complete" if reussie else "error")
        except ErreurApi as erreur:
            st.error(str(erreur))


with st.sidebar:
    st.title("🔧 MaintiDoc")
    st.markdown(f"**{moi['nom']}** ({moi['role']})")
    if st.button("Se déconnecter", use_container_width=True):
        try:
            appeler("POST", "/deconnexion")
        except ErreurApi:
            pass                                       # API arrêtée : on oublie quand même le jeton
        st.session_state.clear()
        st.rerun()

    if st.button("Relier mon compte Discord", use_container_width=True):
        try:
            code = appeler("POST", "/messagerie/code").json()
            st.info(f"Dans Discord, envoyez au bot : `/start code:{code['code']}` (valable {code['expire_dans'] // 60} minutes, "
                    "une seule fois). Ne donnez ce code à personne.")
        except ErreurApi as erreur:
            st.error(str(erreur))

    st.subheader("1. Documents")
    if moi["peut_approuver"]:                          # techniciens et responsables
        with st.expander("Ajouter un document"):
            ajouter_pdf()
    try:
        docs = {d["fichier"]: d for d in appeler("GET", "/documents").json()}
        with st.expander(f"Documents accessibles ({len(docs)})"):
            for d in docs.values():
                remplace = "" if d["statut"] == "en vigueur" else ", ⚠️ version remplacée"
                st.caption(f"📄 {d['document']} — version {d['version']}{remplace} — "
                           + ", ".join(f"{n} {t}" for t, n in d["passages"].items()))
    except ErreurApi as erreur:
        docs = {}
        st.warning(str(erreur))

    st.subheader("2. Réglages")
    mode = st.radio("Mode", list(MODES), format_func=MODES.get)
    fichier = st.selectbox("Chercher dans", [""] + list(docs), disabled=mode == "assistant",
                           format_func=lambda f: docs[f]["document"] if f else "Tous les documents")
    st.button("Nouvelle conversation", on_click=nouvelle_conversation, use_container_width=True)


# ---------------------------------------------------------------- Affichage d'une réponse

@st.cache_data(show_spinner=False, max_entries=200)
def figure(chemin, identifiant):
    """Octets d'une figure. L'identifiant fait partie du cache : il n'est pas partagé entre personnes."""
    return appeler("GET", chemin).content


INCERTITUDE = {"faible": "🟢 Incertitude faible", "moyenne": "🟡 Incertitude moyenne", "forte": "🔴 Incertitude forte"}


def afficher_details(r):
    """Incertitude, question à préciser, étapes, sources et figures."""
    if r.get("incertitude"):
        st.caption(INCERTITUDE[r["incertitude"]] + (f" — {r['a_verifier']}" if r["a_verifier"] else ""))
    if r.get("clarification"):
        st.info(f"❓ {r['clarification']}")
    if r.get("etapes"):
        with st.expander("🧠 Étapes"):
            for e in r["etapes"]:
                if "outil" in e:
                    st.markdown(f"→ appelle **{e['outil']}** avec `{e['arguments']}`")
                elif "orchestrateur" in e:
                    st.markdown(f"→ orchestrateur : **{e['orchestrateur']}** {e.get('justification', '')}")
    sources = r.get("sources", [])
    if sources:
        with st.expander(f"📚 Sources ({len(sources)})"):
            for s in sources:
                numero = f"[{s['numero']}] ✔ " if s["numero"] in r["citations"] else ""        # ✔ : citée dans la réponse
                st.markdown(f"{numero}**{s['document']}, page {s['page']}** ({s['type']}, version {s['version']}, "
                            f"score {s['score']})")
                st.caption(f"{s['fichier']} — {s['extrait']}")
        # Figures sans doublon : celles que la réponse cite d'abord
        ordre = sorted(sources, key=lambda s: s["numero"] not in r["citations"])
        vues = {s["image"]: f"page {s['page']}" for s in ordre if s["image"]}
        for colonne, (chemin, legende) in zip(st.columns(3), vues.items()):
            try:
                colonne.image(figure(chemin, moi["identifiant"]), caption=legende)
            except ErreurApi:
                pass                                   # figure absente : la source reste citée


def decider(numero, decision):
    """Appelé par les boutons : la réponse de l'API est ajoutée à la conversation."""
    try:
        reponse = appeler("POST", f"/brouillons/{numero}/decision", json={"decision": decision}).json()
    except ErreurApi as erreur:
        reponse = {"reponse": f"⚠️ {erreur}"}
    st.session_state.messages.append({"role": "assistant", "content": reponse["reponse"], "details": reponse})


def afficher_brouillons():
    """Tickets préparés qui attendent une décision. Le contenu affiché est exactement celui qui sera créé."""
    try:
        attente = appeler("GET", "/brouillons").json()
    except ErreurApi:
        return
    for b in attente:
        with st.container(border=True):
            st.markdown(f"📝 **Ticket à approuver — {b['equipment_id']}** (préparé par {b['auteur']})")
            st.text(f"Titre : {b['title']}\n\n{b['description']}")
            if b["deja_ouverts"]:
                st.caption(f"Déjà ouvert pour cette machine :\n{b['deja_ouverts']}")
            oui, non, _ = st.columns([2, 2, 3])
            oui.button("Approuver", key=f"oui-{b['id']}", on_click=decider, args=(b["id"], "approuver"),
                       disabled=not moi["peut_approuver"], type="primary", use_container_width=True)
            non.button("Annuler", key=f"non-{b['id']}", on_click=decider, args=(b["id"], "annuler"),
                       use_container_width=True)
            if not moi["peut_approuver"]:
                st.caption("Un technicien ou un responsable doit approuver ce ticket.")


# ---------------------------------------------------------------- Conversation

st.header("Posez votre question")
st.caption("Exemples : « Le moteur surchauffe, que vérifier ? » · « La vidange de TOUR-02 est-elle en retard ? » "
           "· « Ouvre un ticket pour TOUR-03 : fuite d'huile »")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        afficher_details(message.get("details", {}))

if saisie := st.chat_input("Votre question (photo possible)…", accept_file=True, file_type=["png", "jpg", "jpeg", "webp"]):
    question, photo = saisie.text.strip(), saisie.files[0] if saisie.files else None
    question = question or "Que montre cette photo, et que dit la documentation à ce sujet ?"
    affichee = question + (f"\n\n📷 *{photo.name}*" if photo else "")
    st.session_state.messages.append({"role": "user", "content": affichee})
    with st.chat_message("user"):
        st.markdown(affichee)
        if photo:
            st.image(photo, width=220)

    with st.chat_message("assistant"):
        with st.spinner("Je consulte la documentation et l'atelier…"):
            try:
                resultat = appeler("POST", "/demandes",
                                   data={"question": question, "mode": mode, "conversation": st.session_state.conversation,
                                         "fichier": "" if mode == "assistant" else fichier},
                                   files={"photo": (photo.name, photo.getvalue(), photo.type)} if photo else None).json()
            except ErreurApi as erreur:
                resultat = {"reponse": f"⚠️ {erreur}"}
        st.markdown(resultat["reponse"])
        afficher_details(resultat)
    st.session_state.messages.append({"role": "assistant", "content": resultat["reponse"], "details": resultat})

afficher_brouillons()
