"""Interface Streamlit de MaintiDoc.

Lancement (depuis la racine du projet) :   streamlit run app.py

- Barre latérale : charger un PDF, choisir les pages, l'indexer ; choisir le mode
  (agent LangChain, agent LangGraph ou RAG simple).
- Zone principale : conversation avec l'assistant ; chaque réponse affiche ses sources et ses images.
"""
import logging
import uuid
from pathlib import Path

import streamlit as st

from config import DOSSIER_DATA, MODELE_LLM, PAGES_PAR_DEFAUT, PDF_PAR_DEFAUT
from corpus import etiquettes, lire_pages
from utilisateurs import niveaux_accessibles, utilisateurs

logging.getLogger("httpx").setLevel(logging.WARNING)
st.set_page_config(page_title="MaintiDoc", page_icon="🔧", layout="wide")


def documents_indexes(utilisateur):
    """{fichier: {type: nombre}} des documents que la personne peut lire (vide si la base est inaccessible)."""
    from indexation import statistiques
    try:
        resultat = {}
        niveaux = niveaux_accessibles(utilisateur)
        for fichier, type_, nombre in statistiques():
            if etiquettes(fichier)["acces"] in niveaux:
                resultat.setdefault(fichier, {})[type_] = nombre
        return resultat
    except Exception:
        return {}


def indexer(chemin_pdf, pages, decrire):
    """Extraction + indexation du texte, des tableaux et des images, avec suivi d'avancement."""
    from images import indexer_images
    from indexation import indexer_pdf

    with st.status(f"Indexation de {Path(chemin_pdf).name}…", expanded=True) as statut:
        st.write("1/2 Texte et tableaux : extraction, découpage, embeddings bge-m3…")
        contenu, noeuds = indexer_pdf(chemin_pdf, pages)
        st.write(f"✔ {len(contenu['texte'])} pages, {len(noeuds)} morceaux indexés.")
        st.write("2/2 Images : " + ("descriptions par le modèle de vision + CLIP…" if decrire
                                    else "légendes + CLIP (mode rapide)…"))
        images = indexer_images(chemin_pdf, pages, afficher=st.write, decrire=decrire)
        st.write(f"✔ {len(images)} images indexées.")
        statut.update(label="Indexation terminée", state="complete")


# ------------------------------------------------------------------ Barre latérale
with st.sidebar:
    st.title("🔧 MaintiDoc")
    st.caption("Assistant documentaire pour la maintenance — RAG multimodal agentique")

    # Identité de démonstration, sans mot de passe : la connexion viendra avec l'API FastAPI
    personnes = utilisateurs()
    utilisateur = st.selectbox("Utilisateur (démo)", list(personnes),
                               format_func=lambda i: f"{personnes[i]['nom']} ({personnes[i]['role']})")
    if st.session_state.get("utilisateur") != utilisateur:      # autre personne : conversation neuve
        st.session_state.utilisateur = utilisateur
        st.session_state.messages, st.session_state.fil = [], str(uuid.uuid4())

    st.subheader("1. Documents")
    fichier_charge = st.file_uploader("Charger un PDF", type="pdf")
    pages_texte = st.text_input("Pages à indexer (vide = toutes)", placeholder="ex. 56-66, 76-78")
    decrire = st.checkbox("Décrire les images avec le modèle de vision (lent)", value=True)

    if st.button("Indexer ce PDF", disabled=fichier_charge is None or personnes[utilisateur]["role"] == "lecteur", use_container_width=True):
        dossier = DOSSIER_DATA / "uploads"
        dossier.mkdir(parents=True, exist_ok=True)
        chemin = dossier / fichier_charge.name
        chemin.write_bytes(fichier_charge.getvalue())
        indexer(chemin, lire_pages(pages_texte), decrire)

    if PDF_PAR_DEFAUT.exists() and st.button("Indexer le manuel South Bend (démo)",
                                             use_container_width=True):
        indexer(PDF_PAR_DEFAUT, PAGES_PAR_DEFAUT, decrire)

    docs = documents_indexes(utilisateur)
    if docs:
        with st.expander(f"Documents accessibles ({len(docs)})"):
            for fichier, types in docs.items():
                infos = etiquettes(fichier)
                remplace = "" if infos["statut"] == "en vigueur" else ", ⚠️ version remplacée"
                st.caption(f"📄 {infos['document']} — version {infos['version']}{remplace} — "
                           + ", ".join(f"{n} {t}" for t, n in types.items()))
    else:
        st.warning("Aucun document indexé (ou base Qdrant inaccessible).")

    st.subheader("2. Réglages")
    mode = st.radio("Mode", ["Agent LangChain (choisit ses outils)",
                             "Agent LangGraph (graphe écrit à la main)", "RAG simple"])
    perimetre = st.selectbox("Chercher dans", ["Tous les documents"] + list(docs),
                             format_func=lambda f: f if f == "Tous les documents" else etiquettes(f)["document"])
    fichier_filtre = None if perimetre == "Tous les documents" else perimetre
    if st.button("Nouvelle conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.fil = str(uuid.uuid4())
    st.caption(f"LLM : {MODELE_LLM} (Ollama)")

# ------------------------------------------------------------------ Conversation
st.session_state.setdefault("messages", [])
st.session_state.setdefault("fil", str(uuid.uuid4()))


def afficher_details(details):
    """Étapes de l'agent, sources et images d'une réponse."""
    if details.get("etapes"):
        with st.expander("🧠 Étapes de l'agent"):
            for e in details["etapes"]:
                if "outil" in e:
                    st.markdown(f"→ appelle **{e['outil']}** avec `{e['arguments']}`")
    sources = details.get("sources", [])
    if sources:
        with st.expander(f"📚 Sources ({len(sources)})"):
            for s in sources:
                st.markdown(f"**{s['document']}, page {s['page']}** ({s['type']}, version {s['version']}, "
                            f"score {s['score']})")
                st.caption(f"{s['fichier']} — {s['extrait'][:300]}")
        vues = []   # (chemin de l'image, légende courte), sans doublon
        for s in sources:
            chemin = s.get("image_path")
            if (s["type"].startswith("image") and chemin and Path(chemin).exists()
                    and chemin not in [v[0] for v in vues]):
                vues.append((chemin, f"page {s['page']}"))
        if vues:
            st.image([v[0] for v in vues[:3]], caption=[v[1] for v in vues[:3]], width=220)

st.header("Posez votre question")
st.caption("Exemples : « Le moteur surchauffe, que vérifier ? » · « Où est le voyant d'huile de la boîte "
           "de vitesses ? » · « Quelle huile pour la poupée et à quelle fréquence la changer ? »")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            afficher_details(message.get("details", {}))

if question := st.chat_input("Votre question sur la documentation…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans la documentation…"):
            try:
                if mode.startswith("Agent LangChain"):
                    from agent import repondre_agent
                    resultat = repondre_agent(question, fil=st.session_state.fil, fichier=fichier_filtre,
                                              utilisateur=utilisateur)
                elif mode.startswith("Agent LangGraph"):
                    from graphe_agent import repondre_graphe
                    resultat = repondre_graphe(question, fil=st.session_state.fil, fichier=fichier_filtre,
                                               utilisateur=utilisateur)
                else:
                    from rag import repondre
                    resultat = repondre(question, fichier=fichier_filtre, utilisateur=utilisateur)
            except Exception as erreur:
                resultat = {"reponse": f"⚠️ Erreur : {erreur}\n\nVérifiez que Docker (Qdrant) "
                                       "et Ollama sont démarrés.", "sources": []}
        st.markdown(resultat["reponse"])
        afficher_details(resultat)
    st.session_state.messages.append({"role": "assistant", "content": resultat["reponse"],
                                      "details": resultat})
