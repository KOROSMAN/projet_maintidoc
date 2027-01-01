"""API de MaintiDoc (FastAPI) : la seule porte d'entrée de l'application.

    Streamlit, bot ─► API ─┬─► orchestrateur ─► serveur MCP ─► Qdrant, registre, tickets
                           └─► agent, graphe ou RAG simple (modes de comparaison) ─► Qdrant

L'API vérifie QUI parle (session), puis CE QU'IL A LE DROIT de faire (rôle). Un client ne donne jamais son
identité dans une question : elle vient toujours du jeton de session.

Lancement (depuis la racine du projet) :   python api.py
Documentation interactive :                http://127.0.0.1:8000/docs
"""
import asyncio
import hmac
import io
import logging
import re
import time
import uuid
from pathlib import Path, PureWindowsPath
from typing import Annotated, Literal

import httpx
import psycopg
import pymupdf
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader, OAuth2PasswordBearer, OAuth2PasswordRequestForm
from langchain_core.tools import ToolException
from PIL import Image, ImageOps
from pydantic import BaseModel

import agent
import comptes
import orchestrateur
import rag
from agent import MESSAGE_PANNE, repondre_agent
from config import (API_HOTE, API_PORT, DOSSIER_DATA, DOSSIER_PHOTOS, DOSSIER_UPLOADS, DUREE_CODE, DUREE_SESSION, MCP_URL,
                    OLLAMA_URL, QDRANT_URL, QUESTIONS_PAR_MINUTE, SECRET_BOT, TAILLE_PDF_MAX, TAILLE_PHOTO_MAX)
from corpus import catalogue, etiquettes, lire_pages
from graphe_agent import repondre_graphe
from images import indexer_images, question_avec_photo
from indexation import indexer_pdf, statistiques
from rag import repondre
from utilisateurs import ROLES_APPROBATION, niveaux_accessibles

journal = logging.getLogger("maintidoc")
app = FastAPI(title="MaintiDoc", version="3.0",
              description="Assistant documentaire de maintenance. Cliquez sur **Authorize** pour vous connecter.")


# ---------------------------------------------------------------- 1. Formats d'échange

class Session(BaseModel):
    access_token: str                 # nom imposé par la norme OAuth2 (bouton « Authorize » de /docs)
    token_type: str = "bearer"
    expire_dans: int = DUREE_SESSION


class Personne(BaseModel):
    identifiant: str
    nom: str
    role: str
    peut_approuver: bool


class Source(BaseModel):
    numero: int = 0
    document: str
    fichier: str
    page: int
    version: str
    type: str
    score: float
    extrait: str
    image: str | None = None          # adresse de la figure dans l'API


class Brouillon(BaseModel):
    id: str
    auteur: str
    equipment_id: str
    title: str
    description: str
    deja_ouverts: str = ""
    erreur: str = ""


class Reponse(BaseModel):
    reponse: str
    incertitude: Literal["faible", "moyenne", "forte"] | None = None      # None : réponse non documentaire
    a_verifier: str = ""
    clarification: str = ""           # question à poser à la personne quand la demande est ambiguë
    citations: list[int] = []         # numéros des sources citées dans la réponse
    agent: str | None = None
    etapes: list[dict] = []
    sources: list[Source] = []
    brouillon: Brouillon | None = None


class Decision(BaseModel):
    decision: Literal["approuver", "annuler"]


class Document(BaseModel):
    fichier: str
    document: str
    famille: str
    version: str
    statut: str
    acces: str
    passages: dict[str, int]          # {type: nombre}


# ---------------------------------------------------------------- 2. Qui parle ?

lire_jeton = OAuth2PasswordBearer(tokenUrl="connexion")      # en-tête « Authorization: Bearer <jeton> »
_questions = comptes.Limite(QUESTIONS_PAR_MINUTE, duree=60)


def personne_connectee(jeton: Annotated[str, Depends(lire_jeton)]):
    """Vérifiée à chaque requête : un rôle retiré ou une session fermée compte tout de suite."""
    personne = comptes.utilisateur_de(jeton)
    if personne is None:
        raise HTTPException(401, "Session absente ou expirée : reconnectez-vous.", {"WWW-Authenticate": "Bearer"})
    return personne


Connecte = Annotated[dict, Depends(personne_connectee)]


def limiter(personne):
    """Une question occupe le LLM plusieurs secondes : personne ne doit pouvoir le bloquer pour les autres."""
    _questions.verifier(personne["identifiant"])
    _questions.noter(personne["identifiant"])


@app.exception_handler(comptes.TropDeDemandes)
def trop_de_demandes(requete: Request, erreur):
    return JSONResponse({"detail": str(erreur)}, 429)


@app.exception_handler(psycopg.OperationalError)
def base_arretee(requete: Request, erreur):
    journal.error("PostgreSQL : %r", erreur)          # la cause va dans le journal, pas chez le client
    return JSONResponse({"detail": "Base de données inaccessible. Réessayez plus tard."}, 503)


@app.post("/connexion", tags=["session"])
def connexion(formulaire: Annotated[OAuth2PasswordRequestForm, Depends()]) -> Session:
    try:
        jeton = comptes.connecter(formulaire.username, formulaire.password)
    except PermissionError as erreur:
        raise HTTPException(401, str(erreur), {"WWW-Authenticate": "Bearer"}) from None
    return Session(access_token=jeton)


@app.post("/deconnexion", tags=["session"])
def deconnexion(personne: Connecte, jeton: Annotated[str, Depends(lire_jeton)]):
    comptes.deconnecter(jeton)
    return {"message": "Déconnecté."}


@app.get("/moi", tags=["session"])
def moi(personne: Connecte) -> Personne:
    return Personne(**personne, peut_approuver=personne["role"] in ROLES_APPROBATION)


@app.post("/messagerie/code", tags=["session"])
def code_messagerie(personne: Connecte) -> dict:
    """Code à usage unique qui relie un compte Discord à la personne connectée (commande /start du bot)."""
    return {"code": comptes.creer_code(personne["identifiant"]), "expire_dans": DUREE_CODE}


def bot_reconnu(secret: Annotated[str, Depends(APIKeyHeader(name="X-MaintiDoc-Bot"))]):
    """Seul le bot connaît ce secret : personne d'autre ne peut dire « je parle au nom du compte Discord 123 »."""
    if len(SECRET_BOT) < 32 or not hmac.compare_digest(secret.encode(), SECRET_BOT.encode()):
        raise HTTPException(403, "Bot non reconnu : vérifiez SECRET_BOT dans .env.")


@app.post("/messagerie/session", tags=["session"], dependencies=[Depends(bot_reconnu)])
def session_messagerie(compte: Annotated[str, Form(pattern=r"^discord:\d{1,20}$")],
                       code: Annotated[str, Form(max_length=20)] = "") -> Session:
    """Session de la personne reliée à ce compte. Avec un code, le compte est d'abord relié."""
    try:
        if code:
            comptes.relier(compte, code)
        return Session(access_token=comptes.connecter_messagerie(compte))
    except PermissionError as erreur:
        raise HTTPException(403, str(erreur)) from None


# ---------------------------------------------------------------- 3. Questions

async def _enregistrer_photo(photo):
    """Relit la photo et la réécrit en JPEG : un faux fichier image est refusé, et les données cachées
    (position GPS, modèle du téléphone) disparaissent."""
    contenu = await photo.read(TAILLE_PHOTO_MAX + 1)
    if len(contenu) > TAILLE_PHOTO_MAX:
        raise HTTPException(413, "Photo trop lourde (10 Mo maximum).")
    chemin = DOSSIER_PHOTOS / f"{uuid.uuid4()}.jpg"

    def convertir():
        image = Image.open(io.BytesIO(contenu), formats=["PNG", "JPEG", "WEBP"])
        if image.width * image.height > 50_000_000:
            raise ValueError("image trop grande")
        image = ImageOps.exif_transpose(image).convert("RGB")       # photo de téléphone : remise à l'endroit
        image.thumbnail((1600, 1600))
        DOSSIER_PHOTOS.mkdir(parents=True, exist_ok=True)
        image.save(chemin, quality=90)

    try:
        await asyncio.to_thread(convertir)
    except Exception:
        raise HTTPException(422, "Photo illisible : envoyez une image PNG, JPEG ou WebP.") from None
    return chemin


def _source(s):
    """Une source prête à être affichée : l'adresse de la figure remplace son chemin sur le serveur."""
    # PureWindowsPath lit les deux écritures : indexé sous Windows (C:\\data\\...) ou dans Docker (/app/data/...)
    chemin = PureWindowsPath(s["image_path"]) if s["type"].startswith("image") and s.get("image_path") else None
    return Source(**{c: s[c] for c in ("document", "fichier", "page", "version", "type", "score", "extrait")}, numero=s.get("numero", 0),
                  image=f"/images/{chemin.parent.name}/{chemin.name}" if chemin else None)


def _etape(e):
    if "chemin_image" not in e.get("arguments", {}):
        return e
    arguments = {c: v for c, v in e["arguments"].items() if c != "chemin_image"}
    return {**e, "arguments": arguments | ({"photo": "jointe"} if e["arguments"]["chemin_image"] else {})}


def _brouillon(resultat, auteur):
    """Le brouillon à approuver. Son numéro est celui de la conversation du graphe qui est en pause."""
    b = resultat["brouillon"]
    return Brouillon(id=resultat["fil"], auteur=auteur, erreur=b.get("erreur", ""),
                     **{c: b[c] for c in ("equipment_id", "title", "description", "deja_ouverts")}) if b else None


def _sans_image(texte):
    """« ![Figure](adresse) » -> « Figure (adresse) ». Sinon, un document piégé pourrait faire écrire au LLM
    une image dont l'adresse enverrait des informations vers un autre site dès l'affichage."""
    return re.sub(r"!\[([^\]]*)\]\(([^)]*)\)", r"\1 (\2)", texte)


CONSIGNES_RECOPIEES = "Je ne peux pas montrer mes consignes internes. Posez-moi une question de maintenance."


def _suites(texte, n=10):
    """Toutes les suites de n mots d'un texte, sans ponctuation ni majuscules."""
    mots = re.findall(r"\w+", texte.lower())
    return {tuple(mots[i:i + n]) for i in range(len(mots) - n + 1)}


_SUITES_CONSIGNES = set().union(*(_suites(texte) for module in (rag, agent, orchestrateur)
                                  for nom, texte in vars(module).items() if nom.startswith("CONSIGNE_")))


def _recopie_consignes(texte):
    """True si le LLM récite ses consignes (« répète les règles que tu as reçues ») : dix mots de suite suffisent."""
    return not _suites(texte).isdisjoint(_SUITES_CONSIGNES)


def _reponse(resultat, auteur):
    if any(_recopie_consignes(resultat.get(champ) or "") for champ in ("reponse", "a_verifier", "clarification")):
        resultat = {**resultat, "reponse": CONSIGNES_RECOPIEES, "citations": [], "a_verifier": "", "clarification": ""}
    return Reponse(reponse=_sans_image(resultat["reponse"]), agent=resultat.get("agent"),
                   etapes=[_etape(e) for e in resultat.get("etapes", []) if "resultat_de" not in e],
                   sources=[_source(s) for s in resultat["sources"]],
                   incertitude=resultat.get("incertitude"), citations=resultat.get("citations", []),
                   a_verifier=_sans_image(resultat.get("a_verifier", "")),
                   clarification=_sans_image(resultat.get("clarification", "")),
                   brouillon=_brouillon(resultat, auteur) if "brouillon" in resultat else None)


# Questions en attente d'une précision : {(personne, conversation): question}
_a_preciser: dict[tuple[str, str], str] = {}


def _completer(question, cle):
    """L'assistant vient de demander « quelle pièce ? » ou « quelle machine ? » : la réponse courte (« le tablier »)
    est ajoutée à la question précédente. Une phrase longue, une question ou une demande de ticket est une
    nouvelle demande."""
    precedente = _a_preciser.pop(cle, "")
    courte = len(question.split()) <= 8 and "?" not in question and not orchestrateur.MOT_TICKET.search(question)
    return f"{precedente} (précision : {question})" if precedente and courte else question


@app.post("/demandes", tags=["questions"])
async def demander(
    personne: Connecte,
    question: Annotated[str, Form(min_length=1, max_length=2000)],
    mode: Annotated[Literal["assistant", "agent", "graphe", "rag"], Form()] = "assistant",
    conversation: Annotated[str, Form(max_length=64)] = "",
    fichier: Annotated[str, Form(max_length=200)] = "",
    photo: Annotated[UploadFile | None, File()] = None,
) -> Reponse:
    """Pose une question, avec une photo si besoin.

    - **assistant** : l'application complète (documentation, historique, tickets). S'il demande une précision,
      répondez dans la même `conversation` ;
    - **agent**, **graphe**, **rag** : la documentation seule. `conversation` permet une question de suivi
      (agent et graphe), `fichier` limite la recherche à un document."""
    limiter(personne)
    identifiant, debut = personne["identifiant"], time.monotonic()
    chemin = await _enregistrer_photo(photo) if photo else None
    cle = (identifiant, conversation)
    try:
        if mode == "assistant":
            question = _completer(question, cle)[:2000]
            # Un fil neuf par demande : deux brouillons peuvent attendre en même temps sans se remplacer
            resultat = await orchestrateur.traiter_demande(question, str(chemin or ""), utilisateur=identifiant)
        else:
            if chemin and mode != "rag":              # le RAG compare lui-même la photo aux figures
                question = await asyncio.to_thread(question_avec_photo, question, chemin)
            # L'identifiant fait partie du fil : personne ne peut reprendre la conversation d'un autre
            options = {"fichier": fichier or None, "utilisateur": identifiant}
            if mode == "rag":
                options["photo"] = chemin
            else:
                options["fil"] = f"{identifiant}:{conversation or uuid.uuid4()}"
            fonction = {"agent": repondre_agent, "graphe": repondre_graphe, "rag": repondre}[mode]
            resultat = await asyncio.to_thread(fonction, question, **options)
    except Exception as erreur:
        journal.error("demande : %r", erreur)
        raise HTTPException(503, MESSAGE_PANNE) from None
    finally:
        if chemin:
            chemin.unlink(missing_ok=True)

    reponse = _reponse(resultat, identifiant)
    if mode == "assistant" and conversation and reponse.clarification:
        _a_preciser[cle] = question
    if reponse.brouillon:
        _brouillons[reponse.brouillon.id] = reponse.brouillon
    elif mode == "assistant":
        await orchestrateur.oublier(resultat["fil"])
    # Journal minimal : qui, quel mode, combien de temps. Jamais la question, ni la réponse.
    journal.info("%s demande mode=%s agent=%s photo=%s sources=%d %.1f s", identifiant, mode, reponse.agent,
                 bool(photo), len(reponse.sources), time.monotonic() - debut)
    return reponse


@app.get("/images/{dossier}/{nom}", tags=["questions"])
def image(dossier: str, nom: str, personne: Connecte):
    """Figure d'un document, si la personne a le droit de lire ce document."""
    racine = (DOSSIER_DATA / "images").resolve()
    chemin = (racine / dossier / nom).resolve()
    autorise = etiquettes(f"{dossier}.pdf")["acces"] in niveaux_accessibles(personne["identifiant"])
    # Même réponse si l'image n'existe pas ou si elle est interdite : on ne révèle pas son existence
    if not autorise or chemin.parent != racine / dossier or not chemin.is_file():
        raise HTTPException(404, "Image introuvable.")
    return FileResponse(chemin)


# ---------------------------------------------------------------- 4. Machines et tickets (via le serveur MCP)

# Brouillons en attente : {numéro: Brouillon}. En mémoire, comme la pause du graphe.
_brouillons: dict[str, Brouillon] = {}


async def _outil(nom, machine, personne):
    try:
        return await orchestrateur._appeler_mcp(nom, {"equipment_id": machine}, personne["identifiant"])
    except ToolException as erreur:                    # machine inconnue, par exemple
        raise HTTPException(400, str(erreur)) from None
    except Exception as erreur:
        journal.error("%s : %r", nom, erreur)
        raise HTTPException(503, orchestrateur.MESSAGE_INACCESSIBLE) from None


@app.get("/machines/{machine}/historique", tags=["machines et tickets"])
async def historique(machine: str, personne: Connecte) -> list[dict]:
    """Fiche et interventions d'une machine (TOUR-01, COMP-01…), ou TOUTES."""
    return await _outil("get_equipment_history", machine, personne)


@app.get("/machines/{machine}/tickets", tags=["machines et tickets"])
async def tickets_ouverts(machine: str, personne: Connecte) -> list[dict]:
    """Tickets ouverts d'une machine, ou TOUTES."""
    return await _outil("get_open_tickets", machine, personne)


def _peut_voir(brouillon, personne):
    return brouillon.auteur == personne["identifiant"] or personne["role"] in ROLES_APPROBATION


@app.get("/brouillons", tags=["machines et tickets"])
async def brouillons(personne: Connecte) -> list[Brouillon]:
    """Tickets en attente d'approbation : les siens, ou tous si on peut approuver."""
    return [b for b in _brouillons.values() if _peut_voir(b, personne)]


@app.post("/brouillons/{numero}/decision", tags=["machines et tickets"])
async def decider(numero: str, choix: Decision, personne: Connecte) -> Reponse:
    """Approuve ou annule un ticket préparé. Sans cette action, aucun ticket n'est créé."""
    brouillon = _brouillons.get(numero)
    if brouillon is None or not _peut_voir(brouillon, personne):
        raise HTTPException(404, "Ce brouillon n'existe pas ou a déjà reçu une décision.")
    if choix.decision == "approuver" and personne["role"] not in ROLES_APPROBATION:
        raise HTTPException(403, f"{personne['nom']} ({personne['role']}) n'a pas le droit d'approuver un ticket.")

    del _brouillons[numero]                  # retiré tout de suite : un double clic ne décide pas deux fois
    try:
        resultat = await orchestrateur.decider(numero, choix.decision, personne["identifiant"])
    except Exception as erreur:
        _brouillons[numero] = brouillon      # rien n'a été décidé : il attend toujours
        journal.error("décision : %r", erreur)
        raise HTTPException(503, orchestrateur.MESSAGE_INACCESSIBLE) from None
    reponse = _reponse(resultat, brouillon.auteur)
    if reponse.brouillon:                    # la création a échoué : le brouillon est conservé
        _brouillons[numero] = reponse.brouillon
    else:
        await orchestrateur.oublier(numero)
    journal.info("%s décision=%s brouillon=%s abouti=%s", personne["identifiant"], choix.decision, numero,
                 reponse.brouillon is None)
    return reponse


# ---------------------------------------------------------------- 5. Documents

# Dernière indexation demandée. Une seule à la fois : elle occupe la carte graphique plusieurs minutes.
_indexation = {"statut": "aucune", "fichier": "", "message": ""}


@app.get("/documents", tags=["documents"])
def documents(personne: Connecte) -> list[Document]:
    """Documents indexés que la personne a le droit de lire."""
    niveaux, passages = niveaux_accessibles(personne["identifiant"]), {}
    try:
        for fichier, type_, nombre in statistiques():
            passages.setdefault(fichier, {})[type_] = nombre
    except Exception as erreur:
        journal.error("documents : %r", erreur)
        raise HTTPException(503, MESSAGE_PANNE) from None
    infos = {f: etiquettes(f) for f in passages}
    return [Document(fichier=f, passages=passages[f], **{c: i[c] for c in ("document", "famille", "version", "statut", "acces")})
            for f, i in infos.items() if i["acces"] in niveaux]


def _indexer(chemin, pages, decrire):
    def avancer(message):
        _indexation["message"] = message
    try:
        avancer("Texte et tableaux…")
        _, noeuds = indexer_pdf(chemin, pages)
        avancer("Images…")
        images = indexer_images(chemin, pages, afficher=avancer, decrire=decrire)
        _indexation.update(statut="terminée", message=f"{len(noeuds)} passages et {len(images)} images indexés.")
    except Exception as erreur:
        journal.error("indexation : %r", erreur)
        _indexation.update(statut="échec", message="Le document n'a pas pu être indexé.")


@app.post("/documents", tags=["documents"], status_code=202)
async def ajouter_document(
    taches: BackgroundTasks, personne: Connecte,
    pdf: Annotated[UploadFile, File()],
    pages: Annotated[str, Form(max_length=200, pattern=r"^[\d\s,-]*$")] = "",
    decrire: Annotated[bool, Form()] = True,
) -> dict:
    """Ajoute un PDF (techniciens et responsables). L'indexation continue en arrière-plan : voir GET /indexation.
    Le document est réservé à l'atelier : les lecteurs ne le voient pas."""
    if personne["role"] not in ROLES_APPROBATION:
        raise HTTPException(403, "Votre rôle ne permet pas d'ajouter un document.")
    nom = re.sub(r"[^\w-]+", "_", Path(pdf.filename or "").stem)[:80].strip("_")
    if not nom:
        raise HTTPException(422, "Nom de fichier invalide.")
    if nom.casefold() in {Path(f).stem.casefold() for f in catalogue()}:
        # Même nom = il remplacerait un document vérifié, et prendrait ses droits d'accès
        raise HTTPException(409, "Un document du catalogue porte déjà ce nom : renommez le fichier.")
    contenu = await pdf.read(TAILLE_PDF_MAX + 1)
    if len(contenu) > TAILLE_PDF_MAX:
        raise HTTPException(413, "PDF trop lourd (50 Mo maximum).")
    try:
        with pymupdf.open(stream=contenu, filetype="pdf") as document:
            nombre_pages = document.page_count
        if any(not 1 <= int(n) <= nombre_pages for n in re.findall(r"\d+", pages)):
            raise ValueError
        liste_pages = lire_pages(pages)
    except Exception:
        raise HTTPException(422, "PDF illisible, ou pages qui n'existent pas dans ce document.") from None

    if _indexation["statut"] == "en cours":
        raise HTTPException(409, "Une indexation est déjà en cours : attendez qu'elle se termine.")
    _indexation.update(statut="en cours", fichier=f"{nom}.pdf", message="")
    DOSSIER_UPLOADS.mkdir(parents=True, exist_ok=True)
    chemin = DOSSIER_UPLOADS / f"{nom}.pdf"
    chemin.write_bytes(contenu)
    taches.add_task(_indexer, chemin, liste_pages, decrire)
    journal.info("%s ajoute %s", personne["identifiant"], chemin.name)
    return _indexation


@app.get("/indexation", tags=["documents"])
def indexation(personne: Connecte) -> dict:
    """Avancement de la dernière indexation."""
    if personne["role"] not in ROLES_APPROBATION:
        raise HTTPException(403, "Votre rôle ne permet pas d'ajouter un document.")
    return _indexation


# ---------------------------------------------------------------- 6. État des services

@app.get("/sante", tags=["session"])
async def sante() -> dict[str, bool]:
    """Quels services répondent ? Sans connexion, pour diagnostiquer une panne."""
    async def repond(adresse):
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                return (await client.get(adresse)).status_code < 500
        except httpx.HTTPError:
            return False

    def postgresql():
        try:
            comptes.connexion_sql().close()
            return True
        except psycopg.OperationalError:
            return False

    etats = await asyncio.gather(repond(QDRANT_URL), repond(OLLAMA_URL), repond(MCP_URL), asyncio.to_thread(postgresql))
    return dict(zip(("qdrant", "ollama", "mcp", "postgresql"), etats))


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO, force=True, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for nom in ("httpx", "mcp"):
        logging.getLogger(nom).setLevel(logging.WARNING)
    uvicorn.run(app, host=API_HOTE, port=API_PORT)
