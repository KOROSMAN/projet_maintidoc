"""Paramètres du projet, réunis à un seul endroit.

Chaque valeur peut être remplacée par une variable d'environnement
(par exemple dans un fichier .env), sans toucher au code.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# --- Dossiers ---
# Chemins calculés à partir de l'emplacement de ce fichier : ils restent justes
# que le code soit lancé depuis la racine du projet ou depuis notebooks/.
RACINE = Path(__file__).resolve().parent
load_dotenv(RACINE / ".env")          # une variable déjà définie dans le terminal garde la priorité
DOSSIER_DATA = Path(os.getenv("DOSSIER_DATA", RACINE / "data"))
# Document principal : manuel du tour South Bend EVS (144 pages).
# On n'indexe que les pages utiles à un technicien : Maintenance (56-66)
# et Dépannage (76-78). Numéros = pages du fichier PDF.
PDF_PAR_DEFAUT = DOSSIER_DATA / "southbend_lathe_manual.pdf"
PAGES_PAR_DEFAUT = list(range(56, 67)) + list(range(76, 79))
PDF_ARTICLE = DOSSIER_DATA / "attention_is_all_you_need.pdf"   # 2e document de test
DOSSIER_CORPUS = DOSSIER_DATA / "corpus"                       # les autres PDF du corpus (corpus.py les télécharge)
CATALOGUE = DOSSIER_DATA / "corpus.csv"                        # titre, version, droits d'accès... de chaque document
LEXIQUE = DOSSIER_DATA / "lexique.csv"                       # termes d'atelier français -> anglais
PARC_MACHINES = DOSSIER_DATA / "parc_machines.csv"             # machines fictives
INTERVENTIONS = DOSSIER_DATA / "interventions.csv"             # leurs interventions passées
UTILISATEURS = DOSSIER_DATA / "utilisateurs.csv"               # utilisateurs fictifs et leurs rôles

# --- Base vectorielle Qdrant (conteneur Docker maintidoc-qdrant) ---
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")      # pas "localhost" : 2 s de plus par requête sous Windows
COLLECTION_TEXTE = os.getenv("COLLECTION_TEXTE", "maintidoc")      # texte, tableaux et descriptions d'images
COLLECTION_CLIP = os.getenv("COLLECTION_CLIP", "maintidoc_clip")   # vecteurs CLIP des images

# --- Base PostgreSQL (conteneur Docker maintidoc-db) : les tickets ---
PG_HOTE = os.getenv("PG_HOTE", "127.0.0.1")
PG_PORT = int(os.getenv("PG_PORT", "5432"))
PG_UTILISATEUR = os.getenv("PG_UTILISATEUR", "postgres")
PG_MOT_DE_PASSE = os.getenv("PG_MOT_DE_PASSE", "postgres")
PG_BASE = os.getenv("PG_BASE", "maintidoc")

# --- Modèles servis par Ollama ---
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")    # même raison
MODELE_LLM = os.getenv("MODELE_LLM", "qwen2.5:7b")          # génère les réponses
MODELE_EMBEDDING = os.getenv("MODELE_EMBEDDING", "bge-m3")  # vecteurs du texte
DIMENSION_EMBEDDING = 1024                                   # taille des vecteurs bge-m3
MODELE_VISION = os.getenv("MODELE_VISION", "qwen2.5vl:3b")   # décrit les images
MODELE_EXEMPLES = os.getenv("MODELE_EXEMPLES", "qwen3.5:9b")   # écrit et relit les exemples du reranker (jeu_reranker.py)

# --- Serveur MCP (mcp_server.py) ---
MCP_HOTE = os.getenv("MCP_HOTE", "127.0.0.1")                # accessible depuis ce PC seulement
MCP_PORT = int(os.getenv("MCP_PORT", "24001"))
MCP_URL = os.getenv("MCP_URL", f"http://127.0.0.1:{MCP_PORT}/mcp")   # adresse utilisée par les clients

# --- API FastAPI (api.py) et comptes (comptes.py) ---
API_HOTE = os.getenv("API_HOTE", "127.0.0.1")                # accessible depuis ce PC seulement
API_PORT = int(os.getenv("API_PORT", "8000"))
API_URL = os.getenv("API_URL", f"http://127.0.0.1:{API_PORT}")       # adresse utilisée par Streamlit (et le bot)
TABLE_COMPTES = os.getenv("TABLE_COMPTES", "comptes")
TABLE_SESSIONS = os.getenv("TABLE_SESSIONS", "sessions")
TABLE_LIAISONS = os.getenv("TABLE_LIAISONS", "liaisons")      # compte Discord -> personne
DUREE_SESSION = 8 * 3600                                     # une journée de travail, en secondes
QUESTIONS_PAR_MINUTE = int(os.getenv("QUESTIONS_PAR_MINUTE", "10"))  # par personne
ECHECS_CONNEXION = 5                                         # mots de passe faux acceptés en 5 minutes
DOSSIER_UPLOADS = DOSSIER_DATA / "uploads"                   # PDF ajoutés depuis l'interface
DOSSIER_PHOTOS = DOSSIER_UPLOADS / "photos"                  # photos jointes, effacées après la réponse
TAILLE_PHOTO_MAX = 10 * 1024 * 1024
TAILLE_PDF_MAX = 50 * 1024 * 1024

# --- Bot Discord (bot_discord.py) ---
JETON_DISCORD = os.getenv("JETON_DISCORD", "")               # à définir dans .env, jamais dans le code
SECRET_BOT = os.getenv("SECRET_BOT", "")                     # prouve à l'API que la demande vient bien du bot
DUREE_CODE = 600                                             # validité du code qui relie un compte Discord, en secondes

# --- CLIP (images et texte dans le même espace vectoriel) ---
MODELE_CLIP = os.getenv("MODELE_CLIP", "clip-ViT-B-32")                  # encode les images
MODELE_CLIP_TEXTE = os.getenv("MODELE_CLIP_TEXTE",
                              "sentence-transformers/clip-ViT-B-32-multilingual-v1")  # encode les questions (multilingue)
DIMENSION_CLIP = 512

# --- Recherche (recherche.py, reranker.py) ---
CANDIDATS_TEXTE = 16                                         # textes et tableaux relus par le reranker
CANDIDATS_FIGURES = 5                                        # figures, pour chacune des deux recherches (sens, CLIP)
MODELE_RERANKER_INITIAL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DOSSIER_MODELES = RACINE / "modeles"
RERANKER_ADAPTE = "reranker-maintidoc-v1"                    # créé par adaptation_reranker.py, trop lourd pour Git
_adapte = DOSSIER_MODELES / RERANKER_ADAPTE
# Le reranker adapté s'il est installé, sinon le modèle initial
MODELE_RERANKER = os.getenv("MODELE_RERANKER") or (str(_adapte) if (_adapte / "model.safetensors").exists() else MODELE_RERANKER_INITIAL)

# Meilleur score du reranker en dessous : réponse incertaine. Le modèle adapté note plus sévèrement (réglé sur la validation, notebook 13)
SEUIL_PERTINENCE = 0.1 if MODELE_RERANKER == str(_adapte) else 0.3
# Photo : écart de ressemblance CLIP entre la 1re et la 2e figure. Mesuré sur 60 photos simulées : au-delà de 0,05, la figure
# était toujours la bonne. Le score seul ne sépare pas une pièce connue d'une pièce étrangère.
ECART_PHOTO = 0.05

# --- Tickets de maintenance (tickets.py, approbation.py) ---
TABLE_TICKETS = os.getenv("TABLE_TICKETS", "tickets")
SECRET_APPROBATION = os.getenv("SECRET_APPROBATION", "")     # à définir dans .env, jamais dans le code
DUREE_APPROBATION = 300                                      # validité d'un jeton, en secondes
DUREE_IDENTITE = 300                                         # validité de l'identité transmise au serveur MCP

# --- Découpage du texte ---
TAILLE_CHUNK = 512     # en tokens
CHEVAUCHEMENT = 64     # tokens répétés entre deux chunks voisins
