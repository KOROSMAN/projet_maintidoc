# MaintiDoc — Assistant documentaire de maintenance

MaintiDoc aide les techniciens d'un atelier. On lui pose une question ou on lui envoie une photo ; il répond à partir de la
documentation, **en citant le document et la page**. Il consulte aussi l'historique des machines et prépare des tickets, qui ne
sont créés qu'**après l'accord d'une personne autorisée**.

Tout fonctionne en local, avec des modèles à poids ouverts. MaintiDoc ne pilote aucune machine et ne remplace pas un technicien habilité.

```
 Streamlit ──┐                                                     ┌─► Qdrant (texte, tableaux, figures)
             ├─► API FastAPI ─► orchestrateur ─► serveur MCP ──────┼─► registre des machines
 Discord ────┘   sessions,       LangGraph        5 outils         └─► PostgreSQL (tickets)
                 droits          3 agents                │
                                                         └─► Ollama : Qwen2.5 7B, bge-m3, Qwen2.5-VL
```

| Document | Contenu |
|---|---|
| [docs/GUIDE_UTILISATEUR.md](docs/GUIDE_UTILISATEUR.md) | utiliser l'application web et le bot Discord |
| [NOTE_TECHNIQUE.md](NOTE_TECHNIQUE.md) | architecture, choix, sécurité, limites |
| [docs/RAPPORT_EVALUATION.md](docs/RAPPORT_EVALUATION.md) | 150 scénarios : qualité, sécurité, latence, ressources |
| [docs/SOUTENANCE.md](docs/SOUTENANCE.md) | déroulé de la démonstration |
| [notebooks/](notebooks/) | le projet étape par étape, avec les résultats |

## Installation

**Il faut :** Docker Desktop, [Ollama](https://ollama.com), environ 20 Go de disque et 16 Go de mémoire. Testé sous Windows 11 avec une carte
NVIDIA de 8 Go.

**1. Les modèles**
```powershell
ollama pull qwen2.5:7b
ollama pull bge-m3
ollama pull qwen2.5vl:3b
```

**2. Les secrets.** Copier `.env.example` en `.env`, puis remplir `SECRET_APPROBATION` et `SECRET_BOT` avec deux valeurs **différentes** :
```powershell
docker run --rm python:3.14-slim python -c "import secrets; print(secrets.token_hex(32))"
```
`JETON_DISCORD` est facultatif : sans lui, tout marche sauf le bot.

**3. L'application**
```powershell
docker compose up -d --build
```

**4. Les comptes.** Choisir un mot de passe pour Sam (technicien), Alex (responsable) et Léa (lecteur) :
```powershell
docker compose exec api python comptes.py
```

**5. Le corpus**, la première fois seulement. Le manuel South Bend n'est pas redistribuable : le télécharger
[ici](https://web.mae.ufl.edu/designlab/TA/Manuals/SouthBend%20Lathe%20Manual.pdf) et l'enregistrer sous `data/southbend_lathe_manual.pdf`. Puis :
```powershell
docker compose exec api python corpus.py telecharger
docker compose exec api python corpus.py indexer
docker compose exec api python corpus.py figures
```
La description des figures est longue (plusieurs heures sans carte graphique).

**6. Le reranker adapté** (470 Mo) n'est pas dans Git : copier ses fichiers dans `modeles/reranker-maintidoc-v1/`, ou le recréer avec
`python adaptation_reranker.py entrainer`. Sans lui, MaintiDoc utilise le modèle initial.

**Le bot Discord :** créer une application sur https://discord.com/developers/applications, copier le jeton de la page **Bot** dans `.env`, ajouter le
bot à un serveur depuis la page **Installation** (scopes `bot` et `applications.commands`), puis relancer `docker compose up -d`.

## Utilisation

| Adresse | |
|---|---|
| http://127.0.0.1:8501 | application web |
| http://127.0.0.1:8000/docs | documentation de l'API |
| http://127.0.0.1:6333/dashboard | contenu de Qdrant |

```powershell
docker compose up -d      # démarrer
docker compose ps         # état des services
docker compose logs -f    # journaux
docker compose stop       # arrêter (les données sont gardées)
```

Sauvegarder les comptes et les tickets :
```powershell
docker compose exec db pg_dump -U postgres -f /tmp/sauvegarde.sql maintidoc
docker compose cp db:/tmp/sauvegarde.sql sauvegarde.sql
```

## Développement et tests

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt -c versions.txt
python check_env.py           # services, modèles et consignes : rien n'a changé depuis les derniers tests ?
pytest                        # 88 tests : approbation, accès, injection, sessions, bot (30 s, sans LLM)
python evaluation.py lancer   # 150 scénarios sur l'application réelle
python evaluation.py rapport
```

Pour modifier le code, on peut lancer seulement les bases dans Docker (`docker compose up -d db qdrant`), puis les programmes dans quatre
terminaux : `python mcp_server.py`, `python api.py`, `streamlit run app.py`, `python bot_discord.py`.

**Ce qui est versionné :** paquets Python (`versions.txt`), images Docker, modèles et consignes (`modeles/versions.json`), exemples et fiche du
reranker adapté, catalogue du corpus avec l'empreinte de chaque PDF.

## Livrables

| Réf. | Livrable | Où |
|---|---|---|
| L1.1 | Cadrage et architecture | [NOTE_TECHNIQUE.md](NOTE_TECHNIQUE.md) |
| L1.2 | Ingestion documentaire | `corpus.py`, `extraction.py`, notebooks 01 et 10 |
| L1.3 | Index Qdrant et métadonnées | `indexation.py`, notebooks 02 et 10 |
| L1.4 | API et chaîne RAG | `api.py`, `rag.py`, notebooks 04 et 11 |
| L1.5 | Interface Streamlit | `app.py` |
| L1.6 | Tests documentaires et d'accès | notebook 10, `data/tests_documentaires.csv` |
| L2.1 | Analyse d'images avec un VLM | `images.py`, notebook 03 |
| L2.2 | RAG multimodal | `recherche.py`, `rag.py`, notebook 12 |
| L2.3 | Jeu de données d'adaptation | `data/reranker/exemples.jsonl` (904 exemples), `jeu_reranker.py` |
| L2.4 | Reranker adapté et versionné | `adaptation_reranker.py`, `modeles/reranker-maintidoc-v1/fiche.json` |
| L2.5 | Comparaison des métriques | notebook 13 |
| L2.6 | Application texte et photo | `app.py`, `bot_discord.py` |
| L3.1 | Workflow LangGraph | `orchestrateur.py`, notebooks 06 et 08 |
| L3.2 | Serveur MCP | `mcp_server.py` |
| L3.3 | Client MCP | `client_mcp.py`, notebook 07 |
| L3.4 | Brouillons de tickets | `orchestrateur.py`, notebook 09 |
| L3.5 | Validation humaine et contrôles d'accès | `approbation.py`, `tickets.py`, notebook 09 |
| L3.6 | Démonstration de bout en bout | notebooks 09 et 14 |
| L4.1 | Bot Discord | `bot_discord.py`, notebook 14 |
| L4.2 | Gestion des identités | `comptes.py`, `utilisateurs.py`, notebook 11 |
| L4.3 | Docker Compose et installation | `docker-compose.yml`, `Dockerfile`, ce fichier |
| L4.4 | Tests automatisés et sécurité | `tests/` |
| L4.5 | Évaluation et performances | [docs/RAPPORT_EVALUATION.md](docs/RAPPORT_EVALUATION.md), `evaluation.py` |
| L4.6 | Documentation | ce fichier, [guide](docs/GUIDE_UTILISATEUR.md), [note technique](NOTE_TECHNIQUE.md) |
| L4.7 | Soutenance | [docs/SOUTENANCE.md](docs/SOUTENANCE.md) |
