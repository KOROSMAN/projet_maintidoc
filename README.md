# MaintiDoc — Partie I : RAG multimodal agentique

Assistant de question-réponse sur des documents PDF techniques (texte, images, tableaux).
Le contenu est indexé de façon multimodale dans PGVector ; un agent LangChain s'appuyant sur un
LLM open source local (Qwen via Ollama) répond en **citant le fichier et la page**.

➡️ Détails des choix, limites et exemples : [NOTE_TECHNIQUE.md](NOTE_TECHNIQUE.md)

## Architecture

```
Indexation :  PDF → LlamaIndex/PyMuPDF ─┬─ Texte ──────────────► bge-m3 ─┐
                                        ├─ Tableaux ───────────► bge-m3 ─┼─► PGVector (data_maintidoc)
                                        └─ Images ─┬─ Qwen2.5-VL ► bge-m3 ┘
                                                   └─ CLIP ───────────────► PGVector (data_maintidoc_clip)

Question :    Streamlit → Agent LangChain (Qwen2.5) → outils texte / tableaux / images → réponse sourcée
```

## Démonstration

Interface Streamlit (`streamlit run app.py`), manuel South Bend indexé, mode **Agent LangChain**.
Question : *« Où est le voyant d'huile de la boîte de vitesses, brièvement »*.

**1. La question est envoyée à l'agent** (à gauche : documents indexés et réglages)

![Recherche en cours](docs/captures/01_recherche_en_cours.jpg)

**2. Réponse avec les figures retrouvées dans le manuel**

![Réponse avec images](docs/captures/02_reponse_avec_images.jpg)

**3. Étapes de l'agent et sources**
L'agent a choisi seul l'outil `rechercher_images` et reformulé la requête en anglais
(`"oil indicator gearbox"`). Les sources mêlent la recherche par **descriptions** (Qwen2.5-VL + bge-m3)
et la recherche **CLIP**, avec fichier, page et score.

![Étapes et sources](docs/captures/03_etapes_et_sources.jpg)

> **Limite observée sur cet exemple :** la réponse cite la Figure 109 (voyant d'huile de la
> *poupée*, p. 58) au lieu de la Figure 112 (voyant de la *boîte de vitesses*, p. 60).
> Les descriptions générées par le petit modèle de vision ne distinguent pas ces organes
> (« probablement une imprimante 3D »), et CLIP non plus. Analyse et autres exemples :
> [NOTE_TECHNIQUE.md](NOTE_TECHNIQUE.md#6-exemples-de-questions--réponses).

## Pile technique

| Rôle | Outil |
|---|---|
| Extraction PDF | LlamaIndex (`PyMuPDFReader`) + PyMuPDF |
| Embeddings texte | `bge-m3` (open source, multilingue) via Ollama |
| Description d'images | `qwen2.5vl:3b` via Ollama |
| Embeddings image | CLIP ViT-B/32 (+ encodeur texte multilingue), sentence-transformers |
| Base vectorielle | PostgreSQL + pgvector (HNSW, cosinus) |
| LLM | `qwen2.5:7b` via Ollama |
| Agent | LangChain (`create_agent`, mémoire de conversation) |
| Interface | Streamlit |

## Documents

- **Principal :** manuel du tour *South Bend 14" & 16" EVS Toolroom Lathe*
  (pages Maintenance 56-66 et Dépannage 76-78).
  Il n'est pas versionné (droits du constructeur) : le télécharger depuis
  https://web.mae.ufl.edu/designlab/TA/Manuals/SouthBend%20Lathe%20Manual.pdf
  et l'enregistrer sous `data/southbend_lathe_manual.pdf`.
- **Secondaire :** `data/attention_is_all_you_need.pdf` (article recommandé par l'énoncé).

## Installation (Windows / PowerShell)

Prérequis : Python 3.11, Docker Desktop, Ollama.

```powershell
docker compose up -d                 # PostgreSQL + pgvector
ollama pull qwen2.5:7b
ollama pull bge-m3
ollama pull qwen2.5vl:3b
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python check_env.py                  # vérifie la base et Ollama
```

## Utilisation

**Notebooks** (dans l'ordre, chacun montre une étape avec ses résultats) :

| Notebook | Étape | Module |
|---|---|---|
| `01_extraction.ipynb` | texte, images, tableaux | `extraction.py` |
| `02_indexation.ipynb` | chunks, embeddings, PGVector | `indexation.py` |
| `03_images.ipynb` | descriptions + CLIP | `images.py` |
| `04_rag.ipynb` | RAG avec citations | `rag.py` |
| `05_agent.ipynb` | agent LangChain | `agent.py` |

**En ligne de commande :**
```powershell
python indexation.py     # indexe le texte et les tableaux
python images.py         # indexe les images (descriptions + CLIP)
python agent.py          # question de test à l'agent
```

**Interface :**
```powershell
streamlit run app.py
```

## Structure

```
maintidoc/
├── config.py           paramètres
├── extraction.py       PDF → texte / images / tableaux
├── indexation.py       chunks → embeddings → PGVector
├── images.py           descriptions (vision) + CLIP
├── rag.py              pipeline RAG
├── agent.py            agent LangChain
├── app.py              interface Streamlit
├── check_env.py        vérification de l'environnement
├── notebooks/          démonstration étape par étape
├── data/               PDF (et fichiers générés, non versionnés)
├── docs/captures/      captures d'écran de la démonstration
├── docker-compose.yml  base PostgreSQL + pgvector
├── NOTE_TECHNIQUE.md   choix, limites, exemples
└── requirements.txt
```

## Avancement

- [x] Environnement (`check_env.py`, `docker-compose.yml`)
- [x] Extraction du texte, des images et des tableaux
- [x] Indexation dans PGVector
- [x] Images : descriptions Qwen2.5-VL + CLIP
- [x] Pipeline RAG avec Qwen
- [x] Agent LangChain
- [x] Interface Streamlit
- [x] Note technique
