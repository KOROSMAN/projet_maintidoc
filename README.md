# MaintiDoc — Partie I : RAG multimodal agentique

Assistant de question-réponse sur des documents PDF contenant du texte, des images et des tableaux.
Le système indexe le contenu de façon multimodale et répond avec un LLM open source local,
en citant les pages du document.

## Documents

- **Principal :** manuel du tour *South Bend 14" & 16" EVS Toolroom Lathe*
  (pages Maintenance 56-66 et Dépannage 76-78).
  Il n'est pas versionné (droits du constructeur) : le télécharger depuis
  https://web.mae.ufl.edu/designlab/TA/Manuals/SouthBend%20Lathe%20Manual.pdf
  et l'enregistrer sous `data/southbend_lathe_manual.pdf`.
- **Secondaire :** `data/attention_is_all_you_need.pdf` (article recommandé par l'énoncé).

## Organisation

- Modules Python (`config.py`, `extraction.py`, …) : le code réutilisable.
- `notebooks/` : un notebook par étape, qui appelle les modules et montre les résultats.

## Architecture

```
Indexation :  PDF → LlamaIndex/PyMuPDF ─┬─ Texte ────────────► embeddings bge-m3 ─┐
                                        ├─ Tableaux ─────────► embeddings bge-m3 ─┼─► PGVector
                                        └─ Images ─┬─ CLIP ──► embeddings image ──┤
                                                   └─ Qwen-VL ► descriptions ─────┘

Question :    Streamlit → Agent LangChain → outils de recherche (PGVector) → Qwen (Ollama) → réponse sourcée
```

## Pile technique

| Rôle | Outil |
|---|---|
| Extraction PDF | LlamaIndex (`PyMuPDFReader`) + PyMuPDF |
| Embeddings texte | `bge-m3` (open source, multilingue) via Ollama |
| Embeddings image | CLIP (`clip-ViT-B-32`, sentence-transformers) |
| Description d'images | `qwen2.5vl:3b` via Ollama |
| Base vectorielle | PostgreSQL + pgvector |
| LLM | `qwen2.5:7b` via Ollama |
| Agent | LangChain |
| Interface | Streamlit |

## Installation

Prérequis : Python 3.11, Docker Desktop, Ollama.

```powershell
docker run -d --name maintidoc-db -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=maintidoc -p 5432:5432 pgvector/pgvector:pg16
ollama pull qwen2.5:7b
ollama pull bge-m3
ollama pull qwen2.5vl:3b
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Avancement

- [x] Étape 0 — Environnement (`check_env.py`)
- [x] Extraction du texte, des images et des tableaux (`extraction.py`, `notebooks/01_extraction.ipynb`)
- [x] Indexation dans PGVector (`indexation.py`, `notebooks/02_indexation.ipynb`)
- [ ] Images : CLIP + descriptions
- [ ] Pipeline RAG avec Qwen
- [ ] Agent LangChain
- [ ] Interface Streamlit
