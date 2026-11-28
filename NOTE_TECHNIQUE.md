# Note technique — MaintiDoc, Partie I : RAG multimodal agentique

## 1. Objectif

Application de question-réponse sur des documents PDF techniques contenant du texte, des images
et des tableaux. Le contenu est indexé de façon multimodale dans PGVector ; les réponses sont
produites par un LLM open source local et **citent le fichier et la page** de chaque information.

**Document principal :** manuel du tour *South Bend 14" & 16" EVS Toolroom Lathe*,
pages Maintenance (56-66) et Dépannage (76-78) : 14 pages, 20 figures, 3 tableaux de dépannage.
**Document secondaire :** *Attention Is All You Need* (recommandé par l'énoncé), pour vérifier que
la chaîne fonctionne sur un autre PDF.

## 2. Architecture

```
INDEXATION
PDF ─► extraction.py (LlamaIndex PyMuPDFReader + PyMuPDF)
        ├─ texte (1 Document / page) ─► chunks 512 tokens ─► bge-m3 ─┐
        ├─ tableaux (Markdown + capture) ─► 1 nœud / tableau ─► bge-m3 ─┼─► PGVector  data_maintidoc (1024 d)
        └─ images ─┬─ Qwen2.5-VL ─► description ─────────────► bge-m3 ─┘
                   └─ CLIP ViT-B/32 ─► vecteur image ──────────────────────► PGVector  data_maintidoc_clip (512 d)

QUESTION
Streamlit ─► Agent LangChain (Qwen2.5 7B) ─► outils : rechercher_texte / rechercher_tableaux / rechercher_images
                                           ─► réponse sourcée (fichier, page) + images
```

| Fichier | Rôle |
|---|---|
| `config.py` | paramètres (modèles, base, tailles de chunks), surchargeables par variables d'environnement |
| `extraction.py` | texte, images (+ légendes), tableaux (+ captures) avec métadonnées `fichier`, `page`, `type` |
| `indexation.py` | découpage, embeddings, stockage et réindexation sans doublons dans PGVector |
| `images.py` | descriptions par modèle de vision (avec cache) + vecteurs CLIP + recherche d'images |
| `rag.py` | pipeline RAG fixe : recherche top-k, contexte numéroté, génération avec citations |
| `agent.py` | agent LangChain : 3 outils de recherche, consigne, mémoire de conversation |
| `app.py` | interface Streamlit |
| `notebooks/01…05` | démonstration pas à pas de chaque étape |

## 3. Choix des modèles et outils

| Rôle | Choix | Justification |
|---|---|---|
| Extraction | LlamaIndex `PyMuPDFReader` + PyMuPDF | local et gratuit ; un `Document` par page (numéro de page conservé pour les citations). LlamaParse écarté : service cloud payant, documents envoyés à l'extérieur. PyMuPDF utilisé directement pour les images et tableaux, que le reader LlamaIndex n'extrait pas. |
| Embeddings texte | **bge-m3** (BAAI, open source) via Ollama | multilingue : question en français sur un manuel en anglais ; 1024 dimensions ; contexte long (tableaux entiers). |
| Description d'images | **Qwen2.5-VL 3B** via Ollama | modèle de vision à poids ouverts, assez léger pour un PC sans GPU. Température 0, consigne « décris seulement ce qui est visible ». |
| Embeddings image | **CLIP ViT-B/32** + encodeur texte **multilingue** aligné (`clip-ViT-B-32-multilingual-v1`) | images et phrases dans le même espace : recherche d'image directement par une phrase, en français. |
| Base vectorielle | **PostgreSQL + pgvector** (index HNSW, distance cosinus) | vecteurs et métadonnées dans la même ligne SQL : filtres par `type` et par `fichier` dans la même requête. |
| LLM | **Qwen2.5 7B** via Ollama | poids ouverts, bon en français, supporte l'appel d'outils (*tool calling*), indispensable pour l'agent. Exécution locale : confidentialité des documents. |
| Agent | **LangChain** `create_agent` + `InMemorySaver` | le LLM choisit l'outil ; mémoire de conversation par fil (`thread_id`). |
| Interface | **Streamlit** | chargement de PDF, indexation, conversation, affichage des sources et images. |

**Paramètres principaux :** chunks de 512 tokens avec 64 de chevauchement ; tableaux non découpés
(un symptôme reste avec sa cause et sa solution) ; top-k = 5 (RAG), 2 à 4 par outil (agent) ;
température du LLM 0,1.

## 4. Points de conception

- **Métadonnées communes** (`fichier`, `page`, `type`) sur tout élément indexé : une seule logique
  de citation, et filtrage par type pour les outils de l'agent.
- **Deux représentations par image** : la description (précise, cherchable comme du texte) et le
  vecteur CLIP (fonctionne même sans description).
- **Deux versions par tableau** : le Markdown extrait (cherchable) et une capture image à 216 dpi
  (relisible par un modèle de vision si l'extraction texte est mauvaise).
- **Réindexation idempotente** : les lignes d'un fichier sont supprimées avant d'être réinsérées.
- **Cache des descriptions** (`data/cache/`) : le modèle de vision n'est appelé qu'une fois par image.
- **Garde-fous dans la consigne** : répondre seulement avec le contexte, citer les sources, dire
  « je ne trouve pas » plutôt qu'inventer, ne pas garantir de diagnostic, rappeler la sécurité.

## 5. Limites observées

- **Tableaux** : `find_tables` s'appuie sur les traits. Sur des tableaux sans traits verticaux
  (style académique, ex. tableau 2 d'*Attention*), des lignes sont fusionnées et des valeurs
  décalées, les exposants sont perdus (`10^20` → `1020`). Sur les tableaux de dépannage du manuel
  (encadrés), l'extraction est correcte : une ligne = un symptôme.
- **Schémas vectoriels** : seules les images bitmap sont extraites ; un schéma dessiné en traits
  ne l'est pas (solution possible : capture de la zone avec `get_pixmap`).
- **Légendes** : rattachées par position (même colonne, sous l'image) ; une figure composée de
  plusieurs images partage la même légende.
- **Modèle de vision 3B** : descriptions parfois vagues ou erronées sur des pièces très techniques ;
  la légende d'origine est toujours conservée à côté.
- **CLIP ViT-B/32** : entraîné sur des images grand public, moins discriminant sur des pièces
  mécaniques spécifiques.
- **Agent 7B** : peut mal choisir un outil ou répondre sans outil ; plus lent qu'un RAG simple
  (un passage dans le LLM par appel d'outil).
- **Performances** : sans GPU, la description des 20 images prend plusieurs minutes (une seule
  fois grâce au cache) ; une réponse de l'agent prend de quelques secondes à environ une minute.
- La qualité de la réponse dépend d'abord de la recherche : si le bon passage n'est pas dans le
  top-k, la réponse est incomplète. Les résultats ci-dessous sont des observations, pas des garanties.

## 6. Exemples de questions / réponses

La colonne « attendu » est lue directement dans le manuel (vérité terrain).
La colonne « observé » est à remplir avec les réponses obtenues dans `notebooks/04_rag.ipynb`,
`notebooks/05_agent.ipynb` ou l'interface Streamlit.

| # | Question | Attendu (manuel) | Outil attendu (agent) | Observé |
|---|---|---|---|---|
| 1 | Quelle huile pour la poupée et à quelle fréquence la changer ? | Mobil DTE Light ou ISO 32, 7,5 L, vérification quotidienne, vidange annuelle (p. 58) | texte | |
| 2 | Le moteur surchauffe, que vérifier ? | moteur surchargé → réduire la charge ; variateur défaillant → contacter le fabricant (p. 76) | tableaux | |
| 3 | La machine ne démarre pas et le disjoncteur saute : causes possibles ? | câblage hors phase, arrêt d'urgence enclenché, interrupteur, alimentation coupée, fusible… (p. 76) | tableaux | |
| 4 | Où se trouve le voyant d'huile de la boîte de vitesses ? | Figure 112, p. 60 | images | |
| 5 | Où se trouve le bouchon de remplissage du tablier (apron) ? | Figure 115, p. 60 | images | |
| 6 | Opérations de maintenance quotidiennes avant utilisation ? | huile boîte et tablier, liquide de coupe, lubrifier glissières, graisseurs, vis-mère… (p. 56) | texte | |
| 7 | Quel est le prix de ce tour ? | absent du manuel → doit répondre « je ne trouve pas » | — | |
| 8 | Combien de têtes d'attention utilise le Transformer de base ? | h = 8 (*Attention*, p. 5 et tableau 3 p. 9) | texte / tableaux | |

## 7. Pistes d'amélioration (étapes suivantes du projet)

- Relire les captures de tableaux avec le modèle de vision pour corriger l'extraction.
- Fusion des résultats texte + CLIP et **reranking** (étape 2 du projet : reranker adapté, nDCG@5, MRR@10).
- Sorties structurées (Pydantic) avec citations et niveau d'incertitude.
- Orchestration LangGraph, outils MCP (historique, tickets avec validation humaine), API FastAPI,
  bot Telegram/Discord, déploiement Docker Compose (étapes 3 et 4).
