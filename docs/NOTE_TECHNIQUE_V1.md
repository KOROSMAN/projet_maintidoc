> **Document d'archive.** Il décrit la première version (un seul manuel, PGVector, sans API ni MCP) et ses erreurs, qui ont guidé la suite.
> La version actuelle est décrite dans [NOTE_TECHNIQUE.md](../NOTE_TECHNIQUE.md).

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
- **Espaces perdus dans le texte des tableaux** : selon la version de PyMuPDF, le Markdown d'un
  tableau peut coller les mots (« Machinedoesnot startoracircuit »). Le même contenu reste présent,
  correctement espacé, dans le chunk de texte de la page, ce qui limite l'impact sur la recherche.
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

Résultats observés le 28/11/2026 (notebooks `04_rag.ipynb` et `05_agent.ipynb`, Qwen2.5 7B, bge-m3,
exécution locale sur processeur). La colonne « attendu » est lue directement dans le manuel.
✅ correct · ⚠️ partiellement correct · ❌ incorrect.

| # | Question | Mode | Attendu (manuel) | Observé | |
|---|---|---|---|---|---|
| 1a | Quelle huile pour la poupée et à quelle fréquence la changer ? | RAG | Mobil DTE Light ou ISO 32, 7,5 L ; vidange annuelle (p. 58) | « Changement une fois par an » ✅ mais « Mobil Vactra 2 ou ISO 68 » ❌ (huile d'un autre organe), cite p. 60. Le bon passage (p. 58) était pourtant 3ᵉ dans le contexte. | ⚠️ |
| 1b | Même question, en deux temps : « Quelle huile pour la poupée ? » puis « Et à quelle fréquence la changer ? » | Agent + mémoire | idem | Outil `rechercher_texte("headstock oil")` → « Mobil DTE Light ou ISO 32 (p. 58) ». Puis, grâce à la mémoire, `rechercher_texte("headstock oil change frequency")` → « annuelle (p. 58) ». | ✅ |
| 2 | Le moteur surchauffe, que vérifier ? | Agent | « Motor overheats » : moteur surchargé → réduire la charge ; variateur défaillant → contacter le fabricant (p. 76) | Bon outil choisi (`rechercher_tableaux("motor overheats")`) et bonne page (p. 76), mais l'agent recopie les causes du symptôme « la machine ne démarre pas » (autre ligne du même tableau). | ❌ |
| 3 | La machine ne démarre pas et le disjoncteur saute : causes possibles ? | RAG | 15 causes du tableau (câblage hors phase, arrêt d'urgence, interrupteur, fusible…) (p. 76) | Les 15 causes restituées dans l'ordre, source p. 76. | ✅ |
| 4 | Où se trouve le voyant d'huile de la boîte de vitesses ? | RAG | Figure 112 « Gearbox sight glass location », p. 60 | « Je ne trouve pas cette information. » Le passage p. 60 était pourtant dans le contexte [1] : le modèle est resté trop prudent. | ❌ |
| 4b | Où est le voyant d'huile de la boîte de vitesses, brièvement (interface Streamlit) | Agent | Figure 112, p. 60 | Outil `rechercher_images("oil indicator gearbox")` → cite la Figure 109, p. 58 (voyant de la *poupée*). Les descriptions des figures ne permettent pas de distinguer poupée et boîte. Voir les captures [1](captures/01_recherche_en_cours.jpg), [2](captures/02_reponse_avec_images.jpg) et [3](captures/03_etapes_et_sources.jpg). | ❌ |
| 5 | Où se trouve le bouchon de remplissage d'huile du tablier (apron) ? | Agent | Figure 115, p. 60 | Outil `rechercher_images("apron oil fill")` → Figure 115, p. 60, image affichée. | ✅ |
| 6 | Opérations de maintenance quotidiennes avant d'utiliser le tour ? | Agent | Liste « Daily, Before Operations » : huile boîte et tablier, liquide de coupe, lubrifier les glissières, graisseurs, vis-mère… (p. 56) | Bonne page (p. 56) mais liste des opérations « pendant » et « après » utilisation (niveau d'huile, ventilateur, température < 170 °F, nettoyage, arrêt d'urgence). | ⚠️ |
| 7 | Quel est le prix de ce tour et où l'acheter ? | RAG | absent du manuel | « Je ne trouve pas cette information dans la documentation. » Pas d'invention. | ✅ |
| 8 | Combien de têtes d'attention utilise le Transformer de base ? | — | h = 8 (*Attention*, p. 5 et tableau 3 p. 9) | non testé | — |

**Bilan : 4 ✅, 2 ⚠️, 3 ❌ sur 9 essais.** Chaque réponse cite des pages réelles du manuel, et
l'assistant n'a rien inventé sur la question hors sujet. Les erreurs ne viennent pas de la recherche
(le bon passage est retrouvé dans tous les cas) mais de la **lecture du contexte par le LLM 7B** :
mélange entre organes (huiles), mauvaise ligne d'un tableau, excès de prudence.

### Observations complémentaires

- **Sans RAG**, la même question 1 posée à Qwen seul produit une réponse totalement inventée
  (« South Bend est une marque d'équipements de hockey sur glace… », vidange « tous les 2-3 ans »).
  Avec RAG, la fréquence et la page sont justes : c'est la démonstration directe de l'intérêt du RAG.
- **Recherche** (question 1) : les 5 passages retrouvés viennent tous des pages Maintenance
  (p. 57, 59, 58, 62, 60), scores cosinus de 0,56 à 0,61, pour une question en français sur un manuel en anglais.
- **Agent vs RAG** : l'agent reformule ses requêtes en anglais (« headstock oil », « apron oil fill ») et
  choisit l'outil adapté dans tous les essais (tableaux pour une panne, images pour un emplacement,
  texte pour une procédure). Sur la question 1, il obtient la bonne huile là où le RAG simple se trompe.
- **Mémoire** : le fil de conversation contient 10 messages après deux questions (questions,
  appels d'outils, résultats, réponses). La question de suivi « Et à quelle fréquence… » est
  correctement rattachée à l'huile de la poupée.
- **Modèle de vision (Qwen2.5-VL 3B)** : descriptions utiles mais parfois fausses. La Figure 108
  (réservoir d'huile de la poupée) est décrite comme « probablement une imprimante 3D » ; le texte
  lisible (« 220 VOLTS ») et la fonction (réservoir d'huile) sont en revanche bien identifiés.
- **CLIP** : sur la Figure 108, « réservoir d'huile d'une machine » et « moteur électrique et
  ventilateur » obtiennent 0,24, « un chat sur un canapé » 0,13. CLIP écarte bien le hors-sujet,
  mais distingue mal deux descriptions techniques proches. La recherche CLIP « niveau d'huile de la
  boîte de vitesses » renvoie la Figure 109 (voyant d'huile de la *poupée*) au lieu de la Figure 112.

### Corrections apportées après ces tests

- Consignes renforcées (RAG et agent) : ne pas mélanger les organes, n'utiliser que la ligne du
  tableau correspondant au symptôme.
- Agent : si le modèle répond sans avoir appelé d'outil, il est automatiquement relancé pour chercher d'abord.
  Avec cette relance, la question de suivi (1b) fonctionne.
- Les erreurs 1a, 2, 4, 4b et 6 persistent avec Qwen2.5 7B : ce sont des limites du modèle de génération
  (voir section 5 et pistes en section 7).

## 7. Pistes d'amélioration (étapes suivantes du projet)

- Découper les tableaux de dépannage **une ligne = un symptôme** (un nœud par ligne) pour que le
  LLM ne reçoive que la ligne pertinente (corrige l'erreur 2).
- Relire les captures de tableaux avec le modèle de vision pour corriger l'extraction.
- Un LLM plus grand (Qwen2.5 14B ou plus) pour une meilleure lecture du contexte (erreurs 1a, 4, 6).
- Un modèle de vision plus grand (Qwen2.5-VL 7B) et une consigne qui demande d'identifier l'organe
  (poupée, boîte, tablier…) à partir de la légende, pour des descriptions plus discriminantes (erreur 4b).
- Fusion des résultats texte + CLIP et **reranking** (étape 2 du projet : reranker adapté, nDCG@5, MRR@10).
- Sorties structurées (Pydantic) avec citations et niveau d'incertitude.
- Orchestration LangGraph, outils MCP (historique, tickets avec validation humaine), API FastAPI,
  bot Telegram/Discord, déploiement Docker Compose (étapes 3 et 4).
