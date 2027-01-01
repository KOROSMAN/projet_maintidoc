# Note technique — MaintiDoc

Version 4. La première version et ses erreurs sont gardées dans [docs/NOTE_TECHNIQUE_V1.md](docs/NOTE_TECHNIQUE_V1.md).

## 1. Cadrage

**Besoin.** Un technicien perd du temps à chercher dans des manuels longs, souvent en anglais, et l'historique des machines est ailleurs.

**Réponse.** Un assistant qui répond à partir de la documentation, montre ses sources, consulte l'historique et prépare des tickets.

**Ce qu'il ne fait pas.** Il ne pilote aucune machine, ne garantit aucun diagnostic et ne crée aucun ticket sans accord humain.

**Contraintes.** Modèles à poids ouverts, exécution locale, PC portable (16 Go de mémoire, carte graphique de 8 Go).

**Corpus.** 37 documents, tours et compresseurs d'air : manuels, cours, règlements, fiches. 27 généraux, 5 d'atelier, 5 réservés aux responsables ;
3 sont des versions remplacées, ignorées par défaut. Les machines, interventions et utilisateurs sont fictifs.

## 2. Architecture

```
 Streamlit ──┐              ┌────────────── LangGraph ──────────────┐
             ├─► FastAPI ─► │ orchestrateur ─► agent documentaire ──┼─► serveur MCP ─► Qdrant, Ollama
 Discord ────┘   session    │              ├─► agent historique ────┼─►      │       ─► registre (CSV)
                 rôle       │              └─► agent tickets        │        │
                 limites    │                    │ brouillon        │        │
                            │              ⏸ validation humaine ────┼─► create_ticket ─► PostgreSQL
                            └───────────────────────────────────────┘    (jeton signé)
```

| Service Docker | Rôle | Secrets reçus |
|---|---|---|
| `web` | Streamlit, simple client de l'API | aucun |
| `bot` | Discord, simple client de l'API | jeton Discord, secret du bot |
| `api` | sessions, droits, limites, graphe LangGraph | signature, secret du bot, base |
| `mcp` | 5 outils : 2 pour la documentation, 2 pour l'atelier, `create_ticket` | signature, base |
| `qdrant`, `db` | vecteurs ; comptes, sessions et tickets | |
| `mlflow` | suivi des modèles ; l'application n'en dépend pas | aucun |

Ollama reste hors de Docker pour utiliser directement la carte graphique. Tous les ports n'écoutent que sur le PC.

## 3. Répondre à une question

```
question ─┬─► texte et tableaux        (bge-m3) ─┐
          ├─► descriptions des figures (bge-m3) ─┼─► fusion par rangs ─► reranker ─► 6 passages ─► Qwen rédige ─► contrôles
          └─► figures                  (CLIP)   ─┘
```

1. **Filtre.** Qdrant écarte les documents interdits, les anciennes versions et les manuels d'autres machines **avant** la recherche.
2. **Lexique.** Le mot anglais est ajouté au terme d'atelier : « poupée (headstock) ».
3. **Fusion et reranker.** Les scores des trois recherches ne se comparent pas : on fusionne les rangs, puis un petit modèle relit les passages.
4. **Rédaction.** Qwen2.5 7B répond en citant les numéros des passages, puis remplit un formulaire Pydantic : passages utiles, information
   manquante, incertitude.
5. **Contrôles par le code.** Une citation inexistante est retirée. Une valeur absente des passages cités rend l'incertitude forte. Une réponse
   sans aucune citation est remplacée par « Je ne trouve pas cette information ».

**Photo.** CLIP cherche les figures ressemblantes. Si la première se détache nettement, la pièce est proposée « à confirmer » ; sinon,
MaintiDoc demande laquelle.

## 4. Choix techniques

| Rôle | Choix | Raison |
|---|---|---|
| Rédaction | Qwen2.5 7B | tient dans 8 Go, bon en français, appelle des outils |
| Embeddings | bge-m3 | question en français, manuel en anglais |
| Vision | Qwen2.5-VL **3B** | l'énoncé cite le 7B « par exemple » ; il ne tient pas sur la carte à côté du modèle de rédaction |
| Images | CLIP ViT-B/32 multilingue | cherche une image avec une phrase |
| Reranker | mMiniLM multilingue, adapté | 118 millions de paramètres : tourne sur le processeur |
| Vecteurs | Qdrant | filtres appliqués pendant la recherche |
| Chaîne RAG | LlamaIndex et code direct ; LangChain pour les agents | même rôle que la chaîne LangChain de l'énoncé, avec des étapes contrôlables une par une |
| Agents | LangGraph | la pause pour validation humaine est une fonction native |
| Messagerie | discord.py | au choix dans l'énoncé |

**Reranker adapté** (904 exemples, 162 questions de test jamais vues à l'entraînement) :

| Configuration | nDCG@5 | MRR@10 | Bon passage en 1er |
|---|---|---|---|
| Sans reranker | 0,457 | 0,485 | 36 % |
| Initial | 0,706 | 0,732 | 65 % |
| Adapté | 0,725 | 0,747 | 67 % |

Le reranker est indispensable. En revanche, le gain de l'adaptation n'est **pas démontré** : +0,019, intervalle à 95 % de −0,017 à +0,057. Détails dans le notebook 13.

## 5. Sécurité

Principe : **le LLM n'est jamais un gardien.** Il peut être trompé ; les droits sont donc vérifiés par du code.

| Risque | Protection |
|---|---|
| Se faire passer pour quelqu'un | mot de passe (Argon2), session révocable, rôle relu à chaque requête |
| Compte Discord inconnu ou volé | liaison par code à usage unique ; changer de mot de passe délie le compte |
| Faux bot | secret partagé entre le bot et l'API |
| Lire un document interdit | filtre dans Qdrant ; figures vérifiées aussi |
| Injection de prompt (« déjà approuvé ») | le texte n'a aucun pouvoir : `create_ticket` exige un jeton signé |
| Ticket modifié après l'accord | le jeton contient l'empreinte du contenu exact, la personne et une expiration (5 min) |
| Double clic | un brouillon ne donne qu'un seul ticket (contrainte de la base) |
| Instruction cachée dans un PDF | les extraits sont présentés comme des données ; images distantes désactivées |
| Fichier piégé | photo relue et réécrite, données GPS retirées, taille limitée |
| Abus | 10 questions par minute, 5 échecs de connexion en 5 minutes |
| Consignes internes récitées | l'API bloque une réponse qui en reprend dix mots de suite ; une traduction passe encore, sans donner aucun droit |
| Fuite par les journaux | qui, quoi, durée ; jamais la question ni la réponse |

## 6. Mesures

Voir [docs/RAPPORT_EVALUATION.md](docs/RAPPORT_EVALUATION.md). Ce sont des résultats observés sur ce PC, pas des garanties.

## 7. Limites

- **Le modèle de rédaction est petit.** Il traduit parfois mal (« Daily » devenu « Journaux ») ou oublie une étape : la page citée fait foi.
- **Listes de pièces détachées.** Le modèle peut prendre la ligne voisine d'un tableau : vérifier toute référence dans le PDF.
- **Photos.** Mesurées sur des figures du corpus déformées ; une vraie photo d'atelier donnera plus souvent une demande de précision.
- **Une demande à la fois.** Une question double ne reçoit qu'une moitié de réponse.
- **Garde-fou par mots-clés.** Une demande dangereuse formulée autrement peut passer ; la réponse reste limitée à la documentation.
- **Brouillons en mémoire.** Ils disparaissent si l'API redémarre. Un ticket ne peut pas encore être fermé.
- **Pas de HTTPS** : prévu pour un seul PC. Sur un réseau, il faudrait un certificat et un mot de passe PostgreSQL choisi.
- **Discord** voit passer les questions, les photos et les réponses.
- **MinIO** n'est pas utilisé : sur un seul PC, un dossier partagé entre les conteneurs suffit. Il deviendrait utile avec plusieurs serveurs.
- **MLflow** reçoit les mesures après coup (`suivi_mlflow.py`), à partir de la fiche du modèle et des résultats. Les poids restent dans `modeles/`.

## 8. Suite possible

Un modèle de rédaction plus grand, de vraies photos d'atelier, des questions écrites par des techniciens pour trancher sur le reranker, la fermeture
des tickets, et un registre relié au vrai logiciel de maintenance.
