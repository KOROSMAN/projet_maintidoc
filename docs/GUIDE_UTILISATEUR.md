# Guide utilisateur

MaintiDoc répond à vos questions de maintenance à partir de la documentation de l'atelier. **Il peut se tromper : vérifiez toujours la page
citée avant d'intervenir**, et suivez les consignes de sécurité du manuel.

## Qui peut faire quoi

| | Lecteur (Léa) | Technicien (Sam) | Responsable (Alex) |
|---|---|---|---|
| Documents généraux | ✔ | ✔ | ✔ |
| Documents d'atelier | | ✔ | ✔ |
| Cahiers des charges | | | ✔ |
| Historique et tickets ouverts | ✔ | ✔ | ✔ |
| Préparer un ticket | ✔ | ✔ | ✔ |
| Approuver un ticket, ajouter un PDF | | ✔ | ✔ |

## L'application web

Ouvrez http://127.0.0.1:8501 et connectez-vous. Posez votre question en bas de la page ; le trombone joint une photo.

Questions qui marchent bien :
- « Quelle huile pour la poupée du tour South Bend ? »
- « La vidange de TOUR-02 est-elle en retard ? »
- « Ouvre un ticket pour TOUR-03 : fuite d'huile »

Nommez toujours **la machine** et **la pièce**. Une seule demande à la fois.

## Le bot Discord

**La première fois :** dans l'application web, cliquez sur **Relier mon compte Discord**. Envoyez ensuite au bot `/start` avec le code affiché.
Le code marche une seule fois, pendant 10 minutes. L'application web n'est plus nécessaire après.

| Commande | Usage |
|---|---|
| `/start` | se relier, ou recommencer une conversation |
| `/ask` | poser une question, ou répondre à une demande de précision |
| `/analyze` | envoyer une photo |
| `/history` | historique d'une machine (`TOUR-02`, ou `TOUTES`) |
| `/tickets` | tickets ouverts |
| `/create_ticket` | préparer un ticket |
| `/approve` | relire et approuver les tickets en attente |
| `/cancel` | annuler le ticket que vous avez préparé |

Vous seul voyez les réponses du bot.

## Lire une réponse

- **[2]** renvoie à la source numéro 2 : document, page et version.
- 🟢 **Incertitude faible** : les documents répondent directement. 🟡 **moyenne** : en partie. 🔴 **forte** : vérifiez avant d'agir.
- **Référence de pièce :** vérifiez-la toujours dans le PDF. Il arrive à MaintiDoc de prendre la ligne voisine du tableau, même en vert.
- ❓ **À préciser** : plusieurs machines ou pièces sont possibles. Répondez par exemple « le tablier ».
- « Je ne trouve pas cette information dans la documentation » : MaintiDoc préfère le dire plutôt qu'inventer.

## En cas de problème

| Message | Que faire |
|---|---|
| « Trop de demandes » | attendre une minute (10 questions par minute et par personne) |
| « Session expirée » | se reconnecter (une session dure 8 heures) |
| « n'est pas relié à MaintiDoc » | demander un nouveau code dans l'application web |
| « MaintiDoc ne répond pas », « inaccessible » | prévenir l'administrateur (`docker compose ps`) |
| Téléphone ou compte Discord volé | faire changer votre mot de passe : le compte Discord est délié aussitôt |

Ne mettez pas d'informations confidentielles dans Discord : les messages passent par ses serveurs.
