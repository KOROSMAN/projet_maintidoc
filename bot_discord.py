"""Bot Discord de MaintiDoc.

    Discord ─► bot ─► API (mêmes règles que pour Streamlit) ─► orchestrateur ─► serveur MCP

Le bot n'est qu'un client de l'API : il ne touche ni à Qdrant, ni aux tickets, ni au LLM, et ne décide d'aucun droit.

- /start relie le compte Discord à une personne de l'atelier, avec un code à usage unique donné par Streamlit.
- À chaque commande, le bot ouvre une session pour cette personne, puis la ferme. L'API vérifie donc les droits
  à chaque fois, et un compte qui n'est plus relié est bloqué tout de suite.
- Les réponses ne sont visibles que par la personne qui a tapé la commande : dans un salon, une réponse tirée d'un
  document réservé ne doit pas être lue par les autres.

Lancement (l'API et le serveur MCP doivent déjà tourner) :   python bot_discord.py
"""
import io
import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from urllib.parse import quote

import discord
import httpx
from discord import app_commands

from config import API_URL, JETON_DISCORD, SECRET_BOT, TAILLE_PHOTO_MAX

journal = logging.getLogger("maintidoc.bot")

AIDE = """**/ask** : poser une question · **/analyze** : envoyer une photo
**/history** : historique d'une machine · **/tickets** : tickets ouverts
**/create_ticket** : préparer un ticket · **/approve** : l'approuver · **/cancel** : l'annuler"""
NON_RELIE = ("Votre compte Discord n'est pas relié à MaintiDoc. Connectez-vous à l'application web, cliquez sur "
             "« Relier mon compte Discord », puis envoyez `/start` avec le code affiché.")
INCERTITUDE = {"faible": "🟢 Incertitude faible", "moyenne": "🟡 Incertitude moyenne", "forte": "🔴 Incertitude forte"}


# ---------------------------------------------------------------- 1. Appels à l'API

class ErreurApi(Exception):
    """Message à montrer à la personne."""


async def appeler(client, methode, chemin, **options):
    try:
        reponse = await client.request(methode, chemin, **options)
    except httpx.HTTPError:
        raise ErreurApi("MaintiDoc ne répond pas. Réessayez plus tard.") from None
    if reponse.is_error:
        try:
            detail = reponse.json()["detail"]
        except (ValueError, KeyError):
            detail = None
        raise ErreurApi(detail if isinstance(detail, str) else "Demande refusée : vérifiez ce que vous avez envoyé.")
    return reponse


@asynccontextmanager
async def session(personne, code=""):
    """Client de l'API connecté au nom de cette personne Discord. La session est fermée à la fin."""
    # 5 minutes : le LLM local est lent, surtout au premier appel
    async with httpx.AsyncClient(base_url=API_URL, timeout=300) as client:
        jeton = await appeler(client, "POST", "/messagerie/session", headers={"X-MaintiDoc-Bot": SECRET_BOT},
                              data={"compte": f"discord:{personne.id}", "code": code})
        client.headers["Authorization"] = f"Bearer {jeton.json()['access_token']}"
        try:
            yield client
        finally:
            try:
                await client.post("/deconnexion")
            except httpx.HTTPError:
                pass                                   # API arrêtée : la session expirera d'elle-même


# ---------------------------------------------------------------- 2. Affichage

def couper(texte, taille):
    """Discord refuse un message trop long."""
    return texte if len(texte) <= taille else texte[:taille - 1] + "…"


def _fiche(titre, texte, taille=4000):
    return discord.Embed(title=titre, description=couper(texte, taille), color=discord.Color.blue())


async def afficher_reponse(client, r):
    """Réponse de l'API -> messages Discord : texte, incertitude, sources, figures, ticket à approuver."""
    if r["brouillon"]:
        return [afficher_brouillon(r["brouillon"])]
    fiche = _fiche(None, r["reponse"], 3500)
    if r["incertitude"]:
        fiche.add_field(name=INCERTITUDE[r["incertitude"]], value=couper(r["a_verifier"], 500) or "\u200b", inline=False)
    if r["clarification"]:
        fiche.add_field(name="❓ À préciser", inline=False,
                        value=couper(r["clarification"], 400) + "\n*Répondez avec* `/ask` *et votre précision.*")
    citees = [s for s in r["sources"] if s["numero"] in r["citations"]]
    if r["sources"]:
        lignes = [f"[{s['numero']}] {s['document']}, page {s['page']} (version {s['version']})" for s in citees or r["sources"][:3]]
        fiche.add_field(name="📚 Sources" if citees else "📚 Passages consultés", value=couper("\n".join(lignes), 1000), inline=False)
    # Figures sans doublon : celles que la réponse cite d'abord (comme dans Streamlit)
    ordre, figures = sorted(r["sources"], key=lambda s: s["numero"] not in r["citations"]), []
    for chemin in list(dict.fromkeys(s["image"] for s in ordre if s["image"]))[:3]:
        try:
            figures.append(discord.File(io.BytesIO((await appeler(client, "GET", chemin)).content), filename=chemin.split("/")[-1]))
        except ErreurApi:
            pass                                       # figure absente : la source reste citée
    return [{"embed": fiche, "files": figures}]


def afficher_brouillon(b):
    """Le contenu affiché est exactement celui qui sera créé : jamais coupé, et sans mise en forme cachée."""
    exact = discord.utils.escape_markdown
    fiche = discord.Embed(title=exact(b["title"]), description=exact(b["description"], ignore_links=False), color=discord.Color.orange())
    fiche.set_author(name=f"Ticket à approuver — {b['equipment_id']} (préparé par {b['auteur']})")
    if b["deja_ouverts"]:
        fiche.add_field(name="Déjà ouvert pour cette machine", value=couper(b["deja_ouverts"], 1000), inline=False)
    if b["erreur"]:
        fiche.add_field(name="⚠️ Création impossible", value=couper(b["erreur"], 500), inline=False)
    fiche.set_footer(text="Rien n'est créé tant qu'une personne autorisée n'a pas approuvé.")
    return {"embed": fiche, "view": Decision(b["id"])}


class Decision(discord.ui.View):
    """Boutons d'un ticket préparé. Ils portent le numéro de CE brouillon : c'est ce contenu-là qui est approuvé."""

    def __init__(self, numero):
        super().__init__(timeout=None)
        self.numero = numero

    async def _decider(self, interaction, decision):
        await interaction.response.edit_message(view=None)         # les boutons disparaissent : pas de double clic
        await executer(interaction, decision, lambda client: decider(client, self.numero, decision))

    @discord.ui.button(label="Approuver", style=discord.ButtonStyle.success)
    async def approuver(self, interaction: discord.Interaction, bouton):
        await self._decider(interaction, "approuver")

    @discord.ui.button(label="Annuler", style=discord.ButtonStyle.secondary)
    async def annuler(self, interaction: discord.Interaction, bouton):
        await self._decider(interaction, "annuler")


async def executer(interaction, nom, action, code=""):
    """Partie commune à toutes les commandes : session, action, réponse privée, erreurs."""
    if not interaction.response.is_done():
        # Discord exige un signe de vie en 3 secondes ; la vraie réponse peut ensuite prendre 15 minutes
        await interaction.response.defer(ephemeral=True, thinking=True)
    debut, etat = time.monotonic(), "ok"
    try:
        async with session(interaction.user, code) as client:
            messages = await action(client)
    except ErreurApi as erreur:
        etat = "refus"
        messages = [{"content": NON_RELIE if "relié à personne" in str(erreur) else f"⚠️ {erreur}"}]
    except Exception as erreur:
        etat = "erreur"
        journal.error("/%s : %r", nom, erreur)
        messages = [{"content": "⚠️ Erreur inattendue. Réessayez plus tard."}]
    for message in messages:
        await interaction.followup.send(**message, ephemeral=True)
    # Journal minimal : jamais la question, ni la réponse
    journal.info("/%s %s %.1f s", nom, etat, time.monotonic() - debut)


# ---------------------------------------------------------------- 3. Actions

_conversations = {}          # {compte Discord: conversation en cours}, renouvelée par /start


async def demander(client, personne, question, photo=None):
    conversation = _conversations.setdefault(personne.id, str(uuid.uuid4()))
    fichiers = None
    if photo:
        # Vérifié avant de télécharger ; l'API contrôle ensuite le contenu réel du fichier
        if photo.size > TAILLE_PHOTO_MAX or not (photo.content_type or "").startswith("image/"):
            raise ErreurApi("Envoyez une image PNG, JPEG ou WebP de 10 Mo maximum.")
        fichiers = {"photo": (photo.filename, await photo.read(), photo.content_type)}
    r = await appeler(client, "POST", "/demandes", data={"question": question, "conversation": conversation}, files=fichiers)
    return await afficher_reponse(client, r.json())


async def decider(client, numero, decision):
    r = await appeler(client, "POST", f"/brouillons/{numero}/decision", json={"decision": decision})
    return await afficher_reponse(client, r.json())


async def historique(client, machine):
    lignes = []
    for f in (await appeler(client, "GET", f"/machines/{quote(machine, safe='')}/historique")).json():
        lignes.append(f"**{f['machine_id']}** ({f['modele']}, {f['atelier']}) : {f['statut']}. "
                      f"Dernière vidange le {f['derniere_vidange']}.")
        lignes += [f"- {i['date']} · {i['type']} · {i['description']} ({i['technicien']})" for i in f.get("interventions", [])]
    return [{"embed": _fiche("Historique", "\n".join(lignes))}]


async def tickets_ouverts(client, machine):
    lignes = [f"**n° {t['id']}** · {t['equipment_id']} · {t['title']} · approuvé par {t['approved_by']} le {t['created_at']}"
              for t in (await appeler(client, "GET", f"/machines/{quote(machine, safe='')}/tickets")).json()]
    return [{"embed": _fiche("Tickets ouverts", "\n".join(lignes) or "Aucun ticket ouvert.")}]


async def en_attente(client, annuler=False):
    """Tickets qui attendent une décision, avec leurs boutons. `annuler` : s'il y en a un seul à soi, il est annulé."""
    brouillons = (await appeler(client, "GET", "/brouillons")).json()
    if annuler:
        moi = (await appeler(client, "GET", "/moi")).json()["identifiant"]
        brouillons = [b for b in brouillons if b["auteur"] == moi]
        if len(brouillons) == 1:
            return await decider(client, brouillons[0]["id"], "annuler")
    return [afficher_brouillon(b) for b in brouillons[-5:]] or [{"content": "Aucun ticket en attente."}]


# ---------------------------------------------------------------- 4. Commandes

class Bot(discord.Client):
    def __init__(self):
        # Aucune mention possible (@everyone...) : un document piégé ne peut pas faire sonner tout le serveur.
        # Le bot ne lit pas les messages des salons : il ne reçoit que ses commandes.
        super().__init__(intents=discord.Intents(guilds=True), allowed_mentions=discord.AllowedMentions.none())
        self.commandes = app_commands.CommandTree(self)

    async def setup_hook(self):
        await self.commandes.sync()                    # publie la liste des commandes chez Discord

    async def on_ready(self):
        journal.info("Bot connecté : %s", self.user)


bot = Bot()
commande = bot.commandes.command
Machine = app_commands.Range[str, 1, 20]


@commande(name="start", description="Relier votre compte Discord à MaintiDoc")
@app_commands.describe(code="Code affiché par l'application web (la première fois seulement)")
async def start(interaction: discord.Interaction, code: app_commands.Range[str, 1, 20] = ""):
    async def accueillir(client):
        moi = (await appeler(client, "GET", "/moi")).json()
        _conversations[interaction.user.id] = str(uuid.uuid4())
        return [{"content": f"👋 Bonjour {moi['nom']} ({moi['role']}).\n{AIDE}"}]
    await executer(interaction, "start", accueillir, code)


@commande(name="ask", description="Poser une question sur la documentation")
@app_commands.describe(question="Votre question, ou la précision demandée")
async def ask(interaction: discord.Interaction, question: app_commands.Range[str, 1, 1500]):
    await executer(interaction, "ask", lambda client: demander(client, interaction.user, question))


@commande(name="analyze", description="Analyser une photo d'équipement")
@app_commands.describe(photo="Image PNG, JPEG ou WebP, 10 Mo maximum", question="Ce que vous voulez savoir (facultatif)")
async def analyze(interaction: discord.Interaction, photo: discord.Attachment,
                  question: app_commands.Range[str, 1, 1500] = "Que montre cette photo, et que dit la documentation à ce sujet ?"):
    await executer(interaction, "analyze", lambda client: demander(client, interaction.user, question, photo))


@commande(name="history", description="Historique d'une machine")
@app_commands.describe(machine="TOUR-01, COMP-01… ou TOUTES")
async def history(interaction: discord.Interaction, machine: Machine):
    await executer(interaction, "history", lambda client: historique(client, machine))


@commande(name="tickets", description="Tickets ouverts")
@app_commands.describe(machine="TOUR-01, COMP-01… (toutes les machines par défaut)")
async def tickets(interaction: discord.Interaction, machine: Machine = "TOUTES"):
    await executer(interaction, "tickets", lambda client: tickets_ouverts(client, machine))


@commande(name="create_ticket", description="Préparer un ticket (il reste à approuver)")
@app_commands.describe(machine="TOUR-01, COMP-01…", probleme="Ce que vous avez constaté")
async def create_ticket(interaction: discord.Interaction, machine: Machine, probleme: app_commands.Range[str, 1, 1500]):
    await executer(interaction, "create_ticket",
                   lambda client: demander(client, interaction.user, f"Ouvre un ticket pour {machine} : {probleme}"))


@commande(name="approve", description="Relire puis approuver un ticket préparé")
async def approve(interaction: discord.Interaction):
    await executer(interaction, "approve", en_attente)


@commande(name="cancel", description="Annuler un ticket que vous avez préparé")
async def cancel(interaction: discord.Interaction):
    await executer(interaction, "cancel", lambda client: en_attente(client, annuler=True))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if not JETON_DISCORD or len(SECRET_BOT) < 32:
        sys.exit("JETON_DISCORD ou SECRET_BOT manque dans .env : voir .env.example.")
    try:
        bot.run(JETON_DISCORD, log_handler=None)
    except discord.LoginFailure:
        sys.exit("Discord refuse ce jeton : copiez-le à nouveau dans .env (JETON_DISCORD).")
