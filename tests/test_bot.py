"""Bot Discord : les vraies commandes, reliées à la vraie API. Seul Discord est simulé."""
import asyncio
import functools
import types

import httpx
import pytest

import api
import bot_discord as bot
import comptes
import tickets

SAM, LEA, INCONNU = 111, 222, 999


class Interaction:
    """Ce que discord.py donne à une commande."""
    def __init__(self, compte):
        self.user, self.recus, self.vue, self.fait = types.SimpleNamespace(id=compte), [], "inchangée", False
        self.response = types.SimpleNamespace(is_done=lambda: self.fait, defer=self._attendre, edit_message=self._modifier)
        self.followup = types.SimpleNamespace(send=self._envoyer)

    async def _attendre(self, ephemeral, thinking):
        assert ephemeral
        self.fait = True

    async def _modifier(self, view):
        self.fait, self.vue = True, view

    async def _envoyer(self, content="", embed=None, files=(), view=None, ephemeral=False):
        assert ephemeral, "une réponse ne doit être visible que par la personne qui la demande"
        self.recus.append(types.SimpleNamespace(view=view, texte=f"{content} {embed.to_dict() if embed else ''}"))


@pytest.fixture
def discord(monkeypatch, client, mots_de_passe, atelier):
    """Branche le bot directement sur l'API, et relie Sam et Léa à leurs comptes Discord."""
    monkeypatch.setattr(bot.httpx, "AsyncClient", functools.partial(httpx.AsyncClient, transport=httpx.ASGITransport(api.app)))
    for compte, personne in ((SAM, "sam"), (LEA, "lea")):
        comptes.relier(f"discord:{compte}", comptes.creer_code(personne))

    def lancer(compte, commande, **options):
        interaction = Interaction(compte)
        asyncio.run(commande.callback(interaction, **options))
        return interaction.recus
    return lancer


def cliquer(vue, bouton, compte):
    interaction = Interaction(compte)
    asyncio.run(next(b for b in vue.children if b.label == bouton).callback(interaction))
    assert interaction.vue is None                                     # les boutons ont disparu
    return interaction.recus[0].texte


def test_les_huit_commandes():
    assert {c.name for c in bot.bot.commandes.get_commands()} == {
        "start", "ask", "analyze", "history", "tickets", "create_ticket", "approve", "cancel"}


@pytest.mark.parametrize("commande, options", [(bot.start, {}), (bot.ask, {"question": "?"}), (bot.history, {"machine": "TOUR-01"}),
                                               (bot.tickets, {}), (bot.approve, {}), (bot.cancel, {})])
def test_compte_non_relie_bloque(discord, commande, options):
    assert "n'est pas relié" in discord(INCONNU, commande, **options)[0].texte


def test_code_a_usage_unique(discord):
    code = comptes.creer_code("lea")
    assert "Léa Petit" in discord(LEA, bot.start, code=code)[0].texte
    assert "incorrect ou expiré" in discord(INCONNU, bot.start, code=code)[0].texte


def test_code_expire(discord, monkeypatch):
    monkeypatch.setattr(comptes, "DUREE_CODE", -1)
    assert "incorrect ou expiré" in discord(INCONNU, bot.start, code=comptes.creer_code("sam"))[0].texte


def test_changer_de_mot_de_passe_delie_discord(discord, mots_de_passe):
    comptes.definir_mot_de_passe("sam", mots_de_passe["sam"])
    assert "n'est pas relié" in discord(SAM, bot.tickets)[0].texte


@pytest.mark.parametrize("secret", ["", "je-suis-le-bot", "é" * 40])
def test_faux_bot_refuse(client, secret):
    r = client.post("/messagerie/session", data={"compte": f"discord:{SAM}"}, headers={"X-MaintiDoc-Bot": secret.encode()})
    assert r.status_code in (401, 403)


def test_ticket_de_bout_en_bout(discord):
    vue = discord(LEA, bot.create_ticket, machine="TOUR-04", probleme="vibration")[0].view
    assert "pas le droit" in cliquer(vue, "Approuver", LEA)
    assert "n'est pas relié" in cliquer(vue, "Approuver", INCONNU)
    assert tickets.ouverts("TOUTES") == []
    vue = discord(SAM, bot.approve)[0].view
    assert "créé pour TOUR-04" in cliquer(vue, "Approuver", SAM)
    assert "déjà reçu une décision" in cliquer(vue, "Approuver", SAM)
    assert len(tickets.ouverts("TOUTES")) == 1


def test_cancel_ne_touche_que_ses_tickets(discord):
    discord(SAM, bot.create_ticket, machine="COMP-01", probleme="fuite")
    assert "Aucun ticket" in discord(LEA, bot.cancel)[0].texte
    assert "rien n'a été créé" in discord(SAM, bot.cancel)[0].texte
