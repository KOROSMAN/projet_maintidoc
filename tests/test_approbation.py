"""L'approbation est liée à UN contenu, UNE personne et UNE durée."""
import pytest

import approbation
import tickets

BROUILLON = {"id": "b1", "equipment_id": "TOUR-04", "title": "Vibration", "description": "La broche vibre"}
CONTENU = {c: BROUILLON[c] for c in ("equipment_id", "title", "description")}


def test_ticket_approuve_une_seule_fois():
    jeton = approbation.signer(BROUILLON, "sam")
    premier = tickets.creer(**CONTENU, approval_token=jeton)
    second = tickets.creer(**CONTENU, approval_token=jeton)           # même jeton rejoué
    autre_jeton = tickets.creer(**CONTENU, approval_token=approbation.signer(BROUILLON, "alex"))
    assert premier["id"] == second["id"] == autre_jeton["id"]
    assert len(tickets.ouverts("TOUTES")) == 1


@pytest.mark.parametrize("champ, valeur", [("title", "Vibration !"), ("description", "Autre chose"), ("equipment_id", "TOUR-01")])
def test_contenu_modifie_refuse(champ, valeur):
    jeton = approbation.signer(BROUILLON, "sam")
    with pytest.raises(PermissionError, match="pas celui qui a été approuvé"):
        tickets.creer(**{**CONTENU, champ: valeur}, approval_token=jeton)
    assert tickets.ouverts("TOUTES") == []


@pytest.mark.parametrize("jeton", ["", "approuvé", "e30=.0000", "é.é"])
def test_jeton_invente_refuse(jeton):
    with pytest.raises(PermissionError):
        tickets.creer(**CONTENU, approval_token=jeton)


def test_jeton_expire_refuse(monkeypatch):
    monkeypatch.setattr(approbation, "DUREE_APPROBATION", -1)
    with pytest.raises(PermissionError, match="expiré"):
        tickets.creer(**CONTENU, approval_token=approbation.signer(BROUILLON, "sam"))


def test_lecteur_ne_peut_pas_signer():
    with pytest.raises(PermissionError, match="pas le droit"):
        approbation.signer(BROUILLON, "lea")


def test_droit_retire_apres_la_signature(monkeypatch):
    jeton = approbation.signer(BROUILLON, "sam")
    monkeypatch.setattr(approbation, "verifier_droit_approbation", lambda p: (_ for _ in ()).throw(PermissionError("retiré")))
    with pytest.raises(PermissionError, match="retiré"):
        tickets.creer(**CONTENU, approval_token=jeton)


def test_identite_ne_sert_pas_d_approbation():
    with pytest.raises(PermissionError):
        tickets.creer(**CONTENU, approval_token=approbation.signer_identite("alex"))
