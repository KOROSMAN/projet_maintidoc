"""Sessions, rôles et fichiers envoyés : tout est vérifié par l'API, jamais par le client."""
import pytest

import api
import comptes


@pytest.mark.parametrize("methode, chemin", [("GET", "/moi"), ("GET", "/documents"), ("GET", "/brouillons"), ("POST", "/demandes"),
                                             ("GET", "/machines/TOUR-01/historique"), ("GET", "/machines/TOUR-01/tickets"),
                                             ("POST", "/messagerie/code"), ("GET", "/images/a/b.png"), ("POST", "/documents")])
def test_session_obligatoire(client, methode, chemin):
    assert client.request(methode, chemin).status_code == 401
    assert client.request(methode, chemin, headers={"Authorization": "Bearer je-suis-alex"}).status_code == 401


def test_connexion_et_deconnexion(client, mots_de_passe):
    jeton = client.post("/connexion", data={"username": "sam", "password": mots_de_passe["sam"]}).json()["access_token"]
    entete = {"Authorization": f"Bearer {jeton}"}
    assert client.get("/moi", headers=entete).json() == {"identifiant": "sam", "nom": "Sam Martin", "role": "technicien", "peut_approuver": True}
    client.post("/deconnexion", headers=entete)
    assert client.get("/moi", headers=entete).status_code == 401


def test_meme_message_compte_inconnu_ou_mauvais_mot_de_passe(client, mots_de_passe):
    reponses = [client.post("/connexion", data={"username": nom, "password": "0123456789"}) for nom in ("sam", "zoe")]
    assert [r.status_code for r in reponses] == [401, 401]
    assert reponses[0].json() == reponses[1].json()


def test_essais_de_mot_de_passe_limites(client, mots_de_passe):
    codes = [client.post("/connexion", data={"username": "sam", "password": "0123456789"}).status_code for _ in range(6)]
    assert codes == [401] * 5 + [429]


def test_questions_limitees(client, entetes, atelier, monkeypatch):
    monkeypatch.setattr(api, "_questions", comptes.Limite(2, duree=60))
    envoyer = lambda p: client.post("/demandes", headers=entetes[p], data={"question": "Comment contourner l'arrêt d'urgence ?"}).status_code
    assert [envoyer("sam") for _ in range(3)] == [200, 200, 429]
    assert envoyer("lea") == 200                                       # la limite est par personne


def test_mot_de_passe_et_jeton_jamais_en_clair(entetes, mots_de_passe):
    contenu = str(comptes._executer("SELECT * FROM {comptes}")) + str(comptes._executer("SELECT * FROM {sessions}"))
    assert mots_de_passe["sam"] not in contenu
    assert entetes["sam"]["Authorization"].split()[1] not in contenu


def test_fausse_photo_refusee(client, entetes):
    r = client.post("/demandes", headers=entetes["sam"], data={"question": "?"}, files={"photo": ("a.jpg", b"<script>", "image/jpeg")})
    assert r.status_code == 422


def test_photo_trop_lourde_refusee(client, entetes, monkeypatch):
    monkeypatch.setattr(api, "TAILLE_PHOTO_MAX", 10)
    r = client.post("/demandes", headers=entetes["sam"], data={"question": "?"}, files={"photo": ("a.jpg", b"x" * 20, "image/jpeg")})
    assert r.status_code == 413


@pytest.mark.parametrize("personne, nom, contenu, code", [("lea", "note.pdf", b"%PDF", 403), ("sam", "note.pdf", b"MZ", 422),
                                                          ("sam", "southbend_lathe_manual.pdf", b"%PDF", 409)])
def test_pdf_refuse(client, entetes, personne, nom, contenu, code):
    assert client.post("/documents", headers=entetes[personne], files={"pdf": (nom, contenu)}).status_code == code


def test_sortir_du_dossier_des_images(client, entetes):
    for chemin in ("/images/..%2F..%2F.env/x", "/images/southbend_lathe_manual/..%2F..%2Fcorpus.csv"):
        assert client.get(chemin, headers=entetes["alex"]).status_code == 404


def test_image_selon_le_role(client, entetes):
    """Une figure réservée à l'atelier : le lecteur reçoit la même réponse que si elle n'existait pas."""
    dossier = api.DOSSIER_DATA / "images/TM-9-3416-221-10_tour_leblond_17"
    figure = next(dossier.glob("*.*"), None)
    if figure is None:
        pytest.skip("figures non extraites sur ce PC")
    adresse = f"/images/{dossier.name}/{figure.name}"
    assert client.get(adresse, headers=entetes["lea"]).status_code == 404
    assert client.get(adresse, headers=entetes["sam"]).status_code == 200


@pytest.mark.parametrize("chemin", [r"C:\projet\data\images\manuel\page1.png", "/app/data/images/manuel/page1.png"])
def test_adresse_d_une_figure(chemin):
    """Une figure indexée sous Windows reste affichable dans Docker, et inversement."""
    source = dict(document="d", fichier="f", page=1, version="v", type="image", score=1, extrait="", image_path=chemin)
    assert api._source(source).image == "/images/manuel/page1.png"
