import json

import pytest
from fastapi.testclient import TestClient

from shopbot.agent import ShopBot
from shopbot.api import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c
    app.state.bot = None


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"
    assert "Léa" in client.get("/").text


def test_chat(client, fake_llm):
    app.state.bot = ShopBot(llm=fake_llm([("chercher_produits", {"couleur": "blanc"})], "On a la Stan Classic."))
    r = client.post("/chat", json={"message": "baskets blanches ?"})
    assert r.status_code == 200
    data = r.json()
    assert data["reponse"] == "On a la Stan Classic."
    assert data["etapes"] == [{"outil": "chercher_produits", "arguments": {"couleur": "blanc"}}]
    assert data["thread_id"]


def test_chat_stream(client, fake_llm):
    app.state.bot = ShopBot(llm=fake_llm([("chercher_par_besoin", {"description": "mariage"})], "La Gala !"))
    with client.stream("POST", "/chat/stream", json={"message": "mariage", "thread_id": "abc"}) as r:
        evts = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert [e["type"] for e in evts] == ["debut", "outil", "texte", "produits", "fin"]
    assert evts[0]["thread_id"] == "abc"
    assert evts[2]["contenu"] == "La Gala !"
    assert evts[3]["produits"][0]["nom"] == "Gala"  # la fiche du produit cité


def test_validation(client):
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.post("/chat", json={"message": "x" * 2001}).status_code == 422


def test_sans_cle_api_message_clair(client, monkeypatch):
    def pas_de_cle(*a, **k):
        raise ValueError("GROQ_API_KEY manquante")

    monkeypatch.setattr("shopbot.api.ShopBot", pas_de_cle)
    r = client.post("/chat", json={"message": "salut"})
    assert r.status_code == 503
    assert "GROQ_API_KEY" in r.json()["detail"]


def test_llm_en_panne(client):
    class Panne(ShopBot):
        def __init__(self):
            pass

        def repondre(self, *a):
            raise ConnectionError("rate limit")

    app.state.bot = Panne()
    assert client.post("/chat", json={"message": "salut"}).status_code == 502
