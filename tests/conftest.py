import os
import tempfile

# Doit être défini avant l'import de shopbot.
os.environ["SHOPBOT_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["EMBEDDINGS_MODEL"] = "tfidf"
os.environ["LANGSMITH_TRACING"] = "false"

import pytest  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from shopbot.db import init_db  # noqa: E402


@pytest.fixture(autouse=True, scope="session")
def database():
    init_db(reset=True)


class FakeLLM(FakeMessagesListChatModel):
    """Faux modèle de chat : rejoue un scénario écrit à l'avance, sans réseau ni clé API.

    Chaque étape est soit un texte (réponse finale), soit une liste d'appels d'outils
    [(nom, {arguments}), ...]. Les messages reçus sont gardés dans `recus`.
    """

    recus: list = []

    @classmethod
    def scenario(cls, *etapes):
        responses = []
        for n, e in enumerate(etapes):
            if isinstance(e, str):
                responses.append(AIMessage(e))
            else:
                responses.append(AIMessage("", tool_calls=[
                    {"name": nom, "args": args, "id": f"call_{n}_{i}"} for i, (nom, args) in enumerate(e)
                ]))
        return cls(responses=responses, recus=[])

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.recus.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


@pytest.fixture
def fake_llm():
    return FakeLLM.scenario
