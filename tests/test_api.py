import pytest
from fastapi.testclient import TestClient

from app.main import app, get_translator
from app.translators import Translation, TranslationError


class FakeTranslator:
    name = "fake"

    def __init__(self, result=None, error=False):
        self.result, self.error = result, error

    async def translate(self, text, direction="pt-en"):
        self.direction = direction
        if self.error:
            raise TranslationError("down")
        return self.result


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("AZURE_TRANSLATOR_KEY", raising=False)
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def use(translator):
    app.dependency_overrides[get_translator] = lambda: translator


def test_translate_returns_phonetics_and_alignment(client):
    # "Bom dia" -> "Good morning", com alinhamento Bom->Good, dia->morning
    use(FakeTranslator(Translation("Good morning", "fake", [((0, 3), (0, 4)), ((4, 7), (5, 12))])))
    r = client.post("/api/translate", json={"text": "Bom dia"})
    assert r.status_code == 200
    data = r.json()
    assert data["translation"] == "Good morning"
    assert [w["pt"] for w in data["words"]] == ["Bom", "dia"]
    assert data["ipa"] == "ɡʊd ˈmɔɹnɪŋ"
    assert data["pron"] == "gúd MÓR-ning"
    assert data["unknown"] == []
    assert [w["group"] for w in data["words"]] == [0, 1]


def test_phrases_are_grouped(client):
    # "Onde fica o banheiro?" -> pares por expressão, como o Gemini costuma devolver
    src, tgt = "Onde fica o banheiro?", "Where is the bathroom?"
    use(FakeTranslator(Translation(tgt, "fake", [((0, 9), (0, 8)), ((10, 20), (9, 21))])))
    words = client.post("/api/translate", json={"text": src}).json()["words"]
    assert [(w["en"], w["pt"], w["group"]) for w in words] == [
        ("Where", "Onde fica", 0), ("is", "Onde fica", 0),
        ("the", "o banheiro", 1), ("bathroom", "o banheiro", 1),
    ]


def test_without_alignment_each_word_is_its_own_group(client):
    use(FakeTranslator(Translation("Good morning", "fake")))
    words = client.post("/api/translate", json={"text": "Bom dia"}).json()["words"]
    assert [w["group"] for w in words] == [0, 1]


def test_unknown_words_are_reported(client):
    use(FakeTranslator(Translation("Hello Zxqvworld", "fake")))
    data = client.post("/api/translate", json={"text": "Olá"}).json()
    assert data["unknown"] == ["Zxqvworld"]
    assert data["words"][1]["ipa"] is None


def test_provider_failure_returns_502(client):
    use(FakeTranslator(error=True))
    assert client.post("/api/translate", json={"text": "oi"}).status_code == 502


def test_validation_rejects_long_text(client):
    assert client.post("/api/translate", json={"text": "a" * 301}).status_code == 422


def test_rate_limit(client):
    use(FakeTranslator(Translation("Hi", "fake")))
    client.app.state.limiter.per_minute = 2
    codes = [client.post("/api/translate", json={"text": "oi"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_health_and_static_page(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert "Tradutor fonético" in client.get("/").text



def test_en_pt_phonetics_are_of_the_typed_english(client):
    # Digita em inglês, recebe português; a fonética e a tabela são do inglês digitado
    fake = FakeTranslator(Translation("Bom dia", "fake", [((0, 4), (0, 3)), ((5, 12), (4, 7))]))
    use(fake)
    data = client.post("/api/translate", json={"text": "Good morning", "direction": "en-pt"}).json()
    assert fake.direction == "en-pt"
    assert data["translation"] == "Bom dia"
    assert data["english"] == "Good morning"
    assert data["pron"] == "gúd MÓR-ning"
    assert [(w["en"], w["pt"]) for w in data["words"]] == [("Good", "Bom"), ("morning", "dia")]


def test_direction_defaults_to_pt_en_and_rejects_unknown(client):
    use(FakeTranslator(Translation("Hi", "fake")))
    assert client.post("/api/translate", json={"text": "Oi"}).json()["direction"] == "pt-en"
    assert client.post("/api/translate", json={"text": "Oi", "direction": "pt-fr"}).status_code == 422



def test_502_explains_why(client):
    class Down:
        name = "fake"

        async def translate(self, text, direction="pt-en"):
            raise TranslationError("detalhe técnico", reason="Groq: limite de uso atingido · Gemini: demorou demais")

    use(Down())
    r = client.post("/api/translate", json={"text": "vinte"})
    assert r.status_code == 502
    assert "Groq: limite de uso atingido · Gemini: demorou demais" in r.json()["detail"]
    assert "detalhe técnico" not in r.json()["detail"]



def test_response_reports_timing_and_skipped(client):
    use(FakeTranslator(Translation("Hi", "gemini", skipped=["Groq: limite de uso atingido"])))
    data = client.post("/api/translate", json={"text": "Oi"}).json()
    assert data["server_ms"] >= 0 and data["cached"] is False
    assert data["skipped"] == ["Groq: limite de uso atingido"]


def test_chain_order_with_groq_reserve(monkeypatch):
    import httpx
    from app.main import build_translator

    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    monkeypatch.delenv("GROQ_FALLBACK_MODEL", raising=False)
    names = lambda t: [p.name for p in t._inner._translators]
    assert names(build_translator(httpx.AsyncClient())) == ["groq", "groq-reserva", "gemini", "mymemory"]
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", "off")
    assert names(build_translator(httpx.AsyncClient())) == ["groq", "gemini", "mymemory"]
