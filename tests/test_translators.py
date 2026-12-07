import json
import asyncio

import httpx
import pytest

from app.translators import (
    AzureTranslator,
    CachedTranslator,
    FallbackTranslator,
    MyMemoryTranslator,
    Translation,
    TranslationError,
    parse_azure_alignment,
)


def run(coro):
    return asyncio.run(coro)


def client_with(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_parse_azure_alignment_converts_inclusive_ranges():
    assert parse_azure_alignment("0:2-0:4 4:6-6:8") == [((0, 3), (0, 5)), ((4, 7), (6, 9))]


def test_azure_sends_key_region_and_reads_alignment():
    seen = {}

    def handler(request):
        seen["headers"] = request.headers
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json=[{"translations": [
            {"text": "Good morning", "to": "en", "alignment": {"proj": "0:2-0:3 4:6-5:11"}}
        ]}])

    async def go():
        async with client_with(handler) as c:
            return await AzureTranslator(c, "secret", "brazilsouth", "https://x").translate("Bom dia")

    tr = run(go())
    assert tr.text == "Good morning" and tr.provider == "azure"
    assert tr.alignment == [((0, 3), (0, 4)), ((4, 7), (5, 12))]
    assert seen["headers"]["Ocp-Apim-Subscription-Key"] == "secret"
    assert seen["headers"]["Ocp-Apim-Subscription-Region"] == "brazilsouth"
    assert seen["params"]["to"] == "en"


def test_azure_http_error_becomes_translation_error():
    async def go():
        async with client_with(lambda r: httpx.Response(401, json={"error": {}})) as c:
            await AzureTranslator(c, "bad", None, "https://x").translate("oi")

    with pytest.raises(TranslationError):
        run(go())


def test_mymemory_error_inside_200_response():
    body = {"responseStatus": 429, "responseDetails": "quota", "responseData": {"translatedText": ""}}

    async def go():
        async with client_with(lambda r: httpx.Response(200, json=body)) as c:
            await MyMemoryTranslator(c).translate("oi")

    with pytest.raises(TranslationError):
        run(go())


class Fake:
    def __init__(self, name, fail=False):
        self.name, self.fail, self.calls = name, fail, 0

    async def translate(self, text):
        self.calls += 1
        if self.fail:
            raise TranslationError("boom")
        return Translation(text=f"{self.name}:{text}", provider=self.name)


def test_fallback_used_when_primary_fails():
    tr = run(FallbackTranslator(Fake("a", fail=True), Fake("b")).translate("oi"))
    assert tr.provider == "b"


def test_cache_avoids_second_call():
    inner = Fake("a")
    cached = CachedTranslator(inner)

    async def go():
        await cached.translate("Bom  dia")
        await cached.translate("bom dia")

    run(go())
    assert inner.calls == 1


def test_mymemory_sends_email_when_configured():
    seen = {}

    def handler(request):
        seen.update(request.url.params)
        return httpx.Response(200, json={"responseStatus": 200, "responseData": {"translatedText": "Hi"}})

    async def go():
        async with client_with(handler) as c:
            return await MyMemoryTranslator(c, email="eu@exemplo.com").translate("Oi")

    assert run(go()).text == "Hi"
    assert seen["de"] == "eu@exemplo.com"


def test_errors_do_not_leak_url_or_email():
    async def go():
        async with client_with(lambda r: httpx.Response(429)) as c:
            await MyMemoryTranslator(c, email="eu@exemplo.com").translate("segredo")

    with pytest.raises(TranslationError) as info:
        run(go())
    message = str(info.value)
    assert message == "MyMemory: HTTP 429"
    assert "exemplo" not in message and "segredo" not in message


# ---------- Gemini ----------

from app.translators import GeminiTranslator, spans_from_pairs  # noqa: E402


def test_pick_model_prefers_stable_flash_lite_newest():
    models = [
        {"name": "models/gemini-9.0-pro", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-2.0-flash", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-2.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-3.0-flash-lite-preview", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/text-embedding-004", "supportedGenerationMethods": ["embedContent"]},
    ]
    assert GeminiTranslator.pick_model(models) == "gemini-2.5-flash-lite"


def test_pick_model_falls_back_to_flash():
    models = [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}]
    assert GeminiTranslator.pick_model(models) == "gemini-2.5-flash"


def test_spans_from_pairs_handles_repeated_words():
    src, tgt = "o gato e o cão", "the cat and the dog"
    spans = spans_from_pairs(src, tgt, [("o", "the"), ("gato", "cat"), ("e", "and"), ("o", "the"), ("cão", "dog")])
    assert [(src[a:b], tgt[c:d]) for (a, b), (c, d) in spans] == [
        ("o", "the"), ("gato", "cat"), ("e", "and"), ("o", "the"), ("cão", "dog")
    ]
    assert spans[3] == ((9, 10), (12, 15))  # o segundo "o" e o segundo "the"


def test_gemini_discovers_model_and_returns_alignment():
    calls = []

    def handler(request):
        calls.append(request)
        assert request.headers["x-goog-api-key"] == "k"
        assert "key=" not in str(request.url)  # chave nunca na URL
        if request.method == "GET":
            return httpx.Response(200, json={"models": [
                {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}
            ]})
        answer = '{"translation": "Good morning", "pairs": [["Bom", "Good"], ["dia", "morning"]]}'
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": answer}]}}]})

    async def go():
        async with client_with(handler) as c:
            g = GeminiTranslator(c, "k")
            first = await g.translate("Bom dia")
            await g.translate("Bom dia")  # o modelo descoberto fica guardado
            return first

    tr = run(go())
    assert tr.text == "Good morning" and tr.provider == "gemini"
    assert tr.alignment == [((0, 3), (0, 4)), ((4, 7), (5, 12))]
    assert [c.method for c in calls] == ["GET", "POST", "POST"]
    assert calls[1].url.path.endswith("/models/gemini-2.5-flash:generateContent")


def test_gemini_uses_configured_model_and_rejects_bad_json():
    def handler(request):
        assert request.method == "POST" and "meu-modelo" in request.url.path
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "não é json"}]}}]})

    async def go():
        async with client_with(handler) as c:
            await GeminiTranslator(c, "k", model="meu-modelo").translate("oi")

    with pytest.raises(TranslationError):
        run(go())


def test_fallback_chain_reports_all_errors():
    with pytest.raises(TranslationError) as info:
        run(FallbackTranslator(Fake("a", fail=True), Fake("b", fail=True)).translate("oi"))
    assert str(info.value) == "boom; boom"


def test_gemini_disables_thinking_and_falls_back_when_refused():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "thinkingConfig" in body["generationConfig"]:
            return httpx.Response(400, json={"error": {"message": "Unknown field"}})
        answer = '{"translation": "Hi", "pairs": []}'
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": answer}]}}]})

    async def go():
        async with client_with(handler) as c:
            g = GeminiTranslator(c, "k", model="m")
            await g.translate("Oi")
            await g.translate("Olá")  # não tenta de novo com thinkingConfig

    run(go())
    assert [("thinkingConfig" in b["generationConfig"]) for b in bodies] == [True, False, False]


def test_gemini_ignores_thought_parts():
    parts = [{"text": "pensando...", "thought": True}, {"text": '{"translation": "Hi"}'}]

    async def go():
        async with client_with(lambda r: httpx.Response(200, json={"candidates": [{"content": {"parts": parts}}]})) as c:
            return await GeminiTranslator(c, "k", model="m").translate("Oi")

    assert run(go()).text == "Hi"


def test_gemini_timeout_becomes_translation_error():
    def handler(request):
        raise httpx.ReadTimeout("lento", request=request)

    async def go():
        async with client_with(handler) as c:
            await GeminiTranslator(c, "k", model="m").translate("Oi")

    with pytest.raises(TranslationError, match="Gemini: ReadTimeout"):
        run(go())


# ---------- Groq ----------

from app.translators import GroqTranslator  # noqa: E402


def test_groq_pick_model_prefers_instant_and_skips_non_chat():
    models = [
        {"id": "whisper-large-v3", "active": True},
        {"id": "llama-guard-4-12b", "active": True},
        {"id": "deepseek-r1-distill-llama-70b", "active": True},
        {"id": "llama-3.3-70b-versatile", "active": True},
        {"id": "llama-3.1-8b-instant", "active": True},
        {"id": "llama-9.9-8b-instant", "active": False},
    ]
    assert GroqTranslator.pick_model(models) == "llama-3.1-8b-instant"


def test_groq_pick_model_falls_back_to_versatile():
    assert GroqTranslator.pick_model([{"id": "llama-3.3-70b-versatile"}]) == "llama-3.3-70b-versatile"


def test_groq_translate_sends_bearer_and_json_mode():
    seen = []

    def handler(request):
        seen.append(request)
        assert request.headers["Authorization"] == "Bearer k"
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "llama-3.1-8b-instant", "active": True}]})
        body = json.loads(request.content)
        assert body["response_format"] == {"type": "json_object"}
        assert body["messages"][1]["content"] == "<texto>Bom dia</texto>"
        answer = '{"translation": "Good morning", "pairs": [["Bom", "Good"], ["dia", "morning"]]}'
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})

    async def go():
        async with client_with(handler) as c:
            return await GroqTranslator(c, "k").translate("Bom dia")

    tr = run(go())
    assert tr.provider == "groq" and tr.text == "Good morning"
    assert tr.alignment == [((0, 3), (0, 4)), ((4, 7), (5, 12))]
    assert seen[1].url.path == "/openai/v1/chat/completions"


def test_groq_rate_limit_becomes_translation_error():
    async def go():
        async with client_with(lambda r: httpx.Response(429)) as c:
            await GroqTranslator(c, "k", model="m").translate("oi")

    with pytest.raises(TranslationError, match="Groq: HTTP 429"):
        run(go())
