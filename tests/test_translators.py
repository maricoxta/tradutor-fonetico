import json
import asyncio

import httpx
import pytest

from app.translators import (
    CachedTranslator,
    FallbackTranslator,
    MyMemoryTranslator,
    Translation,
    TranslationError,
)


def run(coro):
    return asyncio.run(coro)


def client_with(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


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

    async def translate(self, text, direction="pt-en"):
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
    assert info.value.reason == "a: resposta inválida · b: resposta inválida"


def test_gemini_thinking_ladder_until_accepted():
    sent = []

    def handler(request):
        cfg = json.loads(request.content)["generationConfig"].get("thinkingConfig")
        sent.append(cfg)
        if cfg is not None and cfg != {"thinkingLevel": "minimal"}:
            return httpx.Response(400, json={"error": {"message": "Unknown field"}})
        answer = '{"translation": "Hi", "pairs": []}'
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": answer}]}}]})

    async def go():
        async with client_with(handler) as c:
            g = GeminiTranslator(c, "k", model="m")
            await g.translate("Oi")
            await g.translate("Olá")  # já começa pela opção aceita

    run(go())
    assert sent == [{"thinkingBudget": 0}, {"thinkingLevel": "minimal"}, {"thinkingLevel": "minimal"}]


def test_gemini_gives_up_thinking_config_when_all_refused():
    sent = []

    def handler(request):
        cfg = json.loads(request.content)["generationConfig"].get("thinkingConfig")
        sent.append(cfg)
        if cfg is not None:
            return httpx.Response(400)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"translation": "Hi"}'}]}}]})

    async def go():
        async with client_with(handler) as c:
            return await GeminiTranslator(c, "k", model="m").translate("Oi")

    assert run(go()).text == "Hi"
    assert sent[-1] is None and len(sent) == 4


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


def test_groq_pick_model_prefers_versatile_and_skips_non_chat():
    models = [
        {"id": "whisper-large-v3", "active": True},
        {"id": "llama-guard-4-12b", "active": True},
        {"id": "deepseek-r1-distill-llama-70b", "active": True},
        {"id": "llama-3.3-70b-versatile", "active": True},
        {"id": "llama-3.1-8b-instant", "active": True},
        {"id": "llama-9.9-8b-instant", "active": False},
    ]
    assert GroqTranslator.pick_model(models) == "llama-3.3-70b-versatile"


def test_groq_pick_model_falls_back_to_instant():
    assert GroqTranslator.pick_model([{"id": "llama-3.1-8b-instant"}]) == "llama-3.1-8b-instant"


def test_groq_pick_model_prefers_biggest_in_family():
    # Lista real de uma conta (dez/2026): sem versatile/instant
    models = [{"id": i} for i in ("allam-2-7b", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b")]
    assert GroqTranslator.pick_model(models) == "openai/gpt-oss-120b"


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



def test_cache_separates_directions():
    inner = Fake("a")
    cached = CachedTranslator(inner)

    async def go():
        await cached.translate("no", "pt-en")
        await cached.translate("no", "en-pt")  # mesma palavra, outro sentido: não pode vir do cache

    run(go())
    assert inner.calls == 2


def test_mymemory_langpair_follows_direction():
    seen = {}

    def handler(request):
        seen.update(request.url.params)
        return httpx.Response(200, json={"responseStatus": 200, "responseData": {"translatedText": "Bom dia"}})

    async def go():
        async with client_with(handler) as c:
            return await MyMemoryTranslator(c).translate("Good morning", "en-pt")

    run(go())
    assert seen["langpair"] == "en|pt-BR"


def test_llm_instruction_names_both_languages_in_order():
    from app.translators import llm_instruction

    assert "de inglês americano para português do Brasil" in llm_instruction("en-pt")
    assert "de português do Brasil para inglês americano" in llm_instruction("pt-en")


def test_llm_instruction_asks_for_idiomatic_translation_in_each_direction():
    from app.translators import llm_instruction

    assert "I'm starving" in llm_instruction("pt-en")
    assert "chovendo canivete" in llm_instruction("en-pt")
    assert "sem acentos" in llm_instruction("pt-en")


def test_groq_sends_direction_in_instruction():
    def handler(request):
        body = json.loads(request.content)
        assert "de inglês americano para português do Brasil" in body["messages"][0]["content"]
        answer = '{"translation": "Bom dia", "pairs": [["Good", "Bom"], ["morning", "dia"]]}'
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})

    async def go():
        async with client_with(handler) as c:
            return await GroqTranslator(c, "k", model="m").translate("Good morning", "en-pt")

    tr = run(go())
    assert tr.text == "Bom dia"
    assert tr.alignment == [((0, 4), (0, 3)), ((5, 12), (4, 7))]



# ---------- erros com motivo e pausa por limite de uso ----------

class Limited:
    """Provedor que responde 429 com Retry-After, como um plano gratuito no limite."""

    def __init__(self, name, retry_after=None):
        self.name, self.retry_after, self.calls = name, retry_after, 0

    async def translate(self, text, direction="pt-en"):
        self.calls += 1
        raise TranslationError(f"{self.name}: HTTP 429", reason="limite de uso atingido",
                               status=429, retry_after=self.retry_after)


def test_rate_limited_provider_is_paused_then_retried():
    now = [100.0]
    groq, backup = Limited("groq", retry_after=10), Fake("gemini")
    chain = FallbackTranslator(groq, backup, clock=lambda: now[0])

    run(chain.translate("um"))
    run(chain.translate("dois"))  # dentro dos 10 s: o Groq nem é chamado
    assert (groq.calls, backup.calls) == (1, 2)

    now[0] += 11  # passou o Retry-After: volta a tentar
    run(chain.translate("três"))
    assert groq.calls == 2


def test_pause_shows_in_reason_and_defaults_to_30s():
    now = [0.0]
    chain = FallbackTranslator(Limited("groq"), Fake("gemini", fail=True), clock=lambda: now[0])
    with pytest.raises(TranslationError) as first:
        run(chain.translate("um"))
    assert first.value.reason == "Groq: limite de uso atingido · Gemini: resposta inválida"

    now[0] += 5
    with pytest.raises(TranslationError) as second:
        run(chain.translate("dois"))
    assert second.value.reason.startswith("Groq: em pausa por limite de uso (mais 25 s)")


def test_provider_error_reads_status_and_retry_after():
    async def go():
        async with client_with(lambda r: httpx.Response(429, headers={"retry-after": "7"})) as c:
            await GroqTranslator(c, "k", model="m").translate("oi")

    with pytest.raises(TranslationError) as info:
        run(go())
    assert (info.value.status, info.value.retry_after, info.value.reason) == (429, 7.0, "limite de uso atingido")


def test_timeout_reason_is_friendly():
    def handler(request):
        raise httpx.ReadTimeout("lento", request=request)

    async def go():
        async with client_with(handler) as c:
            await GeminiTranslator(c, "k", model="m").translate("oi")

    with pytest.raises(TranslationError) as info:
        run(go())
    assert info.value.reason == "demorou demais"



def test_success_after_failure_lists_skipped_providers():
    tr = run(FallbackTranslator(Limited("groq"), Fake("gemini")).translate("oi"))
    assert tr.provider == "gemini"
    assert tr.skipped == ["Groq: limite de uso atingido"]


def test_cache_hit_is_flagged():
    cached = CachedTranslator(Fake("a"))
    first = run(cached.translate("oi"))
    second = run(cached.translate("oi"))
    assert (first.cached, second.cached) == (False, True)



def test_groq_pick_model_by_family_when_names_change():
    models = [
        {"id": "whisper-large-v4"},
        {"id": "openai/gpt-oss-120b"},
        {"id": "meta-llama/llama-5-scout-instruct"},
        {"id": "qwen/qwen4-32b"},
    ]
    assert GroqTranslator.pick_model(models) == "meta-llama/llama-5-scout-instruct"
    assert GroqTranslator.pick_model([{"id": "qwen/qwen4-32b"}, {"id": "openai/gpt-oss-120b"}]) == "openai/gpt-oss-120b"
    assert GroqTranslator.pick_model([{"id": "novo-modelo-x"}]) == "novo-modelo-x"
    assert GroqTranslator.pick_model([{"id": "whisper-large-v4"}]) is None


# ---------- Groq: modelo reserva ----------

ACCOUNT = [{"id": i} for i in ("allam-2-7b", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b")]


def test_groq_reserve_is_second_best_and_avoids_fixed_primary():
    assert GroqTranslator.rank_models(ACCOUNT)[:2] == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    assert GroqTranslator.pick_reserve(ACCOUNT) == "openai/gpt-oss-20b"
    # Principal fixado em GROQ_MODEL: a reserva é o melhor dos outros
    assert GroqTranslator.pick_reserve(ACCOUNT, avoid="openai/gpt-oss-20b") == "openai/gpt-oss-120b"
    assert GroqTranslator.pick_reserve([{"id": "openai/gpt-oss-120b"}]) is None


def test_groq_reserve_without_second_model_fails_fast():
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-120b"}]})

    async def go():
        async with client_with(handler) as client:
            reserve = GroqTranslator(client, "k", reserve=True)
            for _ in range(2):
                with pytest.raises(TranslationError) as info:
                    await reserve.translate("oi")
                assert info.value.reason == "sem modelo reserva"
    run(go())
    assert calls == ["/openai/v1/models"]  # a 2ª tentativa nem chama a API


def test_429_on_primary_groq_model_does_not_pause_the_reserve():
    used = []

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": ACCOUNT})
        model = json.loads(request.content)["model"]
        used.append(model)
        if model == "openai/gpt-oss-120b":
            return httpx.Response(429, headers={"retry-after": "60"})
        answer = {"translation": "good morning", "pairs": [["bom dia", "good morning"]]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answer)}}]})

    async def go():
        async with client_with(handler) as client:
            chain = FallbackTranslator(GroqTranslator(client, "k"), GroqTranslator(client, "k", reserve=True))
            first = await chain.translate("bom dia")
            second = await chain.translate("bom dia")
        return first, second
    first, second = run(go())
    assert first.provider == second.provider == "groq-reserva"
    assert first.skipped == ["Groq: limite de uso atingido"]
    assert second.skipped[0].startswith("Groq: em pausa")  # só o principal ficou em pausa
    assert used == ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "openai/gpt-oss-20b"]
