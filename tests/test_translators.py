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
