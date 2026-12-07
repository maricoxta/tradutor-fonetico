"""Clientes das APIs de tradução.

Uma API de tradução é só um endereço HTTP: enviamos o texto (requisição) e
recebemos JSON com a tradução (resposta). Cada provedor tem seu formato, então
cada um ganha uma classe com o mesmo método `translate`, e o resto do app não
precisa saber qual está em uso.

    AzureTranslator   -> principal (plano F0 gratuito, devolve alinhamento palavra a palavra)
    MyMemoryTranslator -> reserva sem chave (gratuita, cota diária pequena)
    FallbackTranslator -> tenta o principal e, se falhar, usa a reserva
    CachedTranslator   -> evita pagar/gastar cota duas vezes pelo mesmo texto
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Protocol

import httpx

log = logging.getLogger(__name__)

Span = tuple[int, int]  # (início, fim exclusivo) em caracteres


class TranslationError(Exception):
    """O provedor não conseguiu traduzir (rede, cota, chave inválida...)."""


def describe(exc: Exception) -> str:
    """Resumo do erro SEM a URL: a URL pode carregar dados pessoais (e-mail) ou
    o texto do usuário, que não devem ir para o log."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, httpx.HTTPError):
        return type(exc).__name__  # ex.: ConnectTimeout
    return f"resposta inesperada ({type(exc).__name__})"


@dataclass(frozen=True)
class Translation:
    text: str
    provider: str
    # Pares (trecho em português, trecho em inglês) quando o provedor informa
    alignment: list[tuple[Span, Span]] = field(default_factory=list)


class Translator(Protocol):
    name: str

    async def translate(self, text: str) -> Translation: ...


def parse_azure_alignment(proj: str) -> list[tuple[Span, Span]]:
    """Converte "0:2-0:4 4:8-6:10" (índices inclusivos) em spans exclusivos."""
    pairs = []
    for item in proj.split():
        src, tgt = item.split("-")
        s0, s1 = (int(x) for x in src.split(":"))
        t0, t1 = (int(x) for x in tgt.split(":"))
        pairs.append(((s0, s1 + 1), (t0, t1 + 1)))
    return pairs


class AzureTranslator:
    name = "azure"

    def __init__(self, client: httpx.AsyncClient, key: str, region: str | None, endpoint: str):
        self._client = client
        self._endpoint = endpoint.rstrip("/")
        self._headers = {"Ocp-Apim-Subscription-Key": key, "Content-Type": "application/json"}
        if region:
            self._headers["Ocp-Apim-Subscription-Region"] = region

    async def translate(self, text: str) -> Translation:
        try:
            resp = await self._client.post(
                f"{self._endpoint}/translate",
                params={"api-version": "3.0", "from": "pt", "to": "en", "includeAlignment": "true"},
                headers=self._headers,
                json=[{"Text": text}],
            )
            resp.raise_for_status()
            result = resp.json()[0]["translations"][0]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise TranslationError(f"Azure: {describe(exc)}") from exc

        proj = (result.get("alignment") or {}).get("proj", "")
        return Translation(
            text=result["text"],
            provider=self.name,
            alignment=parse_azure_alignment(proj) if proj else [],
        )


class MyMemoryTranslator:
    name = "mymemory"
    URL = "https://api.mymemory.translated.net/get"

    def __init__(self, client: httpx.AsyncClient, email: str | None = None):
        self._client = client
        # Sem e-mail, a cota (~5 mil caracteres/dia) é por IP. Em hospedagens com IP
        # compartilhado (Render), ela costuma já estar esgotada por outros apps -> 429.
        # Com o parâmetro "de", a cota passa a ser deste e-mail: 50 mil caracteres/dia.
        self._email = email

    async def translate(self, text: str) -> Translation:
        params = {"q": text, "langpair": "pt-BR|en"}
        if self._email:
            params["de"] = self._email
        try:
            resp = await self._client.get(self.URL, params=params)
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise TranslationError(f"MyMemory: {describe(exc)}") from exc

        # A MyMemory responde HTTP 200 mesmo com erro; o status real vem no corpo.
        if int(data.get("responseStatus", 0)) != 200:
            raise TranslationError(f"MyMemory: {data.get('responseDetails', 'erro desconhecido')}")
        translated = data["responseData"]["translatedText"]
        if translated.upper().startswith("MYMEMORY WARNING"):
            raise TranslationError("MyMemory: cota diária esgotada")
        return Translation(text=translated, provider=self.name)


class FallbackTranslator:
    def __init__(self, primary: Translator, fallback: Translator):
        self._primary, self._fallback = primary, fallback
        self.name = primary.name

    async def translate(self, text: str) -> Translation:
        try:
            return await self._primary.translate(text)
        except TranslationError as exc:
            log.warning("Provedor principal falhou, usando reserva: %s", exc)
            return await self._fallback.translate(text)


class CachedTranslator:
    """Cache LRU em memória. Simples e suficiente para uma instância só."""

    def __init__(self, inner: Translator, maxsize: int = 512):
        self._inner, self._maxsize = inner, maxsize
        self._cache: OrderedDict[str, Translation] = OrderedDict()
        self.name = inner.name

    async def translate(self, text: str) -> Translation:
        key = " ".join(text.split()).lower()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        result = await self._inner.translate(text)
        self._cache[key] = result
        if len(self._cache) > self._maxsize:
            self._cache.popitem(last=False)
        return result
