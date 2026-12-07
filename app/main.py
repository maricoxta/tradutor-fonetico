"""API e frontend do Tradutor Fonético.

    POST /api/translate  {"text": "bom dia"}  -> tradução + IPA + pronúncia
    GET  /api/health                          -> status e provedor em uso
    GET  /                                     -> página web (app/static)
"""

from __future__ import annotations

import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import phonetics
from app.translators import (
    AzureTranslator,
    CachedTranslator,
    FallbackTranslator,
    GeminiTranslator,
    GroqTranslator,
    MyMemoryTranslator,
    Translation,
    TranslationError,
    Translator,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("tradutor")
# O httpx registra cada URL chamada em nível INFO, incluindo parâmetros como o
# e-mail da MyMemory e o texto do usuário. Só avisos e erros dele vão para o log.
logging.getLogger("httpx").setLevel(logging.WARNING)

MAX_CHARS = 300


# ---------- modelos (contrato da API) ----------

class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS, examples=["Bom dia, tudo bem?"])


class WordOut(BaseModel):
    en: str
    pt: str | None = Field(None, description="Trecho em português alinhado (Gemini e Azure)")
    ipa: str | None = None
    pron: str | None = None
    group: int = Field(
        description="Palavras seguidas com o mesmo número vêm do mesmo trecho em português "
        "(ex.: 'Where is' <- 'Onde fica')"
    )


class TranslateResponse(BaseModel):
    source: str
    translation: str
    provider: str
    ipa: str
    pron: str
    words: list[WordOut]
    unknown: list[str] = Field(description="Palavras fora do CMUdict, sem fonética")


# ---------- montagem da resposta ----------

def build_response(source: str, tr: Translation) -> TranslateResponse:
    words: list[WordOut] = []
    unknown: list[str] = []
    group, last_key = -1, None
    for word, start, end in phonetics.tokenize(tr.text):
        info = phonetics.lookup(word)
        if info is None:
            unknown.append(word)
        # Quais pares do alinhamento cobrem esta palavra em inglês?
        hits = [
            i for i, (_, (t0, t1)) in enumerate(tr.alignment)
            if t0 < end and start < t1
        ]
        # Palavras seguidas cobertas pelos mesmos pares formam um grupo.
        # Sem alinhamento (hits vazio), cada palavra é um grupo próprio.
        key = tuple(hits) or None
        if key is None or key != last_key:
            group += 1
        last_key = key
        pt_parts = [source[slice(*tr.alignment[i][0])] for i in hits]
        words.append(WordOut(
            en=word,
            pt=" ".join(dict.fromkeys(pt_parts)) or None,
            ipa=info.ipa if info else None,
            pron=info.pron if info else None,
            group=group,
        ))

    return TranslateResponse(
        source=source,
        translation=tr.text,
        provider=tr.provider,
        ipa=" ".join(w.ipa or "?" for w in words),
        pron=" ".join(w.pron or w.en for w in words),
        words=words,
        unknown=unknown,
    )


# ---------- limite simples por IP (protege a cota gratuita) ----------

class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> bool:
        now = time.monotonic()
        hits = self._hits[key]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= self.per_minute:
            return False
        hits.append(now)
        return True


def client_ip(request: Request) -> str:
    # No Render o app fica atrás de um proxy, que informa o IP real neste cabeçalho.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "desconhecido"


# ---------- ciclo de vida ----------

def build_translator(client: httpx.AsyncClient) -> Translator:
    """Monta a cadeia de provedores conforme as chaves configuradas:
    Groq -> Gemini -> Azure -> MyMemory (a MyMemory está sempre no fim, como reserva)."""
    chain: list[Translator] = []

    if groq_key := os.getenv("GROQ_API_KEY", "").strip():
        chain.append(GroqTranslator(client, groq_key, os.getenv("GROQ_MODEL", "").strip() or None))

    if gemini_key := os.getenv("GEMINI_API_KEY", "").strip():
        chain.append(GeminiTranslator(client, gemini_key, os.getenv("GEMINI_MODEL", "").strip() or None))

    if azure_key := os.getenv("AZURE_TRANSLATOR_KEY", "").strip():
        chain.append(AzureTranslator(
            client,
            key=azure_key,
            region=os.getenv("AZURE_TRANSLATOR_REGION", "").strip() or None,
            endpoint=os.getenv("AZURE_TRANSLATOR_ENDPOINT", "https://api.cognitive.microsofttranslator.com"),
        ))

    email = os.getenv("MYMEMORY_EMAIL", "").strip() or None
    chain.append(MyMemoryTranslator(client, email=email))

    log.info("Provedores, em ordem: %s", " -> ".join(t.name for t in chain))
    return CachedTranslator(chain[0] if len(chain) == 1 else FallbackTranslator(*chain))


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with httpx.AsyncClient(timeout=10) as client:
        app.state.translator = build_translator(client)
        app.state.limiter = RateLimiter(int(os.getenv("RATE_LIMIT_PER_MINUTE", "30")))
        phonetics.lookup("warmup")  # carrega o CMUdict antes da primeira requisição
        yield


app = FastAPI(title="Tradutor Fonético", version="1.0.0", lifespan=lifespan)


def get_translator(request: Request) -> Translator:
    return request.app.state.translator


@app.get("/api/health")
async def health(translator: Translator = Depends(get_translator)):
    return {"status": "ok", "provider": translator.name}


@app.post("/api/translate", response_model=TranslateResponse)
async def translate(
    body: TranslateRequest,
    request: Request,
    translator: Translator = Depends(get_translator),
):
    if not request.app.state.limiter.check(client_ip(request)):
        raise HTTPException(429, "Muitas traduções seguidas. Espere um minuto.")
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "Texto vazio.")
    try:
        tr = await translator.translate(text)
    except TranslationError as exc:
        log.error("Tradução falhou: %s", exc)
        raise HTTPException(502, "Serviço de tradução indisponível. Tente de novo.") from exc
    return build_response(text, tr)


# Por último: tudo que não é /api vai para os arquivos estáticos.
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
