"""API e frontend do Tradutor Fonético.

    POST /api/translate  {"text": "bom dia", "direction": "pt-en"}  -> tradução + IPA + pronúncia
                         {"text": "good morning", "direction": "en-pt"}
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
    CachedTranslator,
    Direction,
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
    direction: Direction = Field(
        "pt-en",
        description="pt-en: digita em português, recebe inglês. en-pt: digita em inglês, recebe "
        "português. Nos dois casos, a fonética é sempre do texto em inglês.",
    )


class WordOut(BaseModel):
    en: str
    pt: str | None = Field(None, description="Trecho em português alinhado (provedores de IA)")
    ipa: str | None = None
    pron: str | None = None
    group: int = Field(
        description="Palavras seguidas com o mesmo número vêm do mesmo trecho em português "
        "(ex.: 'Where is' <- 'Onde fica')"
    )


class TranslateResponse(BaseModel):
    source: str
    translation: str
    direction: Direction
    english: str = Field(description="O texto em inglês (a tradução em pt-en, o próprio texto em en-pt)")
    provider: str
    ipa: str
    pron: str
    words: list[WordOut]
    unknown: list[str] = Field(description="Palavras fora do CMUdict, sem fonética")
    server_ms: int = Field(0, description="Tempo gasto no servidor (inclui a chamada ao provedor)")
    cached: bool = Field(False, description="Veio do cache, sem chamar o provedor")
    skipped: list[str] = Field(default_factory=list, description="Provedores que falharam ou foram pulados antes")


# ---------- montagem da resposta ----------

def build_response(source: str, tr: Translation, direction: Direction = "pt-en") -> TranslateResponse:
    # A fonética é sempre do inglês. Em pt-en, o inglês é a tradução (lado 1 de cada
    # par do alinhamento); em en-pt, é o texto digitado (lado 0).
    if direction == "pt-en":
        english, portuguese, en_side = tr.text, source, 1
    else:
        english, portuguese, en_side = source, tr.text, 0
    pt_side = 1 - en_side

    words: list[WordOut] = []
    unknown: list[str] = []
    group, last_key = -1, None
    for word, start, end in phonetics.tokenize(english):
        info = phonetics.lookup(word)
        if info is None:
            unknown.append(word)
        # Quais pares do alinhamento cobrem esta palavra em inglês?
        hits = [
            i for i, pair in enumerate(tr.alignment)
            if pair[en_side][0] < end and start < pair[en_side][1]
        ]
        # Palavras seguidas cobertas pelos mesmos pares formam um grupo.
        # Sem alinhamento (hits vazio), cada palavra é um grupo próprio.
        key = tuple(hits) or None
        if key is None or key != last_key:
            group += 1
        last_key = key
        pt_parts = [portuguese[slice(*tr.alignment[i][pt_side])] for i in hits]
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
        direction=direction,
        english=english,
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
    # Na Vercel o app fica atrás de um proxy, que informa o IP real neste cabeçalho.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "desconhecido"


# ---------- ciclo de vida ----------

def build_translator(client: httpx.AsyncClient) -> Translator:
    """Monta a cadeia de provedores conforme as chaves configuradas:
    Groq -> Groq (2º modelo) -> Gemini -> MyMemory (a MyMemory está sempre no fim)."""
    chain: list[Translator] = []

    if groq_key := os.getenv("GROQ_API_KEY", "").strip():
        primary = os.getenv("GROQ_MODEL", "").strip() or None
        chain.append(GroqTranslator(client, groq_key, primary))
        # Reserva: um 2º modelo do Groq antes do Gemini. No eval, o Gemini levou de 5 a
        # 13 s; o 2º modelo do Groq, menos de 1 s. GROQ_FALLBACK_MODEL=off desliga.
        reserve = os.getenv("GROQ_FALLBACK_MODEL", "").strip()
        if reserve.lower() != "off":
            chain.append(GroqTranslator(client, groq_key, reserve or None, reserve=True, avoid=primary))

    if gemini_key := os.getenv("GEMINI_API_KEY", "").strip():
        chain.append(GeminiTranslator(client, gemini_key, os.getenv("GEMINI_MODEL", "").strip() or None))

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


app = FastAPI(title="Tradutor Fonético", version="1.2.0", lifespan=lifespan)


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
    started = time.perf_counter()
    try:
        tr = await translator.translate(text, body.direction)
    except TranslationError as exc:
        log.error("Tradução falhou: %s", exc)
        # O motivo (ex.: "Groq: limite de uso atingido · Gemini: demorou demais") não tem
        # dados sensíveis e ajuda quem usa a entender a falha sem abrir o log.
        raise HTTPException(502, f"Não consegui traduzir agora ({exc.reason}). Tente de novo em alguns segundos.") from exc
    resp = build_response(text, tr, body.direction)
    resp.server_ms = round((time.perf_counter() - started) * 1000)
    resp.cached, resp.skipped = tr.cached, tr.skipped
    # Uma linha por tradução, sem o texto: dá para medir latência e provedor no log
    log.info("traduziu %s via %s em %d ms%s%s", body.direction, tr.provider, resp.server_ms,
             " (cache)" if tr.cached else "", f" | pulou: {'; '.join(tr.skipped)}" if tr.skipped else "")
    return resp


# Por último: tudo que não é /api vai para os arquivos estáticos.
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
