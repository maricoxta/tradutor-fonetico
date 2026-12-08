"""Eval de tradução: roda evals/casos.json em todos os modelos disponíveis e compara.

    GROQ_API_KEY=... GEMINI_API_KEY=... uv run python -m evals.run
    EVAL_MODELS="groq:openai/gpt-oss-120b,gemini:auto"  (opcional: limita os modelos)

Para cada modelo, mede:
  - acerto: a tradução contém uma expressão aceita e nenhuma tradução literal (casos.json)
  - latência de cada chamada (mediana e pior caso)
  - falhas: resposta fora do formato JSON, erro HTTP, tempo esgotado
  - alinhamento: % das palavras em inglês ligadas a um trecho em português (tabela da página)

Gera uma tabela em Markdown (no resumo do GitHub Actions, se rodar lá) e um JSON
com cada tradução, para conferir os casos à mão. Os textos são só as frases do eval:
nenhum dado de usuário passa por aqui.
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

from app.main import build_response
from app.translators import GeminiTranslator, GroqTranslator, TranslationError, Translator

HERE = Path(__file__).parent
# Pausa entre chamadas, para ficar dentro do limite por minuto do plano gratuito
DELAY = {"groq": 3.0, "gemini": 5.0}
MAX_RETRIES = 3


# ---------- pontuação ----------

def normalize(text: str) -> str:
    """Minúsculas, sem acentos e com apóstrofo reto: "Tô" == "to", "I’m" == "i'm"."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))


def score(case: dict, translation: str) -> bool:
    t = normalize(translation)
    if any(normalize(bad) in t for bad in case.get("evita", [])):
        return False
    if not all(normalize(req) in t for req in case.get("exige", [])):
        return False
    return any(normalize(ok) in t for ok in case["aceita"])


# ---------- execução ----------

@dataclass
class Outcome:
    case: str
    text: str
    translation: str | None
    ok: bool
    seconds: float
    alignment: float | None = None  # fração das palavras em inglês com par em português
    error: str | None = None


@dataclass
class ModelReport:
    model: str
    outcomes: list[Outcome] = field(default_factory=list)

    @property
    def hits(self) -> int:
        return sum(o.ok for o in self.outcomes)

    @property
    def errors(self) -> int:
        return sum(o.error is not None for o in self.outcomes)

    def latency(self) -> tuple[float, float]:
        times = [o.seconds for o in self.outcomes if o.error is None]
        return (statistics.median(times), max(times)) if times else (0.0, 0.0)

    def alignment(self) -> float:
        values = [o.alignment for o in self.outcomes if o.alignment is not None]
        return statistics.mean(values) if values else 0.0


async def translate_with_retry(translator: Translator, text: str, direction: str):
    for attempt in range(MAX_RETRIES + 1):
        try:
            return await translator.translate(text, direction)
        except TranslationError as exc:
            if exc.status != 429 or attempt == MAX_RETRIES:
                raise
            wait = exc.retry_after or 20.0
            print(f"    limite de uso (429): esperando {wait:.0f} s", flush=True)
            await asyncio.sleep(wait)


async def run_model(label: str, translator: Translator, cases: list[dict], delay: float) -> ModelReport:
    report = ModelReport(label)
    print(f"\n== {label}", flush=True)
    for case in cases:
        started = time.perf_counter()
        try:
            tr = await translate_with_retry(translator, case["text"], case["direction"])
        except TranslationError as exc:
            seconds = time.perf_counter() - started
            report.outcomes.append(Outcome(case["id"], case["text"], None, False, seconds, error=exc.reason))
            print(f"  ✗ {case['id']}: erro ({exc.reason})", flush=True)
        else:
            seconds = time.perf_counter() - started
            words = build_response(case["text"], tr, case["direction"]).words
            aligned = sum(w.pt is not None for w in words) / len(words) if words else 0.0
            ok = score(case, tr.text)
            report.outcomes.append(Outcome(case["id"], case["text"], tr.text, ok, seconds, aligned))
            print(f"  {'✓' if ok else '✗'} {case['id']}: {tr.text!r} ({seconds:.1f} s)", flush=True)
        await asyncio.sleep(delay)
    return report


async def discover_models(client: httpx.AsyncClient) -> list[tuple[str, Translator, float]]:
    """Todos os modelos de conversa do Groq + o Gemini escolhido automaticamente."""
    targets: list[tuple[str, Translator, float]] = []
    if key := os.getenv("GROQ_API_KEY", "").strip():
        resp = await client.get(f"{GroqTranslator.BASE}/models", headers={"Authorization": f"Bearer {key}"})
        resp.raise_for_status()
        for model in GroqTranslator.chat_models(resp.json().get("data", [])):
            targets.append((f"groq:{model}", GroqTranslator(client, key, model), DELAY["groq"]))
    if key := os.getenv("GEMINI_API_KEY", "").strip():
        gemini = GeminiTranslator(client, key, os.getenv("GEMINI_MODEL", "").strip() or None)
        try:
            label = f"gemini:{await gemini.model()}"
        except TranslationError as exc:
            print(f"Gemini: não consegui escolher o modelo ({exc.reason})")
        else:
            targets.append((label, gemini, DELAY["gemini"]))

    if only := os.getenv("EVAL_MODELS", "").strip():
        wanted = {w.strip() for w in only.split(",")}
        targets = [t for t in targets if t[0] in wanted or f"{t[0].split(':')[0]}:auto" in wanted]
    return targets


# ---------- relatório ----------

def markdown(reports: list[ModelReport], cases: list[dict]) -> str:
    n = len(cases)
    lines = [
        f"## Eval de tradução ({n} casos)",
        "",
        "| Modelo | Acertos | Qualidade (acertos/respondidas) | Latência mediana | Pior latência | Erros | Alinhamento |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sorted(reports, key=lambda r: (-r.hits, r.latency()[0])):
        med, worst = r.latency()
        answered = n - r.errors
        quality = f"{r.hits / answered:.0%}" if answered else "-"
        lines.append(f"| `{r.model}` | **{r.hits}/{n}** | {quality} | {med:.1f} s | {worst:.1f} s | {r.errors} | {r.alignment():.0%} |")

    lines += ["", "Acertos mede o resultado de ponta a ponta. Qualidade separa a tradução da "
              "confiabilidade: ignora as chamadas que deram erro (limite de uso, HTTP, tempo). "
              "A latência inclui as esperas por limite de uso (429).",
              "", "### Caso a caso", "", "| Caso | " + " | ".join(f"`{r.model}`" for r in reports) + " |",
              "|---|" + "---|" * len(reports)]
    for i, case in enumerate(cases):
        cells = []
        for r in reports:
            o = r.outcomes[i]
            text = o.translation if o.error is None else f"erro: {o.error}"
            cells.append(f"{'✅' if o.ok else '❌'} {text}".replace("|", "\\|"))
        lines.append(f"| {case['text']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


async def main() -> int:
    cases = json.loads((HERE / "casos.json").read_text(encoding="utf-8"))["casos"]
    async with httpx.AsyncClient(timeout=10) as client:
        targets = await discover_models(client)
        if not targets:
            print("Nenhum modelo: defina GROQ_API_KEY e/ou GEMINI_API_KEY.", file=sys.stderr)
            return 1
        print("Modelos:", ", ".join(t[0] for t in targets))
        reports = [await run_model(label, tr, cases, delay) for label, tr, delay in targets]

    report_md = markdown(reports, cases)
    print("\n" + report_md)
    out = HERE / "resultados"
    out.mkdir(exist_ok=True)
    (out / "resultado.md").write_text(report_md, encoding="utf-8")
    (out / "resultado.json").write_text(
        json.dumps([{"model": r.model, "outcomes": [asdict(o) for o in r.outcomes]} for r in reports],
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report_md)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
