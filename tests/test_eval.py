import asyncio
import json
from pathlib import Path

from app.translators import Translation, TranslationError, llm_instruction
from evals import run as ev

CASES = json.loads((Path(ev.__file__).parent / "casos.json").read_text(encoding="utf-8"))["casos"]
BY_ID = {c["id"]: c for c in CASES}


def test_score_accepts_idiom_and_rejects_literal():
    case = BY_ID["nao-estou-disposta"]
    assert ev.score(case, "I'm not in the mood today")
    assert not ev.score(case, "today I'm not willing")
    assert not ev.score(case, "I am tired")  # nem aceita, nem evita: não passa


def test_score_ignores_case_accents_and_curly_apostrophes():
    assert ev.score(BY_ID["on-my-way"], "Tô indo")
    assert ev.score(BY_ID["nao-to-a-fim"], "I DON’T FEEL LIKE IT today")


def test_score_requires_every_item_of_exige():
    case = BY_ID["bora-cafe"]
    assert ev.score(case, "Want to grab a coffee?")
    assert not ev.score(case, "Want to grab a drink?")


def test_cases_are_well_formed_and_not_in_the_prompt():
    prompts = ev.normalize(llm_instruction("pt-en") + llm_instruction("en-pt"))
    assert len({c["id"] for c in CASES}) == len(CASES)
    for c in CASES:
        assert c["direction"] in ("pt-en", "en-pt") and c["aceita"]
        # Se a frase estivesse na instrução, o modelo "colaria" a resposta
        assert ev.normalize(c["text"]) not in prompts, c["id"]


class Fake:
    name = "fake"

    def __init__(self, answers):
        self.answers = answers

    async def translate(self, text, direction="pt-en"):
        answer = self.answers[text]
        if isinstance(answer, Exception):
            raise answer
        return Translation(answer, "fake")


def test_run_model_and_markdown_report():
    cases = [BY_ID["nao-estou-disposta"], BY_ID["piece-of-cake"]]
    fake = Fake({
        "hoje não estou disposta": "I'm not in the mood today",
        "it's a piece of cake": TranslationError("x", reason="demorou demais"),
    })
    report = asyncio.run(ev.run_model("fake:m", fake, cases, delay=0))
    assert report.hits == 1 and report.errors == 1
    md = ev.markdown([report], cases)
    assert "| `fake:m` | **1/2** | 100% |" in md
    assert "✅ I'm not in the mood today" in md
    assert "❌ erro: demorou demais" in md
