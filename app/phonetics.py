"""Fonética do inglês a partir do CMUdict.

Pipeline por palavra:
    palavra -> fonemas ARPAbet (CMUdict) -> sílabas -> IPA  e  pronúncia aportuguesada

Tudo é offline e determinístico: a mesma palavra sempre gera a mesma saída,
o que torna essa etapa fácil de testar (ao contrário de pedir a um LLM).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import cmudict

VOWELS = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER",
    "EY", "IH", "IY", "OW", "OY", "UH", "UW",
}

# Ataques (início de sílaba) permitidos com mais de uma consoante.
# Usado para dividir sílabas pelo princípio do "ataque máximo".
_LEGAL_ONSETS = {
    tuple(o.split())
    for o in (
        "P R", "B R", "T R", "D R", "K R", "G R", "F R", "TH R", "SH R",
        "P L", "B L", "K L", "G L", "F L", "S L",
        "S P", "S T", "S K", "S M", "S N", "S W", "S F",
        "K W", "G W", "T W", "D W", "TH W", "S K W",
        "P Y", "B Y", "K Y", "F Y", "M Y", "V Y", "HH Y",
        "S P R", "S T R", "S K R", "S P L",
    )
}

IPA = {
    "AA": "ɑ", "AE": "æ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ",
    "EY": "eɪ", "IH": "ɪ", "IY": "i", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "u",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h",
    "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p",
    "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ",
}

# Vogais "como se lê": (tônica, átona)
PT_VOWELS = {
    "AA": ("á", "a"), "AE": ("é", "é"), "AH": ("â", "a"), "AO": ("ó", "ó"),
    "AW": ("áu", "au"), "AY": ("ái", "ai"), "EH": ("é", "e"), "ER": ("êr", "er"),
    "EY": ("êi", "ei"), "IH": ("í", "i"), "IY": ("í", "i"), "OW": ("ôu", "ou"),
    "OY": ("ói", "ói"), "UH": ("ú", "u"), "UW": ("ú", "u"),
}

# Consoantes "como se lê". Convenções (explicadas na legenda da página):
#   rr = h do inglês (house)    r = r do inglês, língua enrolada
#   th = θ (think)              dh = ð (this)
PT_CONSONANTS = {
    "B": "b", "CH": "tch", "D": "d", "DH": "dh", "F": "f", "G": "g", "HH": "rr",
    "JH": "dj", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ng", "P": "p",
    "R": "r", "S": "s", "SH": "ch", "T": "t", "TH": "th", "V": "v", "W": "u",
    "Y": "i", "Z": "z", "ZH": "j",
}

_FRONT = ("IY", "IH", "EY", "EH")  # depois de G, pedem "gu" (gi -> "gui")

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


@dataclass(frozen=True)
class Phoneme:
    symbol: str      # ARPAbet sem o dígito de tonicidade, ex.: "AO"
    stress: int | None  # 0, 1, 2 para vogais; None para consoantes

    @property
    def is_vowel(self) -> bool:
        return self.stress is not None


@dataclass(frozen=True)
class WordPhonetics:
    word: str
    arpabet: str
    ipa: str
    pron: str


@lru_cache(maxsize=1)
def _dictionary() -> dict[str, list[list[str]]]:
    return cmudict.dict()


def parse(arpabet: list[str]) -> list[Phoneme]:
    out = []
    for p in arpabet:
        if p[-1].isdigit():
            out.append(Phoneme(p[:-1], int(p[-1])))
        else:
            out.append(Phoneme(p, None))
    return out


def syllabify(phonemes: list[Phoneme]) -> list[list[Phoneme]]:
    """Divide em sílabas: cada vogal é um núcleo; consoantes entre vogais
    vão para a sílaba seguinte o máximo possível (ataque máximo)."""
    nuclei = [i for i, p in enumerate(phonemes) if p.is_vowel]
    if not nuclei:
        return [phonemes]

    cuts = []  # índice onde cada sílaba (exceto a primeira) começa
    for a, b in zip(nuclei, nuclei[1:]):
        cluster = [p.symbol for p in phonemes[a + 1 : b]]
        start = b  # sem consoantes: corta imediatamente antes da vogal
        for k in range(len(cluster), 0, -1):
            onset = tuple(cluster[-k:])
            if (k == 1 and onset[0] != "NG") or onset in _LEGAL_ONSETS:
                start = b - k
                break
        cuts.append(start)

    bounds = [0, *cuts, len(phonemes)]
    return [phonemes[s:e] for s, e in zip(bounds, bounds[1:])]


def _syllable_stress(syl: list[Phoneme]) -> int:
    return next((p.stress for p in syl if p.is_vowel), 0)


def to_ipa(syllables: list[list[Phoneme]]) -> str:
    parts = []
    multi = len(syllables) > 1
    for syl in syllables:
        stress = _syllable_stress(syl)
        mark = ("ˈ" if stress == 1 else "ˌ" if stress == 2 else "") if multi else ""
        sounds = []
        for p in syl:
            if p.symbol == "AH":
                sounds.append("ə" if p.stress == 0 else "ʌ")
            elif p.symbol == "ER":
                sounds.append("ɚ" if p.stress == 0 else "ɝ")
            else:
                sounds.append(IPA[p.symbol])
        parts.append(mark + "".join(sounds))
    return "".join(parts)


def to_pron(syllables: list[list[Phoneme]]) -> str:
    multi = len(syllables) > 1
    out = []
    for syl in syllables:
        text = ""
        for i, p in enumerate(syl):
            if p.is_vowel:
                stressed, unstressed = PT_VOWELS[p.symbol]
                text += stressed if p.stress in (1, 2) else unstressed
            else:
                piece = PT_CONSONANTS[p.symbol]
                nxt = syl[i + 1].symbol if i + 1 < len(syl) else None
                if p.symbol == "G" and nxt in _FRONT:
                    piece = "gu"
                text += piece
        if multi and _syllable_stress(syl) == 1:
            text = text.upper()
        out.append(text)
    return "-".join(out)


def lookup(word: str) -> WordPhonetics | None:
    """Fonética de uma palavra, ou None se ela não está no CMUdict."""
    prons = _dictionary().get(word.lower())
    if not prons:
        return None
    arpabet = prons[0]  # primeira variante = a mais comum
    syllables = syllabify(parse(arpabet))
    return WordPhonetics(
        word=word,
        arpabet=" ".join(arpabet),
        ipa=to_ipa(syllables),
        pron=to_pron(syllables),
    )


def tokenize(text: str) -> list[tuple[str, int, int]]:
    """Palavras em inglês com posição (início, fim exclusivo) no texto."""
    return [(m.group(), m.start(), m.end()) for m in WORD_RE.finditer(text)]
