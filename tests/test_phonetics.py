import pytest

from app import phonetics


@pytest.mark.parametrize(
    "word, ipa, pron",
    [
        ("water", "ˈwɔtɚ", "UÓ-ter"),
        ("hello", "həˈloʊ", "rra-LÔU"),
        ("thank", "θæŋk", "théngk"),
        ("you", "ju", "iú"),
        ("she", "ʃi", "chí"),
        ("this", "ðɪs", "dhís"),
        ("give", "ɡɪv", "guív"),
    ],
)
def test_lookup(word, ipa, pron):
    info = phonetics.lookup(word)
    assert info is not None
    assert info.ipa == ipa
    assert info.pron == pron


def test_lookup_is_case_insensitive():
    assert phonetics.lookup("Water").ipa == phonetics.lookup("water").ipa


def test_unknown_word_returns_none():
    assert phonetics.lookup("xyzzyqq") is None


def test_syllabify_uses_legal_onsets():
    # "extra" = EH1 K S T R AH0 -> ek-stra (STR é um ataque válido)
    syllables = phonetics.syllabify(phonetics.parse("EH1 K S T R AH0".split()))
    assert [[p.symbol for p in s] for s in syllables] == [["EH", "K"], ["S", "T", "R", "AH"]]


def test_tokenize_keeps_contractions_and_positions():
    assert phonetics.tokenize("I don't know.") == [("I", 0, 1), ("don't", 2, 7), ("know", 8, 12)]
