"""Language packs hold the words and voices: moving them out changed no behaviour."""

import re

import pytest

from ultron import languages, ultron_voice
from ultron.server import assistant_tools, ultron_brain, ultron_safety


def test_english_loads_first_and_the_others_after_it():
    assert list(languages.packs()) == ["en", "fr", "hi"]
    assert all(p["checked_by"] for p in languages.packs().values())


def test_the_confirmation_pattern_is_exactly_what_it_was_before_the_packs(monkeypatch):
    # Only the two packs that were moved out of the code: a new one adds its own words.
    first = {k: v for k, v in languages.packs().items() if k in ("en", "hi")}
    monkeypatch.setattr(languages, "packs", lambda: first)
    old = (
        r"^\s*(yes|yeah|yep|yup|ok(ay)?|sure|send( it| now)?|go ahead|"
        r"confirm(ed)?|do it|"
        r"haan?|ha|ji|bhej( do|o)?|haan bhej( do)?)\b[\s.!,]*"
        r"((please|sir|ultron)[\s.!,]*){0,2}$"
    )
    assert (
        rf"^\s*({languages.phrases('yes')})\b[\s.!,]*"
        r"((please|sir|ultron)[\s.!,]*){0,2}$"
    ) == old
    assert (
        languages.phrases("no") == r"no|nope|nah|cancel|stop|don'?t|mat|nahi|rehne do"
    )
    assert languages.phrases("yes_and") == r"yes|yeah|yep|ok(ay)?|sure|go ahead|haan?"


@pytest.mark.parametrize(
    "said", ["yes", "Yes, please, Ultron", "haan bhej do", "ji", "go ahead sir"]
)
def test_yes_phrases_still_approve(said):
    assert ultron_brain._YES.match(said)


@pytest.mark.parametrize("said", ["ok what will that do", "open notepad", "nahi"])
def test_other_phrases_do_not_approve(said):
    assert not ultron_brain._YES.match(said)


def test_remember_forget_remind_words_are_unchanged():
    for kind, said in [
        ("remember", "please remember my plate"),
        ("remember", "yaad rakh lo"),
        ("forget", "forget the code"),
        ("forget", "bhool jao"),
        ("remind", "remind me at five"),
        ("remind", "yaad dila dena"),
    ]:
        assert re.search(rf"\b({languages.phrases(kind)})\b", said, re.I), said
    assert not re.search(rf"\b({languages.phrases('forget')})\b", "open my mail")
    assert assistant_tools.languages is languages


def test_the_hindi_voice_and_detection_come_from_the_pack():
    assert ultron_voice.HINDI_VOICE == "hi-IN-MadhurNeural"
    assert ultron_voice.is_hindi("नमस्ते सर")
    assert ultron_voice.is_hindi("Haan, sir, Vishal sir ne kiya hai. Koi aur baat?")
    assert not ultron_voice.is_hindi("Open my email and read the latest message.")


@pytest.mark.parametrize(
    "tool, args, refusal",
    [
        ("forget", {"fact": "x"}, "Only forget things when the user asks."),
        ("set_reminder", {"text": "x"}, "Only set reminders the user asked for."),
    ],
)
def test_the_tools_check_the_words_from_the_packs(tool, args, refusal):
    assert assistant_tools.run(tool, args, said="open my mail") == refusal


@pytest.mark.parametrize(
    "said",
    [
        "Oui.",
        "oui, s'il te plaît",
        "Oui, vas-y !",
        "D’accord.",
        "Envoie-le",
        "je confirme",
        "Oui, Ultron",
    ],
)
def test_french_yes_approves(said):
    assert ultron_brain._YES.match(said)
    assert not ultron_brain._NO.match(said)


@pytest.mark.parametrize(
    "said",
    [
        "oui mais pas maintenant",
        "oui, non",
        "ouistiti",
        "n'envoie pas",
        "ne l'envoie pas",
        "envoie-le demain",
        "envoie un mail à Paul",
        "d'accord mais attends",
        "je ne confirme pas",
    ],
)
def test_french_that_is_not_a_plain_yes_never_approves(said):
    assert not ultron_brain._YES.match(said)
    # "pas" starts "paste": a French yes never goes through the restating check.
    assert not ultron_brain._restates(said, "Paste the password now?")


@pytest.mark.parametrize(
    "said", ["Non.", "non merci", "Annule", "Arrête !", "laisse tomber"]
)
def test_french_no_declines(said):
    assert ultron_brain._NO.match(said)
    assert not ultron_brain._YES.match(said)


@pytest.mark.parametrize(
    "kind, said",
    [
        ("remember", "Souviens-toi que je suis garé au niveau 3"),
        ("remember", "n'oublie pas que Paul est végétarien"),
        ("forget", "Oublie le code du garage"),
        ("remind", "Rappelle-moi d'appeler Paul à 17 h"),
        ("remind", "tu peux me rappeler de sortir le pain"),
        ("remind", "mets un rappel pour demain"),
    ],
)
def test_french_memory_and_reminder_words(kind, said):
    assert re.search(rf"\b({languages.phrases(kind)})\b", said, re.I)


def test_french_do_not_forget_is_not_a_request_to_forget():
    said = "n'oublie pas mon rendez-vous"
    assert not re.search(rf"\b({languages.phrases('forget')})\b", said, re.I)


@pytest.mark.parametrize(
    "fact",
    [
        "mon mot de passe est tulipe42",
        "le mot de passe du wifi : tulipe42",
        "mon code PIN est 4821",
    ],
)
def test_french_remember_still_refuses_passwords(fact):
    answer = assistant_tools.run("remember", {"fact": fact}, said="souviens-toi de ça")
    assert answer.startswith("I don't store passwords")


@pytest.mark.parametrize(
    "text", ["J'ai changé mon mot de passe hier.", "Le code est dans le tiroir."]
)
def test_french_text_without_a_password_is_kept(text):
    assert not ultron_safety.looks_secret(text)
