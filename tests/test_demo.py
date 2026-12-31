"""The Streamlit demo: locked without the code, and working with it."""
import secrets
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demo"))
import access_gate  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "demo" / "streamlit_app.py")
CODE = secrets.token_urlsafe(32)


def open_app(code):
    app = AppTest.from_file(APP, default_timeout=60)
    if code is not None:
        app.secrets["ACCESS_CODE"] = code
    return app.run()


def enter(app, text):
    app.text_input[0].input(text)
    app.button[0].click()
    return app.run()


def is_locked(app):
    return not app.exception and len(app.tabs) == 0


@pytest.fixture(autouse=True)
def fresh_start(monkeypatch):
    monkeypatch.delenv("ACCESS_CODE", raising=False)
    access_gate._wrong_tries.clear()


@pytest.mark.parametrize("code", [None, "", "   "])
def test_default_password_when_no_secret_is_set(code):
    assert is_locked(open_app(code))
    assert is_locked(enter(open_app(code), ""))
    assert is_locked(enter(open_app(code), "someone else"))
    assert len(enter(open_app(code), "Gaurav").tabs) > 0
    assert len(enter(open_app(code), " gaurav ").tabs) > 0


def test_own_secret_replaces_the_default():
    assert is_locked(enter(open_app(CODE), "Gaurav"))


@pytest.mark.parametrize("code", ["a", "1234", "my password!", 98765])
def test_any_password_works(code):
    assert is_locked(enter(open_app(code), "wrong"))
    assert len(enter(open_app(code), str(code)).tabs) > 0


def test_password_from_an_environment_variable(monkeypatch):
    monkeypatch.setenv("ACCESS_CODE", "from-env")
    assert is_locked(enter(open_app(None), ""))
    assert len(enter(open_app(None), "from-env").tabs) > 0


def test_too_many_wrong_tries_pause_the_door():
    tries, _ = access_gate._wrong_tries()
    tries.extend([time.monotonic()] * access_gate.MAX_WRONG)
    app = enter(open_app(CODE), CODE)
    assert is_locked(app)
    assert "Too many" in app.error[0].value
    tries.clear()
    tries.extend([time.monotonic() - access_gate.WRONG_WINDOW - 1] * access_gate.MAX_WRONG)
    assert len(enter(open_app(CODE), CODE).tabs) > 0


@pytest.mark.parametrize("guess", ["", "wrong", CODE[:-1], CODE + "x", CODE.swapcase()])
def test_wrong_code_does_not_open(guess):
    app = enter(open_app(CODE), guess)
    assert is_locked(app)
    assert app.error


def test_right_code_opens_and_a_new_code_locks_again():
    app = enter(open_app(CODE), CODE)
    assert not app.exception
    assert app.title[0].value == "TinyLLM"
    assert len(app.tabs) > 0
    app.secrets["ACCESS_CODE"] = secrets.token_urlsafe(32)
    assert is_locked(app.run())


def test_every_button_works():
    app = enter(open_app(CODE), CODE)
    labels = [b.label for b in app.button if b.label != "Lock this page"]
    assert "Write" in labels
    for label in labels:
        next(b for b in app.button if b.label == label).click()
        app.run()
        assert not app.exception, f"{label}: {app.exception}"
        assert not app.error, label
        assert len(app.tabs) > 0
