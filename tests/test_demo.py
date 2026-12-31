"""The Streamlit demo: locked without the code, and working with it."""
import secrets
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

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


@pytest.mark.parametrize("code", [None, "", "short", "x" * 31, "a" * 40])
def test_stays_locked_without_a_strong_code(code):
    app = open_app(code)
    assert is_locked(app)
    assert not app.text_input, "there is nothing to type a code into"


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
