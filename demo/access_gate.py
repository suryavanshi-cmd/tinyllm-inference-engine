"""Asks for a password before the Streamlit demo opens.

The password is DEFAULT_CODE below. That is a simple door, not a secret: this
code is public, and the demo holds nothing private. For a real secret, set
ACCESS_CODE in Streamlit's Secrets (or as an environment variable). It replaces
the default and is never written in this repository.
"""
import hashlib
import hmac
import os
import threading
import time
from collections import deque

import streamlit as st

DEFAULT_CODE = "Gaurav"        # capital or small letters both work
SESSION_SECONDS = 60 * 60     # ask again after an hour
MAX_WRONG = 30                # wrong tries allowed, from all visitors together...
WRONG_WINDOW = 10 * 60        # ...in this many seconds, so a short password is hard to guess


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


def _saved_code():
    try:
        code = st.secrets["ACCESS_CODE"]
    except (KeyError, FileNotFoundError):
        code = os.environ.get("ACCESS_CODE", "")
    if isinstance(code, bool) or not isinstance(code, (str, int)):
        return None
    return str(code).strip() or None      # a number without quotes works too


def _expected():
    """The digest that opens the app, and whether it comes from the owner's own secret."""
    own = _saved_code()
    return (_digest(own), True) if own else (_digest(DEFAULT_CODE.casefold()), False)


@st.cache_resource
def _wrong_tries():
    return deque(), threading.Lock()


def _check(entered, expected, own):
    """Return "ok", "wrong" or "paused". Paused refuses even the right password."""
    entered = entered.strip()
    if not own:       # the default is public, so there is nothing to guess and no reason to pause
        return "ok" if hmac.compare_digest(_digest(entered.casefold()), expected) else "wrong"
    tries, lock = _wrong_tries()
    with lock:
        now = time.monotonic()
        while tries and now - tries[0] > WRONG_WINDOW:
            tries.popleft()
        if len(tries) >= MAX_WRONG:
            return "paused"
        if hmac.compare_digest(_digest(entered), expected):
            return "ok"
        tries.append(now)
        return "wrong"


def require_access(title):
    """Return only for an unlocked session. Call before loading a model."""
    # Keep the digest, not True: changing the password locks every open session.
    expected, own = _expected()
    unlocked = st.session_state.get("_unlocked")
    if unlocked and hmac.compare_digest(unlocked[0], expected) and time.time() - unlocked[1] < SESSION_SECONDS:
        return
    st.session_state.pop("_unlocked", None)

    st.title(title)
    st.write("This demo is private. Enter the password to open it.")
    with st.form("access", clear_on_submit=True):
        entered = st.text_input("Password", type="password", max_chars=256)
        submitted = st.form_submit_button("Open", type="primary")
    if submitted:
        result = _check(entered, expected, own)
        if result == "ok":
            st.session_state["_unlocked"] = (expected, time.time())
            st.rerun()
        if result == "paused":
            st.error("Too many wrong tries. Wait 10 minutes and try again.")
        else:
            time.sleep(1)
            st.error("That password is not right.")
    st.stop()


def lock_button():
    if st.button("Lock this page"):
        st.session_state.clear()
        st.rerun()
