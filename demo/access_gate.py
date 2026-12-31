"""Locks the Streamlit demo until the visitor enters the owner's access code.

The code is read from Streamlit's Secrets (ACCESS_CODE) and is never in this
repository. It must be at least 32 bytes, so it cannot be guessed. If it is
missing or too short, the app stays locked for everyone.
"""
import hashlib
import hmac
import time

import streamlit as st

MIN_BYTES = 32
MIN_DIFFERENT = 10            # refuses codes such as "aaaa..."
SESSION_SECONDS = 60 * 60     # ask again after an hour


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


def _saved_code():
    try:
        code = st.secrets["ACCESS_CODE"]
    except (KeyError, FileNotFoundError):
        return None
    if not isinstance(code, str):
        return None
    code = code.strip()
    strong = len(code.encode("utf-8")) >= MIN_BYTES and len(set(code)) >= MIN_DIFFERENT
    return code if strong else None


def require_access(title):
    """Return only for an unlocked session. Call before loading a model."""
    code = _saved_code()
    if code is None:
        st.title(title)
        st.error("This demo is locked. The owner still has to set an access code of 32 or more characters.")
        st.stop()

    # Keep the digest, not True: changing the code locks every open session.
    expected = _digest(code)
    unlocked = st.session_state.get("_unlocked")
    if unlocked and hmac.compare_digest(unlocked[0], expected) and time.time() - unlocked[1] < SESSION_SECONDS:
        return
    st.session_state.pop("_unlocked", None)

    st.title(title)
    st.write("This demo is private. Enter the access code to open it.")
    with st.form("access", clear_on_submit=True):
        entered = st.text_input("Access code", type="password", max_chars=256)
        submitted = st.form_submit_button("Open", type="primary")
    if submitted:
        if hmac.compare_digest(_digest(entered.strip()), expected):
            st.session_state["_unlocked"] = (expected, time.time())
            st.rerun()
        time.sleep(1)         # slows down repeated guesses
        st.error("That code is not right.")
    st.stop()


def lock_button():
    if st.button("Lock this page"):
        st.session_state.clear()
        st.rerun()
