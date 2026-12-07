import hashlib
import json
import os
import streamlit as st

USERS_FILE = "users.json"


def _hash_password(password: str) -> str:
  return hashlib.sha256(password.encode("utf-8")).hexdigest()


def _load_users() -> dict:
  if not os.path.exists(USERS_FILE):
    return {}
  try:
    with open(USERS_FILE, "r", encoding="utf-8") as f:
      return json.load(f)
  except (json.JSONDecodeError, OSError):
    return {}


def _save_users(users: dict) -> None:
  with open(USERS_FILE, "w", encoding="utf-8") as f:
    json.dump(users, f, indent=2)


def render_auth_pages() -> None:
  if "auth_view" not in st.session_state:
    st.session_state.auth_view = "login"


  _, center_col, _ = st.columns([1.2, 1.6, 1.2])

  with center_col:
    # -------------------- LOGIN PAGE --------------------
    if st.session_state.auth_view == "login":
      st.subheader("🔐 Login")
      st.caption("Sign in to access Sliders & Measurements and classification tools.")

      with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        login_btn = st.form_submit_button(
            "Login", type="primary", use_container_width=True
        )

      if login_btn:
        users = _load_users()
        clean_user = username.strip().lower()
        if not clean_user or not password:
          st.error("Please enter both username and password.")
        elif clean_user not in users:
          st.error("Account not found. Please sign up first.")
        elif users[clean_user]["password"] != _hash_password(password):
          st.error("Incorrect password.")
        else:
          st.session_state.authenticated = True
          st.session_state.current_user = users[clean_user]["full_name"]
          st.session_state.active_tab = "Sliders & Measurements"
          st.query_params["mode"] = "Sliders & Measurements"
          st.query_params["user"] = clean_user
          st.rerun()

      st.markdown("---")
      if st.button(
          "Don't have an account? Create one (Sign Up)",
          use_container_width=True,
      ):
        st.session_state.auth_view = "signup"
        st.rerun()

    # -------------------- SIGNUP PAGE --------------------
    else:
      st.subheader("📝 Sign Up")
      st.caption("Create a new account to continue to Sliders & Measurements.")

      with st.form("signup_form"):
        full_name = st.text_input("Full Name")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        confirm_password = st.text_input("Confirm Password", type="password")
        signup_btn = st.form_submit_button(
            "Sign Up & Continue", type="primary", use_container_width=True
        )

      if signup_btn:
        users = _load_users()
        clean_user = username.strip().lower()
        if not full_name.strip() or not clean_user or not password:
          st.error("All fields are required.")
        elif password != confirm_password:
          st.error("Passwords do not match.")
        elif len(password) < 4:
          st.error("Password must be at least 4 characters.")
        elif clean_user in users:
          st.error("Username already exists. Please log in instead.")
        else:
          users[clean_user] = {
              "full_name": full_name.strip(),
              "password": _hash_password(password),
          }
          _save_users(users)
          st.session_state.authenticated = True
          st.session_state.current_user = full_name.strip()
          st.session_state.active_tab = "Sliders & Measurements"
          st.query_params["mode"] = "Sliders & Measurements"
          st.query_params["user"] = clean_user
          st.rerun()

      st.markdown("---")
      if st.button(
          "Already have an account? Back to Login",
          use_container_width=True,
      ):
        st.session_state.auth_view = "login"
        st.rerun()