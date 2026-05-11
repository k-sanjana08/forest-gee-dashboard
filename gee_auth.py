"""
gee_auth.py — Google Earth Engine authentication utilities.

Supports three auth methods tried in order:
  1. Service Account JSON key  (env var GEE_SERVICE_ACCOUNT_KEY or uploaded via UI)
  2. Persistent credentials   (~/.config/earthengine/credentials)
  3. Interactive browser auth  (fallback for local dev)
"""

import os
import json
import tempfile
import streamlit as st
import ee


# ──────────────────────────────────────────────────────────────────────────────
def _init_from_service_account(key_json: str) -> bool:
    """Initialise EE from a service-account JSON string. Returns True on success."""
    try:
        info = json.loads(key_json)
        credentials = ee.ServiceAccountCredentials(
            email=info["client_email"],
            key_data=key_json,
        )
        ee.Initialize(credentials=credentials, opt_url="https://earthengine.googleapis.com")
        return True
    except Exception as e:
        st.sidebar.error(f"Service-account auth failed: {e}")
        return False


def _init_from_persistent() -> bool:
    """Try initialising from cached credentials. Returns True on success."""
    try:
        ee.Initialize(opt_url="https://earthengine.googleapis.com")
        # Quick probe to verify credentials are valid
        ee.Number(1).getInfo()
        return True
    except Exception:
        return False


# ──────────────────────────────────────────────────────────────────────────────
def authenticate_gee() -> bool:
    """
    Authenticate with Google Earth Engine.
    Returns True when authenticated, False otherwise.
    Shows UI elements in the sidebar for key upload / status.
    """
    # Already initialised in this session?
    if st.session_state.get("gee_authenticated"):
        return True

    # ── Method 1: env-var service account ────────────────────────────────────
    env_key = os.environ.get("GEE_SERVICE_ACCOUNT_KEY", "")
    if env_key.strip():
        if _init_from_service_account(env_key):
            st.session_state["gee_authenticated"] = True
            return True

    # ── Method 2: persistent credentials already on disk ─────────────────────
    if _init_from_persistent():
        st.session_state["gee_authenticated"] = True
        return True

    # ── Method 3: user uploads a service-account JSON via the sidebar ─────────
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔑 GEE Authentication")
    st.sidebar.markdown(
        "Upload your **Google Earth Engine Service Account** JSON key, "
        "or set the `GEE_SERVICE_ACCOUNT_KEY` environment variable.",
        help="Create a service account at https://console.cloud.google.com/iam-admin/serviceaccounts "
             "and register it at https://code.earthengine.google.com/register",
    )

    uploaded = st.sidebar.file_uploader(
        "Service Account JSON", type=["json"], key="gee_key_upload"
    )
    if uploaded is not None:
        key_str = uploaded.read().decode("utf-8")
        if _init_from_service_account(key_str):
            st.session_state["gee_authenticated"] = True
            st.session_state["gee_key_str"] = key_str
            st.sidebar.success("✅ Authenticated with GEE!")
            return True

    # Not yet authenticated
    return False
