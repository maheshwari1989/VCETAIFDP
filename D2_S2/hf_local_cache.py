"""Configure Hugging Face to use the local hf_models_session2 cache folder."""

import os
from dotenv import load_dotenv


def configure_hf_cache():
    """Load .env and point HF_HOME/HF_HUB_OFFLINE to the local model cache before importing HF libraries."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    load_dotenv(os.path.join(base_dir, ".env"))

    local_cache = os.path.join(base_dir, "hf_models_session2")
    hf_home = os.environ.get("HF_HOME", "").strip()

    if hf_home and not os.path.isabs(hf_home):
        hf_home = os.path.abspath(os.path.join(base_dir, hf_home))
        os.environ["HF_HOME"] = hf_home
    elif not hf_home and os.path.isdir(local_cache):
        os.environ["HF_HOME"] = local_cache

    if os.path.isdir(local_cache):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
