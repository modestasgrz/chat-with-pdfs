import os

import torch
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

# * --- Gemini --------------
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    msg = (
        "Gemini API key is missing. Please set the GEMINI_API_KEY environment variable."
    )
    logger.error(msg)
    raise ValueError(msg)

# * --- Postgres -------------
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_USER = os.getenv("POSTGRES_USER", "raguser")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "ragpassword")
if not POSTGRES_PASSWORD:
    msg = "Postgres password is missing. Please set the POSTGRES_PASSWORD environment variable."
    logger.error(msg)
    raise ValueError(msg)
POSTGRES_DB = os.getenv("POSTGRES_DB", "ragdb")

# * --- Misc -----------------
TOP_K_DOCUMENTS = int(os.getenv("TOP_K_DOCUMENTS", "3"))


def _mps_is_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend and backend.is_available())


def _resolve_device() -> str | None:
    """Choose the torch device used for sentence embedding generation."""

    override = os.getenv("DEVICE")
    if override:
        try:
            candidate = torch.device(override)
        except (RuntimeError, ValueError) as err:
            logger.warning(
                f"Invalid DEVICE override '{override}': {err}. Falling back to auto detection."
            )
        else:
            if candidate.type == "cuda" and not torch.cuda.is_available():
                logger.warning(
                    "DEVICE requested CUDA but no CUDA device is available. Falling back to auto detection."
                )
            elif candidate.type == "mps" and not _mps_is_available():
                logger.warning(
                    "DEVICE requested MPS but the backend is unavailable. Falling back to auto detection."
                )
            else:
                normalized = str(candidate)
                logger.info(f"Using embedding device override: {normalized}")
                return normalized

    if torch.cuda.is_available():
        return "cuda"
    if _mps_is_available():
        return "mps"
    return "cpu"


DEVICE: str | None = _resolve_device()
