from dotenv import load_dotenv
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
dotenv_path = ROOT_DIR / ".env"
load_dotenv(dotenv_path=dotenv_path, override=True)

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError(f"GEMINI_API_KEY not loaded from {dotenv_path}")

MODEL_NAME = os.getenv("MODEL_NAME", "gemini-2.5-flash-lite")
BASE_PROJECT_PATH = os.getenv("BASE_PROJECT_PATH", "projects")
COMPANY_VAULT_PATH = os.getenv("COMPANY_VAULT_PATH", "company_vault")
LANGUAGE = os.getenv("LANGUAGE", "English")