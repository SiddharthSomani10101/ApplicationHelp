import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(Path(__file__).with_name(".env"), override=True)


MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
DATABASE_PATH = Path(__file__).with_name("career_portals.db")
PAGE_TIMEOUT_SECONDS = 30
SCROLL_WAIT_MS = 500
STABLE_SCROLL_ROUNDS = 3
MAX_SCROLL_ROUNDS = 100
