import hmac
import os
from pathlib import Path

from dotenv import dotenv_values, load_dotenv


PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"
DAY13_RAG_DIR = (
    PROJECT_DIR.parents[1]
    / "DAY12"
    / "Day12_RAG_Policy_Assistant"
)

load_dotenv(ENV_FILE, override=False)

_env_values = dotenv_values(ENV_FILE)
MCP_AUTH_TOKEN = _env_values.get("MCP_AUTH_TOKEN") or os.getenv("MCP_AUTH_TOKEN")
GROQ_API_KEY = _env_values.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TICKET_FILE = Path(
    os.getenv(
        "HELPDESK_TICKET_FILE",
        str(PROJECT_DIR / "data" / "mock_tickets.json"),
    )
)


def verify_auth_token(provided_token: str | None, expected_token: str | None) -> bool:
    if not provided_token or not expected_token:
        return False
    return hmac.compare_digest(provided_token, expected_token)


def require_auth_token(provided_token: str | None, expected_token: str | None) -> None:
    if not verify_auth_token(provided_token, expected_token):
        raise PermissionError("MCP authentication failed.")
