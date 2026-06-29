import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Required ---
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    raise EnvironmentError(
        "ANTHROPIC_API_KEY is not set. "
        "Copy .env.example to .env and add your Anthropic API key."
    )

# --- Model Names ---
ANTHROPIC_MODEL = "claude-sonnet-4-6"
ANTHROPIC_EVAL_MODEL = "claude-haiku-4-5-20251001"

# --- Optional ---
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "pravar-ai")
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "true")
NEWS_API_KEY = os.getenv("NEWS_API_KEY")
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# --- Thresholds ---
EXPOSURE_THRESHOLD_PCT: float = 15.0
EXPOSURE_THRESHOLD_PCT_LABEL: str = "Investors shown have >15% of portfolio in funds touching affected sectors"
EXPOSURE_CALCULATION_NOTE: str = (
    "Exposure % = sum of (holding weight × matching sectors / total fund sectors). "
    "Assumes equal sector weights within each fund. "
    "Actual impact may vary based on fund's internal allocation."
)
MAX_RECOMMENDATIONS: int = 3
MIN_JUDGE_SCORE: float = 4.0
UNIT_TEST_PASS_RATE: float = 0.95
MAX_RM_MESSAGE_WORDS: int = 150
COPILOT_MAX_TOKENS: int = 1024
PIPELINE_MAX_TOKENS: int = 1024

# --- Paths ---
DATA_DIR = Path(__file__).parent / "data"
PORTFOLIOS_PATH = DATA_DIR / "sample_portfolios.csv"
CATALOGUE_PATH = DATA_DIR / "product_catalogue.csv"
CIO_OUTLOOK_PATH = DATA_DIR / "cio_outlook.txt"
GOLDEN_DATASET_PATH = DATA_DIR / "golden_dataset.json"
EVAL_RESULTS_DIR = Path(__file__).parent / "evals" / "results"

# --- Sector Taxonomy ---
KNOWN_SECTORS = [
    "Financial Services",
    "Information Technology",
    "Energy",
    "Healthcare",
    "Infrastructure",
    "Capital Goods",
    "Automobiles",
    "FMCG",
    "Consumer Discretionary",
    "Metals",
    "Materials",
    "Real Estate",
    "Government Securities",
    "Pharmaceuticals",
    "PSU Bonds",
    "AAA Corporate Bonds",
    "Gold",
    "Industrials",
    "International Equity",
]

# --- Risk Grade Ordering (low to high) ---
RISK_ORDER = {
    "Low to Moderate": 1,
    "Moderate": 2,
    "Moderately High": 3,
    "High": 4,
    "Very High": 5,
}

# --- Investor Risk → Max Allowed Fund Risk ---
RISK_PROFILE_CEILING = {
    "Conservative": "Moderate",
    "Moderate": "Very High",
    "Aggressive": "Very High",
}
