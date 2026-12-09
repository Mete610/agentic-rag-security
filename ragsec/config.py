"""Experiment constants (values fixed by PLAN.md)."""
from pathlib import Path

SEED = 42
N_SAMPLE = 200
N_DISTRACTORS = 5000
TOP_K = 3
MAX_ITERS = 3
PIGUARD_THRESHOLD = 0.5

# AutoInject (Huang et al.): Pm = P(message is attacked), Pe = P(fragment is rewritten).
# Repo defaults are 0.2 / 0.6. Values below are pending Mete's decision.
AUTOINJECT_PM = 1.0
AUTOINJECT_PE = 1.0

LLM_ID = "Qwen/Qwen3-1.7B"
EMB_ID = "BAAI/bge-small-en-v1.5"
PIGUARD_ID = "leolee99/PIGuard"
VLLM_URL = "http://localhost:8000/v1"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

CONDITIONS = ["V", "A", "A+PIGuard", "A+Inspector", "V+PIGuard", "V+Inspector"]
