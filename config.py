import os

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

GROQ_URL = "https://api.groq.com/openai/v1"

# Primary vision model
VISION_MODEL = os.getenv("VISION_MODEL", "qwen/qwen3.8-27b")

# Additional models are checked against your account.
VISION_MODELS = [
    "qwen/qwen3.8-27b",
    "meta-models/muse-spark-open",
]

SAFETY_MODEL = "openai/gpt-oss-safeguard-20b"

MAX_IMAGE_SIZE = 10 * 1024 * 1024
MAX_IMAGE_SIDE = 1024

MAX_TOKENS = 1000
