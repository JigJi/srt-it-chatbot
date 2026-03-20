import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300
MIN_CHUNK_SIZE = 100

TOP_K = 15
MAX_ANSWER_TOKENS = 600

CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "chroma_data")
CHROMA_COLLECTION = "srt_regulations"

PDF_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "pdfs")
ZIP_PATH = os.path.join(os.path.dirname(__file__), "..", "รวมระเบียบข้อบังคับการรถไฟ.zip")
