import os

from dotenv import load_dotenv
from fastapi import FastAPI
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
QDRANT_URL = os.environ["QDRANT_URL"]
QDRANT_API_KEY = os.environ["QDRANT_API_KEY"]
EMBEDDING_SERVICE_URL = os.getenv("EMBEDDING_SERVICE_URL", "http://localhost:8001")
COLLECTION_NAME = "candidates"

openai_client = OpenAI(api_key=OPENAI_API_KEY)
qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

# Ensure the Qdrant collection exists with the correct vector size (384 for all-MiniLM-L6-v2)
existing = [c.name for c in qdrant_client.get_collections().collections]
if COLLECTION_NAME not in existing:
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

app = FastAPI(
    title="SemanticRecruiter — CV Intelligence API",
    description="Ingest CVs, structure them with OpenAI, index in Qdrant, and search semantically.",
    version="1.0.0",
)


@app.get("/")
def root():
    return {"status": "ok", "service": "CV Intelligence API"}


from routers.candidates import router as candidates_router  # noqa: E402
app.include_router(candidates_router)
