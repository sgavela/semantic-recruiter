from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI(
    title="SemanticRecruiter — Embedding Service",
    description="Converts text into vector embeddings using a sentence-transformer model.",
    version="1.0.0"
)

model = SentenceTransformer("all-MiniLM-L6-v2")


class EmbedRequest(BaseModel):
    text: str


class EmbedResponse(BaseModel):
    vector: list[float]
    dimensions: int
    model: str


@app.get("/")
def root():
    return {"status": "ok", "model": "all-MiniLM-L6-v2"}


@app.post("/embed", response_model=EmbedResponse)
def embed(request: EmbedRequest):
    vector = model.encode(request.text).tolist()
    return EmbedResponse(
        vector=vector,
        dimensions=len(vector),
        model="all-MiniLM-L6-v2"
    )
