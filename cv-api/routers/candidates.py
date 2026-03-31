import json
import uuid
from datetime import datetime
from typing import Optional

import httpx
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from PyPDF2 import PdfReader
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    MatchText,
    MatchValue,
    Range,
)

from models import Candidate, CandidateSummary, MatchRequest, MatchResult

router = APIRouter(prefix="/candidates", tags=["candidates"])


def get_deps():
    """Import app-level singletons lazily to avoid circular imports."""
    from main import openai_client, qdrant_client, EMBEDDING_SERVICE_URL, COLLECTION_NAME
    return openai_client, qdrant_client, EMBEDDING_SERVICE_URL, COLLECTION_NAME


def extract_pdf_text(file_bytes: bytes) -> str:
    import io
    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text.strip()


def get_embedding(text: str, embedding_url: str) -> list[float]:
    response = httpx.post(f"{embedding_url}/embed", json={"text": text}, timeout=30)
    response.raise_for_status()
    return response.json()["vector"]


def parse_candidate_from_openai(raw_text: str, openai_client) -> dict:
    prompt = f"""Extract the candidate information from the following CV text and return a JSON object with exactly these fields:
full_name, email, phone, location, current_title, years_of_experience (integer), summary, skills (list of strings),
languages (list of objects with "language" and "level"), education (list of objects with "degree", "institution", "year"),
experience (list of objects with "title", "company", "start_year", "end_year" (null if current), "description").

Return ONLY the JSON object with no additional text or markdown.

CV text:
{raw_text}"""

    completion = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    content = completion.choices[0].message.content
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        raise HTTPException(status_code=422, detail="OpenAI returned invalid JSON")


def build_filter(
    min_experience: Optional[int] = None,
    max_experience: Optional[int] = None,
    current_title: Optional[str] = None,
    skills: Optional[list[str]] = None,
    location: Optional[str] = None,
    language: Optional[str] = None,
) -> Optional[Filter]:
    conditions = []

    if min_experience is not None or max_experience is not None:
        range_kwargs = {}
        if min_experience is not None:
            range_kwargs["gte"] = min_experience
        if max_experience is not None:
            range_kwargs["lte"] = max_experience
        conditions.append(
            FieldCondition(key="years_of_experience", range=Range(**range_kwargs))
        )

    if current_title:
        conditions.append(
            FieldCondition(key="current_title", match=MatchText(text=current_title))
        )

    if skills:
        for skill in skills:
            conditions.append(
                FieldCondition(key="skills", match=MatchValue(value=skill))
            )

    if location:
        conditions.append(
            FieldCondition(key="location", match=MatchText(text=location))
        )

    if language:
        conditions.append(
            FieldCondition(key="languages[].language", match=MatchValue(value=language))
        )

    if not conditions:
        return None
    return Filter(must=conditions)


@router.post("/ingest", response_model=Candidate, status_code=201)
async def ingest_candidate(file: UploadFile = File(...)):
    openai_client, qdrant_client, embedding_url, collection = get_deps()

    file_bytes = await file.read()
    try:
        raw_text = extract_pdf_text(file_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read PDF file")

    if not raw_text:
        raise HTTPException(status_code=400, detail="PDF is empty or unreadable")

    candidate_data = parse_candidate_from_openai(raw_text, openai_client)

    candidate_id = str(uuid.uuid4())
    candidate_data["id"] = candidate_id
    candidate_data["indexed_at"] = datetime.utcnow().isoformat()

    summary = candidate_data.get("summary", raw_text[:500])
    if not summary:
        summary = raw_text[:500]

    try:
        vector = get_embedding(summary, embedding_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding service error: {e}")

    try:
        from qdrant_client.models import PointStruct
        qdrant_client.upsert(
            collection_name=collection,
            points=[PointStruct(id=candidate_id, vector=vector, payload=candidate_data)],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Qdrant upsert failed: {e}")

    return Candidate(**candidate_data)


@router.get("/search", response_model=list[Candidate])
def search_candidates(
    min_experience: Optional[int] = Query(None),
    max_experience: Optional[int] = Query(None),
    current_title: Optional[str] = Query(None),
    skills: Optional[list[str]] = Query(None),
    location: Optional[str] = Query(None),
    language: Optional[str] = Query(None),
    limit: int = Query(10),
):
    _, qdrant_client, _, collection = get_deps()

    query_filter = build_filter(
        min_experience=min_experience,
        max_experience=max_experience,
        current_title=current_title,
        skills=skills,
        location=location,
        language=language,
    )

    results, _ = qdrant_client.scroll(
        collection_name=collection,
        scroll_filter=query_filter,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    return [Candidate(**point.payload) for point in results]


@router.get("", response_model=list[CandidateSummary])
def list_candidates():
    _, qdrant_client, _, collection = get_deps()

    all_points = []
    offset = None
    while True:
        results, next_offset = qdrant_client.scroll(
            collection_name=collection,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        all_points.extend(results)
        if next_offset is None:
            break
        offset = next_offset

    return [
        CandidateSummary(
            id=point.payload["id"],
            full_name=point.payload.get("full_name", ""),
            current_title=point.payload.get("current_title"),
        )
        for point in all_points
    ]


@router.get("/{candidate_id}", response_model=Candidate)
def get_candidate(candidate_id: str):
    _, qdrant_client, _, collection = get_deps()

    results = qdrant_client.retrieve(
        collection_name=collection,
        ids=[candidate_id],
        with_payload=True,
    )

    if not results:
        raise HTTPException(status_code=404, detail=f"Candidate {candidate_id} not found")

    return Candidate(**results[0].payload)


@router.delete("/{candidate_id}", status_code=204)
def delete_candidate(candidate_id: str):
    _, qdrant_client, _, collection = get_deps()

    existing = qdrant_client.retrieve(
        collection_name=collection,
        ids=[candidate_id],
        with_payload=False,
    )
    if not existing:
        raise HTTPException(status_code=404, detail=f"Candidate {candidate_id} not found")

    qdrant_client.delete(
        collection_name=collection,
        points_selector=[candidate_id],
    )
    return Response(status_code=204)


@router.put("/{candidate_id}", response_model=Candidate)
async def update_candidate(candidate_id: str, file: UploadFile = File(...)):
    openai_client, qdrant_client, embedding_url, collection = get_deps()

    existing = qdrant_client.retrieve(
        collection_name=collection,
        ids=[candidate_id],
        with_payload=False,
    )
    if not existing:
        raise HTTPException(status_code=404, detail=f"Candidate {candidate_id} not found")

    file_bytes = await file.read()
    try:
        raw_text = extract_pdf_text(file_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read PDF file")

    if not raw_text:
        raise HTTPException(status_code=400, detail="PDF is empty or unreadable")

    candidate_data = parse_candidate_from_openai(raw_text, openai_client)
    candidate_data["id"] = candidate_id
    candidate_data["indexed_at"] = datetime.utcnow().isoformat()

    summary = candidate_data.get("summary", raw_text[:500])
    if not summary:
        summary = raw_text[:500]

    try:
        vector = get_embedding(summary, embedding_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding service error: {e}")

    try:
        from qdrant_client.models import PointStruct
        qdrant_client.upsert(
            collection_name=collection,
            points=[PointStruct(id=candidate_id, vector=vector, payload=candidate_data)],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Qdrant upsert failed: {e}")

    return Candidate(**candidate_data)


@router.post("/match", response_model=list[MatchResult])
def match_candidates(request: MatchRequest):
    _, qdrant_client, embedding_url, collection = get_deps()

    try:
        vector = get_embedding(request.job_description, embedding_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding service error: {e}")

    query_filter = build_filter(
        min_experience=request.min_experience,
        max_experience=request.max_experience,
        skills=request.skills,
    )

    results = qdrant_client.search(
        collection_name=collection,
        query_vector=vector,
        limit=request.k,
        query_filter=query_filter,
        with_payload=True,
    )

    return [
        MatchResult(score=hit.score, candidate=Candidate(**hit.payload))
        for hit in results
    ]
