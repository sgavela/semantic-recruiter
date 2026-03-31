# SemanticRecruiter — AI-Powered Recruitment API

> You are building the backend of an AI-powered recruitment platform. By the end of this practice you will have two services running locally:
>
> - **Embedding Service** — a lightweight API that converts text into vectors using a sentence-transformer model
> - **CV Intelligence API** — the core application: ingests CVs, structures them with OpenAI, indexes them in Qdrant, and exposes semantic search
>
> Both services live in the same repository and talk to each other over localhost.

---

## Monorepo structure

```
semantic-recruiter/
├── embedding-service/
│   ├── main.py
│   └── requirements.txt
├── cv-api/
│   ├── main.py
│   ├── routers/
│   │   └── candidates.py
│   ├── models.py
│   └── requirements.txt
└── .env
```

The `.env` file lives at the root and is shared by both services:

```env
OPENAI_API_KEY=sk-...
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your-qdrant-key
EMBEDDING_SERVICE_URL=http://localhost:8001
```

> Both services run simultaneously on different ports: the embedding service on `8001` and the CV API on `8000`.

---

## Part 1 — Embedding Service

> This service has a single responsibility: receive a string of text and return its vector representation. No database, no business logic, just a model loaded in memory.

### Step 1 — Install dependencies

Navigate into the embedding service folder and install:

```bash
cd embedding-service
pip install fastapi uvicorn sentence-transformers
```

Or save a `requirements.txt` with the following content and install from it:

```
fastapi
uvicorn
sentence-transformers
```

```bash
pip install -r requirements.txt
```

### Step 2 — Create `main.py`

Create the file `embedding-service/main.py` with the following content:

```python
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
```

### Step 3 — Run the service

From inside the `embedding-service/` folder:

```bash
uvicorn main:app --reload --port 8001
```

You should see:

```
INFO:     Uvicorn running on http://127.0.0.1:8001 (Press CTRL+C to quit)
```

### Step 4 — Explore the docs

Open [http://localhost:8001/docs](http://localhost:8001/docs) in your browser. You will see the Swagger UI with the single `/embed` endpoint.

### Step 5 — Test it from Swagger

Click on `POST /embed` → **Try it out** → paste this body → **Execute**:

```json
{
  "text": "Senior backend engineer with 5 years of Python experience"
}
```

You should get back a response with a `vector` array of **384 floats**. That number — 384 — is the dimensionality of the `all-MiniLM-L6-v2` model and it matters: Qdrant needs to know it when creating the collection.

### Step 6 — Test it from Python

Open a new terminal (keep the service running) and try:

```python
import requests

response = requests.post(
    "http://localhost:8001/embed",
    json={
        "text": "Senior backend engineer with 5 years of Python experience"
    }
)

data = response.json()
print(f"Dimensions: {data['dimensions']}")    # 384
print(f"First 5 values: {data['vector'][:5]}")
```

> **Note:** The first time you run the service, the model downloads from HuggingFace (~90MB). This happens once and is cached locally. Subsequent starts are instant.

---

## Part 2 — CV Intelligence API

> This is the core service. It ingests CVs in PDF format, uses OpenAI to extract and structure their content, calls the embedding service to vectorize the candidate profile, and stores everything in Qdrant. It also exposes filtering and semantic search endpoints.
>
> The embedding service must be running on port `8001` before you start this one.

### Install dependencies

```bash
cd cv-api
pip install fastapi uvicorn openai qdrant-client python-dotenv pypdf2 python-multipart
```

Or using `requirements.txt`:

```
fastapi
uvicorn
openai
qdrant-client
python-dotenv
pypdf2
python-multipart
```

### Run the service

```bash
uvicorn main:app --reload --port 8000
```

The CV API docs will be available at [http://localhost:8000/docs](http://localhost:8000/docs).

### Running both services simultaneously

Open two terminal windows and run each service in its own terminal:

```bash
# Terminal 1
cd embedding-service
uvicorn main:app --reload --port 8001

# Terminal 2
cd cv-api
uvicorn main:app --reload --port 8000
```

---

### The CV schema

When a CV is ingested, OpenAI extracts and structures it into the following JSON schema. This is the object that gets stored as the payload in Qdrant and returned by the GET endpoints:

```json
{
  "id": "uuid-string",
  "full_name": "Ana García",
  "email": "ana@mail.com",
  "phone": "+34 612 345 678",
  "location": "Madrid, Spain",
  "current_title": "Senior Backend Engineer",
  "years_of_experience": 6,
  "summary": "Backend engineer specialised in Python and distributed systems, with experience in fintech and e-commerce. Strong background in API design and cloud infrastructure.",
  "skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "AWS", "Redis"],
  "languages": [
    { "language": "Spanish", "level": "Native" },
    { "language": "English", "level": "C1" }
  ],
  "education": [
    {
      "degree": "BSc Computer Science",
      "institution": "Universidad Politécnica de Madrid",
      "year": 2018
    }
  ],
  "experience": [
    {
      "title": "Senior Backend Engineer",
      "company": "Fintech Startup",
      "start_year": 2021,
      "end_year": null,
      "description": "Led the design and implementation of a real-time payments API handling 10k req/s."
    },
    {
      "title": "Backend Developer",
      "company": "E-commerce Platform",
      "start_year": 2018,
      "end_year": 2021,
      "description": "Built and maintained microservices for order management and inventory."
    }
  ],
  "indexed_at": "2026-03-31T10:00:00"
}
```

> **Why this schema matters:** every field is stored in the Qdrant payload. This means you can filter by `years_of_experience`, `current_title`, `skills`, `location`, and more — without needing a separate database.

### Qdrant collection setup

Before ingesting any CVs, you need a collection in Qdrant configured to match the embedding model's output dimensions. The `all-MiniLM-L6-v2` model produces vectors of **384 dimensions**.

Create the collection once at startup inside `main.py`:

```python
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

client.recreate_collection(
    collection_name="candidates",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
)
```

---

## Endpoints to implement

> The following endpoints define the full API surface of the CV Intelligence API. The implementation is yours — use the CV schema above, the Qdrant client, the OpenAI client, and the embedding service as your building blocks.

---

### `POST /candidates/ingest`

**What it does:** Accepts a CV in PDF format, extracts its text, sends it to OpenAI to structure it under the schema above, calls the embedding service to vectorize the `summary` field, and indexes the result in Qdrant.

**Input:** A PDF file uploaded as `multipart/form-data`

**Steps the endpoint must perform:**
1. Extract raw text from the PDF
2. Call OpenAI with the raw text and a prompt that instructs it to return a JSON object matching the schema exactly
3. Generate a UUID for the candidate and attach it to the structured object
4. Call `POST http://localhost:8001/embed` with the candidate's `summary` as the text
5. Upsert the point into Qdrant: `id` = the UUID, `vector` = the embedding, `payload` = the full structured CV object
6. Return the structured CV object with a `201 Created` status

**Error cases to handle:**
- PDF is empty or unreadable → `400`
- OpenAI fails to return valid JSON → `422`
- Qdrant upsert fails → `500`

---

### `GET /candidates`

**What it does:** Returns a list of all candidates currently indexed in Qdrant, showing only their ID, name, and current title for quick identification.

**Response example:**
```json
[
  { "id": "abc-123", "full_name": "Ana García", "current_title": "Senior Backend Engineer" },
  { "id": "def-456", "full_name": "Luis Martín", "current_title": "Data Scientist" }
]
```

**Notes:** Use Qdrant's `scroll` method to paginate through all points without a vector query.

---

### `GET /candidates/{candidate_id}`

**What it does:** Returns the full structured CV object for a single candidate by ID.

**Error cases to handle:**
- Candidate not found → `404` with a descriptive message

---

### `DELETE /candidates/{candidate_id}`

**What it does:** Removes a candidate from Qdrant by ID.

**Response:** `204 No Content` on success.

**Error cases to handle:**
- Candidate not found → `404`

---

### `PUT /candidates/{candidate_id}`

**What it does:** Accepts a new PDF for an existing candidate, re-runs the full ingestion pipeline (OpenAI extraction + embedding), and replaces the existing point in Qdrant with the updated data. The candidate ID stays the same.

**Notes:**
- This is essentially the same pipeline as `POST /candidates/ingest` but targets an existing ID
- If the candidate does not exist → `404`
- Reuse the same ID when upserting into Qdrant so the old point is replaced

---

### `GET /candidates/search`

**What it does:** Filters candidates using structured criteria against the Qdrant payload. This is a **metadata filter search** — no vectors involved, no calls to the embedding service.

**Query parameters:**

| Parameter | Type | Description |
|---|---|---|
| `min_experience` | `int` | Minimum years of experience |
| `max_experience` | `int` | Maximum years of experience |
| `current_title` | `str` | Partial match on job title (e.g. `"engineer"`) |
| `skills` | `list[str]` | Candidate must have ALL of these skills |
| `location` | `str` | Partial match on location |
| `language` | `str` | Candidate must speak this language |
| `limit` | `int` | Max results to return (default 10) |

**Notes:**
- Use Qdrant's `Filter` and `FieldCondition` to build the query dynamically — only apply conditions for parameters that were actually provided
- Return the full CV object for each match

---

### `POST /candidates/match`

**What it does:** Given a job description in plain text, finds the K most semantically similar candidates in Qdrant. This is a **vector search** — the job description gets embedded and compared against the candidate summary vectors stored in Qdrant.

**Request body:**
```json
{
  "job_description": "We are looking for a senior Python engineer with experience in building scalable APIs and working with cloud infrastructure. Knowledge of PostgreSQL and Docker is a plus.",
  "k": 5
}
```

**Steps the endpoint must perform:**
1. Call `POST http://localhost:8001/embed` with the `job_description` as text
2. Query Qdrant with the resulting vector, requesting the top `k` results
3. Return the matched candidates with their full CV payload and their similarity score

**Response example:**
```json
[
  {
    "score": 0.91,
    "candidate": { "...full CV object..." }
  },
  {
    "score": 0.87,
    "candidate": { "...full CV object..." }
  }
]
```

**Notes:**
- The `score` field comes directly from Qdrant's search result — a higher score means more similar to the job description
- The call to the embedding service here is identical to the one in the ingest endpoint — extract it into a shared helper function to avoid repetition

---

## Bonus — hybrid search

Extend `POST /candidates/match` to accept optional filter parameters alongside the job description. The endpoint should perform a **hybrid search**: vector similarity combined with metadata filtering in a single Qdrant query.

```json
{
  "job_description": "Senior Python engineer with cloud experience",
  "k": 5,
  "min_experience": 4,
  "skills": ["Docker", "AWS"]
}
```

Qdrant supports this natively via a `query_filter` passed alongside the vector. This is how production recruitment tools actually work: semantic understanding of the role combined with hard filters on experience and skills.

---

## Manual final test

Open two tabs in your browser: `http://localhost:8001/docs` (embedding service) and `http://localhost:8000/docs` (CV API). Keep both open throughout.

---

### 1. Verify both services are alive

In the embedding service tab, call `GET /` — you should get `{"status": "ok", "model": "all-MiniLM-L6-v2"}`.

In the CV API tab, call `GET /` — you should get the welcome message.

---

### 2. Sanity check the embedding service

Still in `http://localhost:8001/docs`, call `POST /embed` with this body:

```json
{ "text": "hello world" }
```

Count the length of the returned vector — it must be exactly **384**. If it's a different number, your Qdrant collection will be misconfigured. Fix this before moving on.

---

### 3. Ingest the four CVs

In the CV API tab (`http://localhost:8000/docs`), find `POST /candidates/ingest`. For each of the four PDFs, click **Try it out**, upload the file, and hit **Execute**. Do them one at a time and after each one:

- Confirm the response status is **201**
- Copy the `id` field from the response and save it somewhere — you'll need these IDs for the next steps. Label them clearly: `ana_id`, `luis_id`, `sophie_id`, `carlos_id`
- Skim the returned JSON to verify OpenAI structured it correctly: check that `current_title`, `skills`, and `years_of_experience` look right

Order: Ana → Luis → Sophie → Carlos.

---

### 4. List all candidates

Call `GET /candidates`. You should see exactly four entries, each with an `id`, `full_name`, and `current_title`. Cross-check that the four names match the CVs you uploaded.

---

### 5. Fetch a single candidate

Call `GET /candidates/{candidate_id}` using `ana_id`. Verify you get her full structured CV back with all fields populated — experience, education, skills, languages, everything.

Now call it again with a made-up ID like `00000000-0000-0000-0000-000000000000`. Confirm you get a **404** with a clear error message — not a 500, not an empty response.

---

### 6. Test metadata filtering

Call `GET /candidates/search` with the following combinations, checking that only the expected candidates come back each time:

First, filter by experience: `min_experience=5`. Only Ana (6 years) and Carlos (8 years) should appear — Luis and Sophie have fewer.

Then filter by location: `location=Spain`. Ana, Luis, and Carlos should appear. Sophie (Berlin) should not.

Then combine both: `min_experience=5` and `location=Spain`. Only Ana and Carlos.

Then filter by skill: `skills=Kubernetes`. Only Carlos should appear.

---

### 7. Test semantic search

Call `POST /candidates/match` with this body:

```json
{
  "job_description": "We need a senior Python backend engineer with experience in cloud infrastructure and API design.",
  "k": 3
}
```

Ana should rank first or very high — her profile is the closest match semantically. Carlos may also appear given his cloud infrastructure background. Luis might appear if his ML engineering background overlaps enough. Sophie (TypeScript/Node) should rank lowest or not appear at all.

Now try a very different job description to confirm the rankings actually shift:

```json
{
  "job_description": "Looking for a Kubernetes and infrastructure expert to manage our cloud platform and CI/CD pipelines.",
  "k": 3
}
```

This time Carlos should rank first. The results should look noticeably different from the previous query — if the top 3 are identical in both, something is wrong with the vector search.

---

### 8. Update a CV

Call `PUT /candidates/{candidate_id}` using `sophie_id`, and upload Sophie's PDF again (simulating a re-submission). Confirm the response returns her updated CV with the same ID — the ID must not change. Call `GET /candidates/{sophie_id}` afterwards to confirm the data is still there and consistent.

Now try the same PUT with a fake ID. Confirm you get a **404**.

---

### 9. Delete a candidate

Call `DELETE /candidates/{candidate_id}` using `luis_id`. Confirm the response is **204 No Content** — no body, just the status code.

Call `GET /candidates/{luis_id}` immediately after. Confirm you get a **404** — he's gone.

Call `GET /candidates` and confirm only three candidates remain.

---

### 10. Final search after deletion

Call `POST /candidates/match` again with the same ML-flavoured job description from step 7:

```json
{
  "job_description": "We need a senior Python backend engineer with experience in cloud infrastructure and API design.",
  "k": 3
}
```

Luis should no longer appear in the results. If he does, the delete didn't propagate correctly to Qdrant.
