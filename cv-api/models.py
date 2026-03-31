from pydantic import BaseModel
from typing import Optional


class Language(BaseModel):
    language: str
    level: str


class Education(BaseModel):
    degree: str
    institution: str
    year: int


class Experience(BaseModel):
    title: str
    company: str
    start_year: int
    end_year: Optional[int]
    description: str


class Candidate(BaseModel):
    id: str
    full_name: str
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    current_title: Optional[str] = None
    years_of_experience: Optional[int] = None
    summary: Optional[str] = None
    skills: list[str] = []
    languages: list[Language] = []
    education: list[Education] = []
    experience: list[Experience] = []
    indexed_at: Optional[str] = None


class CandidateSummary(BaseModel):
    id: str
    full_name: str
    current_title: Optional[str] = None


class MatchRequest(BaseModel):
    job_description: str
    k: int = 5
    min_experience: Optional[int] = None
    max_experience: Optional[int] = None
    skills: Optional[list[str]] = None


class MatchResult(BaseModel):
    score: float
    candidate: Candidate
