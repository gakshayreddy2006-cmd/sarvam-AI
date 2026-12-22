"""
Sarvam AI Startup — Text Summarization REST API (FastAPI + Swagger Docs).

Endpoints:
  GET  /            Basic service metadata and link to Swagger UI (/docs)
  GET  /health      Health check for readiness probes
  POST /summarize   Condense a long English or Hindi article into 3-5 sentences
"""

from __future__ import annotations

import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.summarizer import summarize_text

app = FastAPI(
    title="Sarvam AI Startup — Text Summarization API",
    description=(
        "REST API that condenses long articles into 3–5 sentence summaries. "
        "Supports **English (`en`)** and **Hindi (`hi`)** with auto-detection, "
        "designed to return summaries in **under 2 seconds**."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


class SummarizeRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=30,
        description="Long article text to summarize (English or Hindi).",
        json_schema_extra={
            "example": (
                "Bengaluru has emerged as India's leading deep-tech and artificial intelligence hub "
                "over the past decade. Startups across the city are building foundational models "
                "tailored for regional Indian languages such as Hindi, Tamil, Telugu, and Kannada. "
                "Investors have poured significant seed and Series A funding into teams tackling "
                "low-resource NLP challenges. Unlike global English-first systems, these models "
                "aim to serve hundreds of millions of non-English speakers across mobile devices. "
                "Experts say reliable, fast summarization APIs will accelerate enterprise adoption "
                "in media, governance, and education."
            )
        },
    )
    language: Literal["auto", "en", "hi"] = Field(
        default="auto",
        description="Language code: 'en' (English), 'hi' (Hindi), or 'auto' (detect).",
    )
    num_sentences: int = Field(
        default=3,
        ge=3,
        le=5,
        description="Target summary length in sentences (allowed range: 3 to 5).",
    )


class SummarizeResponse(BaseModel):
    summary: str = Field(..., description="Generated 3–5 sentence summary.")
    language: Literal["en", "hi"] = Field(..., description="Detected or requested language.")
    sentence_count: int = Field(..., description="Number of sentences in the summary.")
    input_sentence_count: int = Field(..., description="Number of sentences in input article.")
    input_word_count: int = Field(..., description="Word count of input article.")
    summary_word_count: int = Field(..., description="Word count of generated summary.")
    compression_ratio: float = Field(..., description="Summary words / input words.")
    latency_ms: float = Field(..., description="End-to-end summarization latency in milliseconds.")
    under_2_seconds: bool = Field(..., description="True when latency_ms < 2000.")
    method: str = Field(..., description="Summarization engine identifier.")


@app.get("/", tags=["Meta"])
def root() -> dict:
    return {
        "service": "Sarvam AI Startup — Text Summarization API",
        "version": "1.0.0",
        "supported_languages": ["en", "hi"],
        "swagger_docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["Meta"])
def health() -> dict:
    return {"status": "ok", "supported_languages": ["en", "hi"], "latency_sla_ms": 2000}


@app.post("/summarize", response_model=SummarizeResponse, tags=["Summarization"])
def summarize(payload: SummarizeRequest) -> SummarizeResponse:
    t0 = time.perf_counter()
    try:
        result = summarize_text(
            text=payload.text,
            language=payload.language,
            min_sentences=3,
            max_sentences=5,
            target_sentences=payload.num_sentences,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return SummarizeResponse(
        summary=result["summary"],
        language=result["language"],
        sentence_count=result["sentence_count"],
        input_sentence_count=result["input_sentence_count"],
        input_word_count=result["input_word_count"],
        summary_word_count=result["summary_word_count"],
        compression_ratio=result["compression_ratio"],
        latency_ms=latency_ms,
        under_2_seconds=latency_ms < 2000.0,
        method=result["method"],
    )
