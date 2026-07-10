"""
FastAPI application — the HTTP surface the frontend talks to.

Endpoints:
  POST /api/upload   multipart CSVs  -> session + data understanding (schema, joins)
  POST /api/query    {session_id, question} -> grounded answer (+ chart, code, verification)
  GET  /api/health   liveness
"""
from __future__ import annotations

from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .core import profiling
from .core.ingestion import clean_dataframe
from .core.orchestrator import answer as run_query
from .core.session_store import store
from .schemas import (
    ColumnSummary, DatasetSummary, JoinEdge as JoinEdgeSchema,
    QueryRequest, QueryResponse, UploadResponse,
)

app = FastAPI(title="Chat-based CSV Data Analysis", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model": settings.llm_model}


@app.post("/api/upload", response_model=UploadResponse)
async def upload(files: List[UploadFile] = File(...)) -> UploadResponse:
    if not files:
        raise HTTPException(400, "No files uploaded.")

    session = store.create()
    for f in files:
        raw = await f.read()
        if len(raw) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"{f.filename} exceeds {settings.max_upload_mb} MB.")
        try:
            df, notes = clean_dataframe(raw, f.filename or "file.csv")
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"Could not read {f.filename}: {e}")
        name = f.filename or f"file_{len(session.frames)}.csv"
        session.frames[name] = df
        session.profiles[name] = profiling.profile_dataframe(name, df, notes)

    session.joins = profiling.build_join_graph(session.profiles, session.frames)
    session.schema_hash = profiling.structural_schema_hash(session.profiles)

    return UploadResponse(
        session_id=session.session_id,
        datasets=[
            DatasetSummary(
                name=p.name, rows=p.rows,
                columns=[
                    ColumnSummary(
                        name=c.name, dtype=c.dtype, semantic_role=c.semantic_role,
                        null_pct=c.null_pct, cardinality=c.cardinality,
                        sample_values=c.sample_values,
                    ) for c in p.columns
                ],
                cleaning_notes=p.cleaning_notes,
            )
            for p in session.profiles.values()
        ],
        joins=[
            JoinEdgeSchema(
                left_file=j.left_file, left_column=j.left_column,
                right_file=j.right_file, right_column=j.right_column,
                confidence=j.confidence,
            ) for j in session.joins
        ],
    )


@app.post("/api/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    session = store.get(req.session_id)
    if session is None:
        raise HTTPException(404, "Unknown session — upload files first.")
    if not req.question.strip():
        raise HTTPException(400, "Empty question.")
    return run_query(session, req.question.strip())
