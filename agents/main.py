"""Service 4 : agent-orchestrator. POST /orchestrate -> rapport validé (AnalysisReport)."""
import logging
import os
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

import clients
from graph import run
from schemas import AnalysisReport, OrchestrateRequest
from tracking import log_run

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agent-orchestrator")

app = FastAPI(title="CardioAgent-Ops Agent Orchestrator", version="1.0.0")
MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_MB", "10")) * 1024 * 1024


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalysisReport)
def analyze(request_id: str = Form(..., min_length=1), file: UploadFile = File(...)):
    logger.info("[%s] orchestration audio démarrée", request_id)
    if Path(file.filename or "").suffix.lower() != ".wav":
        raise HTTPException(415, "Seuls les fichiers .wav sont acceptés.")

    audio_bytes = file.file.read(MAX_AUDIO_BYTES + 1)
    if not audio_bytes:
        raise HTTPException(422, "Le fichier audio est vide.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Fichier audio trop volumineux.")

    try:
        audio_features = clients.predict_audio(file.filename or "audio.wav", audio_bytes)
    except (httpx.ConnectError, httpx.TimeoutException) as e:
        logger.error("[%s] audio-engine indisponible : %s", request_id, e)
        raise HTTPException(503, "audio-engine indisponible.") from e
    except httpx.HTTPStatusError as e:
        logger.error("[%s] erreur audio-engine : %s", request_id, e)
        raise HTTPException(502, "Erreur retournée par audio-engine.") from e
    except ValueError as e:
        logger.error("[%s] réponse audio-engine invalide : %s", request_id, e)
        raise HTTPException(502, "Réponse audio-engine invalide.") from e

    return _run_graph(request_id, audio_features)


@app.post("/orchestrate", response_model=AnalysisReport)
def orchestrate(req: OrchestrateRequest):
    logger.info("[%s] orchestration démarrée", req.request_id)
    return _run_graph(req.request_id, req.audio_features.model_dump())


def _run_graph(request_id: str, audio_features: dict) -> dict:
    try:
        final = run(request_id, audio_features)
    except (httpx.ConnectError, httpx.TimeoutException) as e:
        logger.error("[%s] service en aval indisponible : %s", request_id, e)
        raise HTTPException(503, "rag-engine ou llm-server indisponible.") from e
    except httpx.HTTPStatusError as e:
        logger.error("[%s] erreur service en aval : %s", request_id, e)
        raise HTTPException(502, "Erreur retournée par rag-engine ou llm-server.") from e
    except ValueError as e:
        logger.error("[%s] réponse service en aval invalide : %s", request_id, e)
        raise HTTPException(502, "Réponse invalide d'un service en aval.") from e
    log_run(final)
    return final["report"]
