"""Clients vers audio-engine, rag-engine et llm-server, avec mode mock.

USE_MOCKS=true  -> aucune dépendance réseau (développement / tests / CI).
USE_MOCKS=false -> vrais appels (CNN ONNX + RAG hybride + Ollama).
"""
import json
import os

import httpx

TIMEOUT = httpx.Timeout(120.0, connect=5.0)   # un LLM 7B sur CPU peut être lent

MOCK_PASSAGES = [
    {"source": "ESC Guidelines 2021 - Valvular Heart Disease",
     "excerpt": "Un souffle systolique associé à des symptômes impose une échocardiographie transthoracique.",
     "similarity_score": 0.91},
    {"source": "ESC Guidelines 2021 - Heart Failure",
     "excerpt": "Toute suspicion de dysfonction cardiaque doit conduire à une évaluation cardiologique spécialisée.",
     "similarity_score": 0.84},
    {"source": "ESC Guidelines 2021 - Cardiovascular Prevention",
     "excerpt": "En l'absence d'anomalie, un suivi clinique de routine est suffisant.",
     "similarity_score": 0.62},
]


def _mocks() -> bool:
    return os.getenv("USE_MOCKS", "true").lower() == "true"


def predict_audio(filename: str, audio_bytes: bytes) -> dict:
    if _mocks():
        return {
            "predicted_class": "anormal",
            "confidence": 0.87,
            "probabilities": {"normal": 0.13, "anormal": 0.87},
        }

    url = os.getenv("AUDIO_ENGINE_URL", "http://audio-engine:8000")
    response = httpx.post(
        f"{url}/predict",
        files={"file": (filename, audio_bytes, "audio/wav")},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict):
        raise ValueError("Réponse audio-engine invalide : objet attendu.")

    predicted_class = result.get("predicted_class") or result.get("classe")
    confidence = result.get("confidence", result.get("confiance"))
    if predicted_class is None or confidence is None:
        raise ValueError("Réponse audio-engine invalide : classe ou confiance absente.")

    predicted_class = str(predicted_class).lower()
    if predicted_class in {"abnormal", "pathologique"}:
        predicted_class = "anormal"
    if predicted_class not in {"normal", "anormal"}:
        raise ValueError(f"Classe audio inconnue : {predicted_class}.")

    try:
        confidence = float(confidence)
    except (TypeError, ValueError) as e:
        raise ValueError("Confiance audio non numérique.") from e
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confiance audio hors de l'intervalle [0, 1].")
    confidence = round(confidence, 4)
    abnormal = confidence if predicted_class == "anormal" else 1.0 - confidence
    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": {"normal": round(1.0 - abnormal, 4), "anormal": round(abnormal, 4)},
    }


def retrieve_guidelines(query: str, k: int = 3) -> list[dict]:
    if _mocks():
        return MOCK_PASSAGES[:k]
    url = os.getenv("RAG_ENGINE_URL", "http://rag-engine:8001")
    response = httpx.post(
        f"{url}/search",
        json={"query": query, "k": k, "mode": "hybrid"},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict):
        raise ValueError("Réponse rag-engine invalide : objet attendu.")
    hits = result.get("hits")
    if not isinstance(hits, list):
        raise ValueError("Réponse rag-engine invalide : liste de résultats absente.")

    passages = []
    for hit in hits:
        if not isinstance(hit, dict):
            raise ValueError("Réponse rag-engine invalide : passage non structuré.")
        if not all(key in hit for key in ("source", "text", "score")):
            raise ValueError("Réponse rag-engine invalide : passage incomplet.")
        if not isinstance(hit["source"], str) or not isinstance(hit["text"], str):
            raise ValueError("Réponse rag-engine invalide : source ou texte incorrect.")
        try:
            score = float(hit["score"])
        except (TypeError, ValueError) as e:
            raise ValueError("Réponse rag-engine invalide : score non numérique.") from e
        passages.append({
            "source": hit["source"],
            "excerpt": hit["text"],
            "similarity_score": score,
        })
    return passages


def _mock_llm(ctx: dict) -> str:
    p = ctx.get("p_abnormal", 0.0)
    sources = ctx.get("sources", [])
    if p >= 0.8:
        risk, text = "high", "Signal fortement évocateur d'une anomalie cardiaque (souffle probable). Avis cardiologique rapide recommandé."
    elif p >= 0.5:
        risk, text = "moderate", "Signal suspect d'une anomalie cardiaque. Une évaluation cardiologique est recommandée."
    else:
        risk, text = "low", "Signal sans anomalie détectée. Un suivi clinique de routine est suffisant."
    cited = sources[:1] if p >= 0.5 else []
    return json.dumps({"diagnosis": text, "risk_level": risk, "cited_sources": cited}, ensure_ascii=False)


def call_llm(messages: list[dict], mock_context: dict | None = None) -> str:
    if _mocks():
        return _mock_llm(mock_context or {})
    url = os.getenv("LLM_SERVER_URL", "http://llm-server:11434")
    r = httpx.post(f"{url}/api/chat", timeout=TIMEOUT, json={
        "model": os.getenv("LLM_MODEL", "cardio-llm"),
        "messages": messages, "stream": False, "format": "json",
        "options": {"temperature": 0.2},
    })
    r.raise_for_status()
    return r.json()["message"]["content"]
