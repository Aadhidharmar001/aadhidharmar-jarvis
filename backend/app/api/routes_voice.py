from __future__ import annotations

from fastapi import APIRouter, Depends

from app.security.auth import require_auth

router = APIRouter(prefix="/api/voice", tags=["voice"])


@router.get("/capabilities")
async def voice_capabilities(_: str = Depends(require_auth)) -> dict:
    """Report available Speech-to-Text and Text-to-Speech capabilities."""
    return {
        "stt": {
            "primary": "browser_web_speech",
            "local_optional": "faster_whisper",
            "local_installed": False,
        },
        "tts": {
            "primary": "browser_speech_synthesis",
            "local_optional": "piper",
            "local_installed": False,
        },
        "wake_word": {
            "supported": True,
            "mode": "browser_continuous_keyword",
            "trigger_phrase": "jarvis",
            "status": "ready",
        },
    }
