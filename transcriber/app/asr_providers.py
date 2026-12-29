"""Batch ASR provider selection and keyword parsing."""

from __future__ import annotations

import importlib.util
import logging
import os
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Generator, Sequence

from .cohere_transcriber import COHERE_NANO
from .transcriber import transcribe as transcribe_whisper
from .transcriber import transcribe_stream as transcribe_whisper_stream

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ASRProvider:
    id: str
    name: str
    description: str
    experimental: bool = False
    supports_keywords: bool = False
    supports_streaming: bool = True
    supports_word_timestamps: bool = False


ASR_PROVIDERS: dict[str, ASRProvider] = {
    "whisper": ASRProvider(
        id="whisper",
        name="Whisper large-v3 turbo",
        description="Default faster-whisper backend. Keyword hints are passed as hotwords.",
        supports_keywords=True,
    ),
    COHERE_NANO: ASRProvider(
        id=COHERE_NANO,
        name="Cohere Transcribe 2 Nano",
        description="Local multilingual file transcription with optional word timestamps.",
        experimental=True,
        supports_streaming=False,
        supports_word_timestamps=True,
    ),
    "parakeet-tdt-0.6b-v3": ASRProvider(
        id="parakeet-tdt-0.6b-v3",
        name="NVIDIA Parakeet TDT 0.6B v3",
        description="Experimental multilingual NVIDIA Parakeet backend via Transformers.",
        experimental=True,
        supports_keywords=False,
        supports_streaming=False,
    ),
    "granite-2b": ASRProvider(
        id="granite-2b",
        name="IBM Granite Speech 4.1 2B",
        description="Experimental file transcription backend with prompt-based keyword biasing.",
        experimental=True,
        supports_keywords=True,
        supports_streaming=False,
    ),
    "granite-2b-plus": ASRProvider(
        id="granite-2b-plus",
        name="IBM Granite Speech 4.1 2B Plus",
        description="Experimental Granite plus backend. Useful for rich ASR, but currently exposed as plain file transcription.",
        experimental=True,
        supports_keywords=True,
        supports_streaming=False,
    ),
}

GRANITE_PROVIDER_IDS = {"granite-2b", "granite-2b-plus"}
PARAKEET_PROVIDER_IDS = {"parakeet-tdt-0.6b-v3"}

# Modules from requirements-granite.txt that the Nano, Parakeet, and Granite
# backends import. Images built without INSTALL_GRANITE=true do not have them.
OPTIONAL_BACKEND_MODULES = ("torch", "torchaudio", "transformers")


@lru_cache(maxsize=1)
def optional_backends_installed() -> bool:
    """Return whether the Nano/Parakeet/Granite dependencies are importable."""
    return all(importlib.util.find_spec(name) is not None for name in OPTIONAL_BACKEND_MODULES)


def is_provider_available(provider_id: str) -> bool:
    return provider_id == "whisper" or optional_backends_installed()


def resolve_default_provider(configured: str | None) -> str:
    """Pick the default backend, falling back to Whisper when ASR_BACKEND cannot be used."""
    provider_id = (configured or "").strip() or "whisper"
    if provider_id not in ASR_PROVIDERS:
        logger.warning("Unknown ASR_BACKEND %r; using whisper", provider_id)
        return "whisper"
    if not is_provider_available(provider_id):
        logger.warning(
            "ASR_BACKEND=%s needs the optional dependencies from requirements-granite.txt, "
            "which are not installed; using whisper",
            provider_id,
        )
        return "whisper"
    return provider_id


DEFAULT_ASR_PROVIDER = resolve_default_provider(os.environ.get("ASR_BACKEND"))


def list_asr_providers() -> list[dict[str, Any]]:
    """Return ASR providers in UI order, flagging those whose dependencies are missing."""
    return [
        {**asdict(provider), "available": is_provider_available(provider_id)}
        for provider_id, provider in ASR_PROVIDERS.items()
    ]


def validate_asr_provider(
    provider: str | None, *, require_available: bool = False, word_timestamps: bool = False
) -> str:
    """Return a known backend ID, optionally rejecting backends that are not installed."""
    provider_id = (provider or DEFAULT_ASR_PROVIDER).strip() or DEFAULT_ASR_PROVIDER
    if provider_id not in ASR_PROVIDERS:
        valid = ", ".join(ASR_PROVIDERS)
        raise ValueError(f"Invalid ASR backend: {provider_id}. Valid: {valid}")
    if require_available and not is_provider_available(provider_id):
        raise ValueError(
            f"ASR backend {provider_id} is not installed on this server. Install "
            "requirements-granite.txt, or rebuild the Docker image with INSTALL_GRANITE=true."
        )
    if word_timestamps and not ASR_PROVIDERS[provider_id].supports_word_timestamps:
        raise ValueError(f"ASR backend {provider_id} does not support word timestamps")
    return provider_id


def parse_keyword_bias(raw_keywords: str | Sequence[str] | None) -> list[str]:
    """Parse comma/newline separated keyword hints, preserving order and case."""
    if raw_keywords is None:
        return []
    if isinstance(raw_keywords, str):
        candidates = re.split(r"[,\n\r]+", raw_keywords)
    else:
        candidates = []
        for item in raw_keywords:
            candidates.extend(re.split(r"[,\n\r]+", item))

    keywords: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        keyword = " ".join(candidate.strip().split())
        key = keyword.casefold()
        if keyword and key not in seen:
            keywords.append(keyword)
            seen.add(key)
    return keywords


def transcribe_file(
    audio_path: Path,
    *,
    provider: str | None = None,
    language: str | None = None,
    keyword_bias: Sequence[str] | None = None,
    word_timestamps: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Transcribe a prepared WAV file through the selected batch ASR provider."""
    provider_id = validate_asr_provider(provider, word_timestamps=word_timestamps)
    if provider_id == "whisper":
        return transcribe_whisper(audio_path, language=language, keyword_bias=keyword_bias)
    if provider_id == COHERE_NANO:
        from .cohere_transcriber import transcribe as transcribe_cohere

        return transcribe_cohere(audio_path, language=language, word_timestamps=word_timestamps)
    if provider_id in PARAKEET_PROVIDER_IDS:
        from .parakeet_transcriber import transcribe as transcribe_parakeet

        return transcribe_parakeet(
            audio_path,
            language=language,
            keyword_bias=keyword_bias,
        )

    from .granite_transcriber import transcribe as transcribe_granite

    return transcribe_granite(
        audio_path,
        provider=provider_id,
        language=language,
        keyword_bias=keyword_bias,
    )


def transcribe_file_stream(
    audio_path: Path,
    *,
    provider: str | None = None,
    language: str | None = None,
    keyword_bias: Sequence[str] | None = None,
    word_timestamps: bool = False,
) -> Generator[tuple[dict[str, Any] | None, dict[str, Any] | None], None, None]:
    """
    Transcribe a prepared WAV file and yield segment events.

    Batch providers finish inference before yielding metadata and segments.
    """
    provider_id = validate_asr_provider(provider, word_timestamps=word_timestamps)
    if provider_id == "whisper":
        yield from transcribe_whisper_stream(audio_path, language=language, keyword_bias=keyword_bias)
        return

    segments, info = transcribe_file(
        audio_path,
        provider=provider_id,
        language=language,
        keyword_bias=keyword_bias,
        word_timestamps=word_timestamps,
    )
    yield None, info
    for segment in segments:
        yield segment, None
