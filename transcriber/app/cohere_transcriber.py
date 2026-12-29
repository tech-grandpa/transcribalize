"""Local Cohere Transcribe 2 Nano file transcription and word alignment."""

from __future__ import annotations

import wave
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from .hf_cache import load_cached_first

COHERE_NANO = "cohere-transcribe-2.0-nano"
MODEL_ID = f"CohereLabs/{COHERE_NANO}"
MAX_BATCH_SECONDS = 180


@cache
def _load_bundle():
    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, CohereAsrV2Processor
    except ImportError as exc:
        raise RuntimeError(
            "Cohere Transcribe 2 Nano requires Transformers >= 5.27 and TorchAudio. "
            "Install requirements-optional-asr.txt or rebuild with INSTALL_OPTIONAL_ASR=true."
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    processor = load_cached_first(CohereAsrV2Processor.from_pretrained, MODEL_ID)
    # Native PyTorch operations work offline without downloading or compiling Hub kernels.
    model = load_cached_first(
        AutoModelForSpeechSeq2Seq.from_pretrained,
        MODEL_ID,
        device_map=device,
        dtype=dtype,
        use_kernels=False,
    )
    return torch, processor, model.eval()


def _audio_batches(wav: wave.Wave_read):
    """Bound the number of processor chunks sent to the GPU in one call."""
    rate = wav.getframerate()
    while wav.tell() < wav.getnframes():
        start = wav.tell()
        data = wav.readframes(MAX_BATCH_SECONDS * rate)
        audio = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        if not len(audio):
            break
        if wav.tell() < wav.getnframes():
            # Cut in the quietest 100 ms of the last five seconds. Re-read the
            # remainder in the next batch so no speech is dropped or duplicated.
            window = rate // 10
            tail = audio[-5 * rate :].reshape(-1, window)
            quiet = int(np.argmin(np.mean(tail**2, axis=1)))
            audio = audio[: len(audio) - tail.size + quiet * window + window // 2]
            wav.setpos(start + len(audio))
        yield start / rate, wav.tell() / rate, audio


def transcribe(
    audio_path: Path,
    *,
    language: str | None = None,
    word_timestamps: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Transcribe a prepared 16 kHz mono PCM WAV and optionally align its words."""
    torch, processor, model = _load_bundle()
    language = None if language == "auto" else language
    segments = []
    words = []
    with wave.open(str(audio_path), "rb") as wav, torch.inference_mode():
        duration = wav.getnframes() / wav.getframerate()
        for start, end, audio in _audio_batches(wav):
            inputs = processor.apply_transcription_request(audio, language=language).to(
                model.device, dtype=model.dtype
            )
            outputs = model.generate(**inputs, return_alignment_logits=word_timestamps)
            chunk_index = inputs["audio_chunk_index"]
            if word_timestamps:
                # The processor rejoins its own chunks and returns batch-relative times.
                texts = processor.decode(outputs.sequences, skip_special_tokens=True)
                aligned = processor.align_word_timestamps(
                    texts,
                    outputs.alignment_logits,
                    inputs["attention_mask"],
                    language=language,
                    audio_chunk_index=chunk_index,
                )[0]
                text = aligned["text"]
                for word in aligned["chunks"]:
                    left, right = word["timestamp"]
                    words.append(
                        {
                            "text": word["text"],
                            "start": round(start + left, 3),
                            "end": round(start + right, 3),
                        }
                    )
            else:
                text = processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=chunk_index)[0]
            if text.strip():
                segments.append({"start": start, "end": end, "text": text})
            del inputs, outputs

    info = {
        "language": language,
        "language_probability": None,
        "duration": duration,
        "provider": COHERE_NANO,
        "model": MODEL_ID,
    }
    if word_timestamps:
        info["words"] = words
    return segments, info
