"""Output formatters for transcription results."""

from typing import Any


def format_timestamp_srt(seconds: float) -> str:
    """Format timestamp for SRT (HH:MM:SS,mmm)."""
    total_seconds, millis = divmod(round(seconds * 1000), 1000)
    minutes, secs = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_srt(segments: list[dict[str, Any]]) -> str:
    """
    Format transcription segments as SRT subtitle format.
    
    Args:
        segments: List of segment dicts with 'start', 'end', 'text' keys
        
    Returns:
        SRT formatted string
    """
    lines = []
    for i, seg in enumerate(segments, 1):
        start = format_timestamp_srt(seg["start"])
        end = format_timestamp_srt(seg["end"])
        lines.append(str(i))
        lines.append(f"{start} --> {end}")
        lines.append(seg["text"].strip())
        lines.append("")
    return "\n".join(lines)


def format_markdown(segments: list[dict[str, Any]]) -> str:
    """
    Format transcription as clean markdown text.
    
    Groups segments into paragraphs (split on longer pauses > 2s).
    
    Args:
        segments: List of segment dicts with 'start', 'end', 'text' keys
        
    Returns:
        Clean markdown formatted text
    """
    if not segments:
        return ""
    
    paragraphs = []
    current_paragraph = []
    last_end = 0.0
    
    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue
            
        # Start new paragraph if there's a gap > 2 seconds
        if current_paragraph and (seg["start"] - last_end) > 2.0:
            paragraphs.append(" ".join(current_paragraph))
            current_paragraph = []
        
        current_paragraph.append(text)
        last_end = seg["end"]
    
    # Don't forget the last paragraph
    if current_paragraph:
        paragraphs.append(" ".join(current_paragraph))
    
    return "\n\n".join(paragraphs)


def format_text(segments: list[dict[str, Any]]) -> str:
    """
    Format transcription as plain text.
    
    Args:
        segments: List of segment dicts with 'text' key
        
    Returns:
        Plain text with all segments joined
    """
    return " ".join(seg["text"].strip() for seg in segments if seg["text"].strip())


def format_json(segments: list[dict[str, Any]], info: dict[str, Any]) -> dict[str, Any]:
    """
    Format transcription as detailed JSON.
    
    Args:
        segments: List of segment dicts
        info: Transcription info dict with language, duration, etc.
        
    Returns:
        JSON-serializable dict with full transcription data
    """
    return {
        "language": info.get("language", "unknown"),
        "language_probability": info.get("language_probability"),
        "duration": info.get("duration"),
        "text": format_text(segments),
        **({"words": info["words"]} if "words" in info else {}),
        "segments": [
            {
                "id": i,
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"].strip(),
            }
            for i, seg in enumerate(segments)
        ],
    }


def format_transcription(
    segments: list[dict[str, Any]], info: dict[str, Any], output_format: str
) -> str | dict[str, Any]:
    """Format the same result for direct responses and the final SSE event."""
    if output_format == "json":
        return format_json(segments, info)
    if output_format == "srt":
        return format_srt(info.get("words", segments))

    text = format_markdown(segments) if output_format == "markdown" else format_text(segments)
    if not info.get("words"):
        return text

    # Keep the original text, including any words the model could not align.
    lines = []
    for word in info["words"]:
        start = format_timestamp_srt(word["start"]).replace(",", ".")
        end = format_timestamp_srt(word["end"]).replace(",", ".")
        lines.append(f"[{start} – {end}] {word['text']}")
    if output_format == "markdown":
        return text + "\n\n## Word timestamps\n\n" + "  \n".join(lines)
    return text + "\n\n" + "\n".join(lines)
