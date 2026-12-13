"""Deterministic normalization and path-safety helpers."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

# All Unicode dash/hyphen/minus code points normalized to ASCII '-'
_DASH_TRANSLATION = str.maketrans({
    "\u2010": "-",  # hyphen
    "\u2011": "-",  # non-breaking hyphen
    "\u2012": "-",  # figure dash
    "\u2013": "-",  # en dash
    "\u2014": "-",  # em dash
    "\u2015": "-",  # horizontal bar
    "\u2212": "-",  # minus sign
    "\ufe58": "-",  # small em dash
    "\ufe63": "-",  # small hyphen-minus
    "\uff0d": "-",  # fullwidth hyphen-minus
})

_PUNCT_TRANSLATION = str.maketrans({
    "\u2018": "'",  # left single quotation mark
    "\u2019": "'",  # right single quotation mark
    "\u201a": "'",  # single low-9 quotation mark
    "\u201b": "'",  # single high-reversed-9 quotation mark
    "\u201c": '"',  # left double quotation mark
    "\u201d": '"',  # right double quotation mark
    "\u201e": '"',  # double low-9 quotation mark
    "\u201f": '"',  # double high-reversed-9 quotation mark
    "\u00a0": " ",  # non-breaking space
    "\u200b": "",   # zero-width space
    "\u2026": "...",  # horizontal ellipsis
})

_MULTI_SPACE_RE = re.compile(r"\s+")
_AGE_BAND_DASH_RE = re.compile(r"\s*-\s*")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv"}


def normalize_dashes(text: str | None) -> str | None:
    """Normalize Unicode dash characters to ASCII '-' while preserving None."""
    if text is None:
        return None
    return text.translate(_DASH_TRANSLATION)


def normalize_matching_text(text: str | None) -> str | None:
    """Normalize Unicode quotes, dashes, and whitespace for deterministic matching.

    Original raw text must always be kept separately for citations and evidence.
    """
    if text is None:
        return None
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.translate(_DASH_TRANSLATION).translate(_PUNCT_TRANSLATION)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_categorical(text: str | None) -> str | None:
    """Normalize categorical labels (dashes, whitespace, smart punctuation)."""
    if text is None:
        return None
    cleaned = normalize_matching_text(text)
    return cleaned if cleaned != "" else None


def normalize_age_band(age_band: str | None) -> str | None:
    """Normalize age-band labels (e.g., '18–24' -> '18-24', '55 +' -> '55+')."""
    if age_band is None:
        return None
    cleaned = normalize_matching_text(age_band)
    if not cleaned:
        return None
    cleaned = _AGE_BAND_DASH_RE.sub("-", cleaned)
    cleaned = re.sub(r"\s*\+\s*$", "+", cleaned)
    return cleaned


def normalize_language_tag(tag: str | None) -> str | None:
    """Normalize BCP-47 language tags without inferring missing tags or regions.

    - None or empty string -> None (never inferred from market/country).
    - Bare code like 'en' or 'vi' -> 'en', 'vi' (never guessed as 'en-US').
    - Subtags like 'en_us' or 'EN-us' -> 'en-US'; script subtags like 'zh-hans-cn' -> 'zh-Hans-CN'.
    """
    if tag is None:
        return None
    raw = normalize_matching_text(tag)
    if not raw:
        return None
    parts = [p for p in re.split(r"[-_]", raw) if p]
    if not parts:
        return None
    normalized_parts: list[str] = [parts[0].lower()]
    for sub in parts[1:]:
        if len(sub) == 4 and sub.isalpha():
            normalized_parts.append(sub.capitalize())
        elif (len(sub) == 2 and sub.isalpha()) or (len(sub) == 3 and sub.isdigit()):
            normalized_parts.append(sub.upper())
        else:
            normalized_parts.append(sub.lower())
    return "-".join(normalized_parts)


def to_decimal(value: Any, *, field_name: str = "value") -> Decimal | None:
    """Convert numeric or numeric-string values into exact Decimal, preserving None/empty."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise ValueError(f"Boolean cannot be converted to Decimal for {field_name}")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            return None
        try:
            return Decimal(stripped)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid Decimal string {value!r} for {field_name}") from exc
    raise TypeError(f"Unsupported type {type(value).__name__} for Decimal field {field_name}")


def to_int(value: Any, *, field_name: str = "value") -> int | None:
    """Convert integer or integer-string values into int, preserving None/empty."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Boolean cannot be converted to int for {field_name}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            return None
        return int(stripped)
    raise TypeError(f"Unsupported type {type(value).__name__} for int field {field_name}")


def is_valid_iso_date(value: str | None) -> bool:
    """Return True if value matches YYYY-MM-DD."""
    return bool(value and _ISO_DATE_RE.match(value.strip()))


def split_media_paths(raw_media_path: str | None) -> list[str]:
    """Split newline-separated media_path values into ordered individual paths.

    Empty strings or None produce an empty list [].
    """
    if not raw_media_path:
        return []
    parts = [line.strip() for line in raw_media_path.replace("\r\n", "\n").split("\n")]
    return [p for p in parts if p]


def validate_media_asset_path(
    rel_path: str,
    *,
    dataset_dir: Path,
    media_dir: Path,
) -> dict[str, Any]:
    """Validate that a single relative media path stays inside dataset/media/ and exists."""
    cleaned_rel = rel_path.strip().replace("\\", "/")
    if not cleaned_rel or "\x00" in cleaned_rel:
        return {
            "raw_path": rel_path,
            "norm_path": cleaned_rel,
            "path_safe": False,
            "exists": False,
            "media_type": "unknown",
            "file_size_bytes": None,
            "error": "empty_or_null_byte_path",
        }

    # Block absolute paths, Windows drive prefixes, and parent traversal before resolution too
    if cleaned_rel.startswith("/") or (len(cleaned_rel) >= 2 and cleaned_rel[1] == ":"):
        return {
            "raw_path": rel_path,
            "norm_path": cleaned_rel,
            "path_safe": False,
            "exists": False,
            "media_type": "unknown",
            "file_size_bytes": None,
            "error": "absolute_path_disallowed",
        }

    if ".." in Path(cleaned_rel).parts:
        return {
            "raw_path": rel_path,
            "norm_path": cleaned_rel,
            "path_safe": False,
            "exists": False,
            "media_type": "unknown",
            "file_size_bytes": None,
            "error": "path_traversal_disallowed",
        }

    media_root = media_dir.resolve()
    candidate = (dataset_dir / cleaned_rel).resolve()
    try:
        is_inside_media = candidate.is_relative_to(media_root)
    except ValueError:
        is_inside_media = False

    if not is_inside_media:
        return {
            "raw_path": rel_path,
            "norm_path": cleaned_rel,
            "path_safe": False,
            "exists": False,
            "media_type": "unknown",
            "file_size_bytes": None,
            "error": "escapes_media_directory",
        }

    exists = candidate.is_file()
    ext = candidate.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        media_type = "image"
    elif ext in VIDEO_EXTENSIONS:
        media_type = "video"
    else:
        media_type = "unknown"

    size_bytes = candidate.stat().st_size if exists else None
    return {
        "raw_path": rel_path,
        "norm_path": cleaned_rel,
        "path_safe": True,
        "exists": exists,
        "media_type": media_type,
        "file_size_bytes": size_bytes,
        "error": None if exists else "file_not_found",
    }
