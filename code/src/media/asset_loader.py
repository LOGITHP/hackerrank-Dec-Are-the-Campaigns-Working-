"""Safe media path resolution, SHA-256 hashing, and Pillow/OpenCV image preprocessing."""

from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from data_foundation.models import MediaAssetRecord
from data_foundation.normalizer import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    validate_media_asset_path,
)
from src.config import Settings, get_settings
from src.data.canonical_models import MediaAsset


class MediaError(RuntimeError):
    """Base error raised by the multimodal media processing pipeline."""


class MediaPathError(ValueError):
    """Raised when a media path fails containment, traversal, or type checks."""


class MediaNotFoundError(FileNotFoundError):
    """Raised when a validated media asset path does not exist on disk."""


class MediaProcessingError(MediaError):
    """Raised when Pillow, OpenCV, or FFmpeg fails to decode/process a media file."""


class ResolvedMediaAsset(BaseModel):
    """Validated media asset anchored strictly inside dataset/media/."""

    model_config = ConfigDict(frozen=True)

    raw_path: str
    norm_path: str
    resolved_path: Path
    media_type: Literal["image", "video", "unknown"]
    file_size_bytes: int
    sha256: str


class PreparedImage(BaseModel):
    """Preprocessed RGB image bounded by max_image_edge_px with OpenCV diagnostics."""

    asset_path: str
    resolved_path: Path
    sha256: str
    original_width: int
    original_height: int
    width: int
    height: int
    was_resized: bool
    mime_type: str
    image_bytes: bytes = Field(default=b"", repr=False)
    base64_data_url: str = Field(default="", repr=False)
    sharpness_laplacian_var: float | None = None
    mean_brightness: float | None = None
    notes: list[str] = Field(default_factory=list)


def compute_file_sha256(file_path: Path, *, chunk_size: int = 65536) -> str:
    """Compute hex SHA-256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def encode_image_bytes_to_data_url(raw_bytes: bytes, mime_type: str = "image/jpeg") -> str:
    """Encode image bytes as an RFC 2397 base64 data URL."""
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


def _extract_raw_media_reference(
    asset: str | Path | MediaAsset | MediaAssetRecord,
    *,
    settings: Settings,
) -> tuple[str, Path | None]:
    if isinstance(asset, (MediaAsset, MediaAssetRecord)):
        if not asset.path_safe:
            raise MediaPathError(f"MediaAsset failed path_safe validation: {asset.raw_path!r}")
        ref = asset.norm_path or asset.raw_path
        return ref, None

    if isinstance(asset, Path):
        raw_str = str(asset)
        if "\x00" in raw_str or ".." in asset.parts:
            raise MediaPathError(f"Unsafe path traversal in media Path: {asset!r}")
        if asset.is_absolute():
            media_root = settings.media_dir.resolve()
            dataset_root = settings.dataset_dir.resolve()
            resolved = asset.resolve()
            if not resolved.is_relative_to(media_root):
                raise MediaPathError(
                    f"Media path escapes media directory {media_root}: {resolved}"
                )
            if resolved.is_relative_to(dataset_root):
                return resolved.relative_to(dataset_root).as_posix(), resolved
            return f"media/{resolved.relative_to(media_root).as_posix()}", resolved
        return asset.as_posix(), None

    if isinstance(asset, str):
        return asset, None

    raise TypeError(f"Unsupported media asset reference type: {type(asset).__name__}")


def resolve_safe_media_path(
    asset: str | Path | MediaAsset | MediaAssetRecord,
    *,
    settings: Settings | None = None,
    expected_type: Literal["image", "video"] | None = None,
) -> ResolvedMediaAsset:
    """Validate strict containment inside dataset/media/ and return resolved asset metadata."""
    cfg = settings or get_settings()
    rel_ref, pre_resolved = _extract_raw_media_reference(asset, settings=cfg)

    media_root = cfg.media_dir.resolve()
    if pre_resolved is not None and not pre_resolved.is_relative_to(cfg.dataset_dir.resolve()):
        # Path came from an absolute Path explicitly inside an isolated cfg.media_dir
        if not pre_resolved.is_relative_to(media_root):
            raise MediaPathError(f"Media path escapes media directory: {pre_resolved}")
        if not pre_resolved.is_file():
            raise MediaNotFoundError(f"Media file not found: {pre_resolved}")
        ext = pre_resolved.suffix.lower()
        media_type: Literal["image", "video", "unknown"] = (
            "image"
            if ext in IMAGE_EXTENSIONS
            else ("video" if ext in VIDEO_EXTENSIONS else "unknown")
        )
        if expected_type is not None and media_type != expected_type:
            raise MediaPathError(
                f"Expected media_type={expected_type!r}, got {media_type!r} for {rel_ref!r}"
            )
        return ResolvedMediaAsset(
            raw_path=str(asset),
            norm_path=rel_ref,
            resolved_path=pre_resolved,
            media_type=media_type,
            file_size_bytes=pre_resolved.stat().st_size,
            sha256=compute_file_sha256(pre_resolved),
        )

    validation = validate_media_asset_path(
        rel_ref,
        dataset_dir=cfg.dataset_dir,
        media_dir=cfg.media_dir,
    )
    if not validation["path_safe"]:
        raise MediaPathError(
            f"Unsafe media path {rel_ref!r}: {validation.get('error') or 'path_unsafe'}"
        )

    resolved_path = (cfg.dataset_dir / validation["norm_path"]).resolve()
    if not resolved_path.is_relative_to(media_root):
        raise MediaPathError(
            f"Resolved media path escapes media directory {media_root}: {resolved_path}"
        )
    if not validation["exists"] or not resolved_path.is_file():
        raise MediaNotFoundError(f"Media file not found on disk: {validation['norm_path']!r}")

    detected_type: Literal["image", "video", "unknown"] = validation["media_type"]
    if expected_type is not None and detected_type != expected_type:
        raise MediaPathError(
            f"Expected media_type={expected_type!r}, got {detected_type!r} for {validation['norm_path']!r}"
        )

    return ResolvedMediaAsset(
        raw_path=str(validation["raw_path"]),
        norm_path=str(validation["norm_path"]),
        resolved_path=resolved_path,
        media_type=detected_type,
        file_size_bytes=int(validation["file_size_bytes"] or resolved_path.stat().st_size),
        sha256=compute_file_sha256(resolved_path),
    )


def _flatten_to_rgb(image: Image.Image) -> Image.Image:
    """Normalize image orientation and composite alpha channels cleanly onto white RGB."""
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode in {"RGBA", "LA"} or (
        oriented.mode == "P" and "transparency" in oriented.info
    ):
        rgba = oriented.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    if oriented.mode != "RGB":
        return oriented.convert("RGB")
    return oriented


def compute_resized_dimensions(
    width: int,
    height: int,
    max_edge_px: int,
) -> tuple[int, int, bool]:
    """Compute aspect-preserving dimensions capped at max_edge_px without upscaling."""
    if max_edge_px <= 0:
        raise ValueError(f"max_edge_px must be positive, got {max_edge_px}")
    if width <= 0 or height <= 0:
        raise MediaProcessingError(f"Invalid image dimensions: {width}x{height}")

    longest = max(width, height)
    if longest <= max_edge_px:
        return width, height, False

    scale = max_edge_px / float(longest)
    new_w = max(1, min(max_edge_px, int(round(width * scale))))
    new_h = max(1, min(max_edge_px, int(round(height * scale))))
    return new_w, new_h, True


def _compute_opencv_quality_metrics(rgb_img: Image.Image) -> tuple[float, float]:
    """Compute Laplacian sharpness variance and mean luminance using OpenCV."""
    rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    bgr_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr_arr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    return round(sharpness, 3), round(brightness, 3)


def load_and_prepare_image(
    asset: str | Path | MediaAsset | MediaAssetRecord,
    *,
    settings: Settings | None = None,
    max_edge_px: int | None = None,
    output_format: Literal["AUTO", "JPEG", "PNG"] = "AUTO",
    jpeg_quality: int = 90,
) -> PreparedImage:
    """Safely load an image from dataset/media/, normalize RGB, resize <= max_edge_px, and encode."""
    cfg = settings or get_settings()
    edge_limit = cfg.max_image_edge_px if max_edge_px is None else int(max_edge_px)
    if edge_limit <= 0:
        raise ValueError(f"max_edge_px must be positive, got {edge_limit}")

    resolved = resolve_safe_media_path(asset, settings=cfg, expected_type="image")
    notes: list[str] = []

    try:
        with Image.open(resolved.resolved_path) as raw_img:
            raw_img.load()
            rgb_img = _flatten_to_rgb(raw_img)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise MediaProcessingError(
            f"Failed to decode image {resolved.norm_path!r}: {exc}"
        ) from exc

    orig_w, orig_h = rgb_img.size
    new_w, new_h, was_resized = compute_resized_dimensions(orig_w, orig_h, edge_limit)
    if was_resized:
        rgb_img = rgb_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        notes.append(f"Downscaled from {orig_w}x{orig_h} to {new_w}x{new_h} (max_edge={edge_limit}).")

    sharpness, brightness = _compute_opencv_quality_metrics(rgb_img)
    if min(orig_w, orig_h) < 200:
        notes.append(f"Low-resolution source image ({orig_w}x{orig_h}).")
    if sharpness < 25.0:
        notes.append(f"Low edge sharpness detected (laplacian_var={sharpness:.1f}).")

    fmt = output_format.upper()
    if fmt == "AUTO":
        fmt = "PNG" if resolved.resolved_path.suffix.lower() == ".png" else "JPEG"

    buf = io.BytesIO()
    if fmt == "PNG":
        rgb_img.save(buf, format="PNG", optimize=True)
        mime_type = "image/png"
    elif fmt == "JPEG":
        rgb_img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        mime_type = "image/jpeg"
    else:
        raise ValueError(f"Unsupported output_format: {output_format!r}")

    encoded_bytes = buf.getvalue()
    return PreparedImage(
        asset_path=resolved.norm_path,
        resolved_path=resolved.resolved_path,
        sha256=resolved.sha256,
        original_width=orig_w,
        original_height=orig_h,
        width=new_w,
        height=new_h,
        was_resized=was_resized,
        mime_type=mime_type,
        image_bytes=encoded_bytes,
        base64_data_url=encode_image_bytes_to_data_url(encoded_bytes, mime_type),
        sharpness_laplacian_var=sharpness,
        mean_brightness=brightness,
        notes=notes,
    )
