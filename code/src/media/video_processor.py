"""OpenCV scene-change + uniform keyframe extractor and imageio-ffmpeg audio extractor."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from data_foundation.models import MediaAssetRecord
from src.config import Settings, get_settings
from src.data.canonical_models import MediaAsset
from src.media.asset_loader import (
    MediaProcessingError,
    compute_resized_dimensions,
    encode_image_bytes_to_data_url,
    resolve_safe_media_path,
)

_AUDIO_STREAM_RE = re.compile(r"Stream #\d+:\d+.*:\s*Audio:", flags=re.IGNORECASE)


class ExtractedVideoFrame(BaseModel):
    """Single sampled video frame with timestamp and JPEG payload."""

    frame_index: int
    timestamp_seconds: float
    timestamp_label: str
    selection_reason: Literal["opening", "scene_change", "uniform_keyframe", "closing"]
    scene_diff_score: float = 0.0
    width: int
    height: int
    image_path: Path | None = None
    image_bytes: bytes = Field(default=b"", repr=False)
    base64_data_url: str = Field(default="", repr=False)


class ExtractedVideoMedia(BaseModel):
    """Sampled video keyframes and optional 16kHz mono WAV audio extraction result."""

    asset_path: str
    resolved_path: Path
    sha256: str
    duration_seconds: float
    fps: float
    total_frames: int
    width: int
    height: int
    frames: list[ExtractedVideoFrame] = Field(default_factory=list)
    has_audio_stream: bool = False
    audio_wav_path: Path | None = None
    audio_extraction_status: Literal[
        "extracted",
        "no_audio_stream",
        "ffmpeg_unavailable",
        "extraction_failed",
    ]
    notes: list[str] = Field(default_factory=list)


def format_timestamp_label(seconds: float) -> str:
    """Format non-negative seconds as MM:SS or MM:SS.s for timestamp citations."""
    clamped = max(0.0, float(seconds))
    mins = int(clamped // 60)
    rem = clamped - (mins * 60)
    whole_s = int(math.floor(rem + 1e-6))
    frac = rem - whole_s
    if whole_s >= 60:
        mins += 1
        whole_s = 0
        frac = 0.0
    if abs(frac) < 0.05:
        return f"{mins:02d}:{whole_s:02d}"
    return f"{mins:02d}:{rem:04.1f}"


def _frame_signature(bgr_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build compact 96x96 grayscale thumbnail and normalized HSV histogram."""
    thumb = cv2.resize(bgr_frame, (96, 96), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return gray, hist


def _compute_scene_change_score(
    prev_sig: tuple[np.ndarray, np.ndarray] | None,
    curr_sig: tuple[np.ndarray, np.ndarray],
) -> float:
    """Compute bounded [0, 1] combined L1 pixel diff + HSV Bhattacharyya distance."""
    if prev_sig is None:
        return 0.0
    prev_gray, prev_hist = prev_sig
    curr_gray, curr_hist = curr_sig
    l1_diff = float(cv2.absdiff(prev_gray, curr_gray).mean()) / 255.0
    hist_dist = float(cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_BHATTACHARYYA))
    return round(min(1.0, max(0.0, 0.5 * l1_diff + 0.5 * hist_dist)), 4)


def _select_keyframe_indices(
    probed: list[tuple[int, float, float]],
    *,
    max_frames: int,
    duration_seconds: float,
) -> list[tuple[int, str, float]]:
    """Select <= max_frames ordered indices combining anchors, scene changes, and uniform samples."""
    if not probed:
        return []

    first_idx, _, first_score = probed[0]
    last_idx, _, last_score = probed[-1]
    score_by_idx = {idx: score for idx, _, score in probed}
    ts_by_idx = {idx: ts for idx, ts, _ in probed}

    if max_frames <= 1 or len(probed) == 1:
        return [(first_idx, "opening", first_score)]

    if max_frames == 2 or len(probed) == 2:
        if last_idx == first_idx:
            return [(first_idx, "opening", first_score)]
        return [
            (first_idx, "opening", first_score),
            (last_idx, "closing", last_score),
        ]

    selected: dict[int, str] = {first_idx: "opening"}
    if last_idx != first_idx:
        selected[last_idx] = "closing"

    remaining = max_frames - len(selected)
    if remaining <= 0:
        return [(idx, selected[idx], score_by_idx[idx]) for idx in sorted(selected)]

    # Reserve up to half the middle slots for strongest scene-change peaks
    mid_candidates = probed[1:-1] if len(probed) > 2 else []
    min_gap_sec = max(0.25, duration_seconds / (max_frames * 1.6))

    if mid_candidates:
        scores = np.array([s for _, _, s in mid_candidates], dtype=np.float64)
        threshold = max(0.12, float(scores.mean() + 0.8 * scores.std()))
        scene_budget = max(1, remaining // 2)

        ranked_peaks = sorted(
            [item for item in mid_candidates if item[2] >= threshold],
            key=lambda item: item[2],
            reverse=True,
        )
        for idx, ts, _ in ranked_peaks:
            if len(selected) >= 2 + scene_budget:
                break
            if idx in selected:
                continue
            if any(abs(ts - ts_by_idx[sel_idx]) < min_gap_sec for sel_idx in selected):
                continue
            selected[idx] = "scene_change"

    # Fill remaining slots uniformly across the timeline
    remaining_after_scene = max_frames - len(selected)
    if remaining_after_scene > 0 and mid_candidates:
        eff_dur = max(duration_seconds, ts_by_idx[last_idx], 0.001)
        targets = [
            eff_dur * (k + 1) / (remaining_after_scene + 1)
            for k in range(remaining_after_scene)
        ]
        for target_t in targets:
            if len(selected) >= max_frames:
                break
            available = [item for item in mid_candidates if item[0] not in selected]
            if not available:
                break
            # Prefer candidates not too close to existing selections, else nearest to target_t
            spaced = [
                item
                for item in available
                if all(abs(item[1] - ts_by_idx[s]) >= min_gap_sec * 0.5 for s in selected)
            ]
            pool = spaced or available
            best_idx, _, _ = min(pool, key=lambda item: abs(item[1] - target_t))
            selected[best_idx] = "uniform_keyframe"

    return [(idx, selected[idx], score_by_idx[idx]) for idx in sorted(selected)]


def _probe_video_frames(
    video_path: Path,
) -> tuple[float, float, int, int, int, list[tuple[int, float, float]]]:
    """Scan video stream to obtain accurate fps/duration/frame count and scene scores."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise MediaProcessingError(f"OpenCV could not open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or math.isnan(fps):
            fps = 24.0
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        stride = 1 if reported_frames <= 180 else max(1, reported_frames // 180)

        probed: list[tuple[int, float, float]] = []
        prev_sig: tuple[np.ndarray, np.ndarray] | None = None
        frame_idx = 0
        last_valid_idx = -1
        last_valid_ts = 0.0
        last_valid_sig: tuple[np.ndarray, np.ndarray] | None = None

        while True:
            is_probe = (frame_idx % stride == 0) or (
                reported_frames > 0 and frame_idx == reported_frames - 1
            )
            if is_probe:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if width <= 0 or height <= 0:
                    height, width = frame.shape[:2]
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                ts = (pos_msec / 1000.0) if (pos_msec > 0.0 or frame_idx == 0) else (frame_idx / fps)
                if frame_idx == 0:
                    ts = 0.0
                curr_sig = _frame_signature(frame)
                score = _compute_scene_change_score(prev_sig, curr_sig)
                probed.append((frame_idx, ts, score))
                prev_sig = curr_sig
                last_valid_idx = frame_idx
                last_valid_ts = ts
                last_valid_sig = curr_sig
            else:
                if not cap.grab():
                    break
            frame_idx += 1

        if not probed:
            raise MediaProcessingError(f"Video contains zero readable frames: {video_path}")

        total_frames = max(reported_frames, frame_idx)
        # Ensure true last readable frame is probed if stride skipped it
        if last_valid_idx < frame_idx - 1:
            last_idx = frame_idx - 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, last_idx)
            ok, last_frame = cap.read()
            if ok and last_frame is not None:
                curr_sig = _frame_signature(last_frame)
                score = _compute_scene_change_score(last_valid_sig, curr_sig)
                last_ts = last_idx / fps
                probed.append((last_idx, last_ts, score))
                last_valid_ts = last_ts

        duration_seconds = round(
            max(total_frames / fps, last_valid_ts + (1.0 / fps)),
            3,
        )
        return fps, duration_seconds, total_frames, width, height, probed
    finally:
        cap.release()


def _decode_selected_frames(
    video_path: Path,
    selected: list[tuple[int, str, float]],
    *,
    ts_by_idx: dict[int, float],
    max_edge_px: int,
    save_frames_dir: Path | None = None,
    sha_prefix: str = "",
) -> list[ExtractedVideoFrame]:
    """Decode only the selected keyframes, resize <= max_edge_px, and encode JPEG."""
    target_map = {idx: (reason, score) for idx, reason, score in selected}
    max_target = max(target_map)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise MediaProcessingError(f"OpenCV could not reopen video: {video_path}")

    extracted: list[ExtractedVideoFrame] = []
    if save_frames_dir is not None:
        save_frames_dir.mkdir(parents=True, exist_ok=True)

    try:
        idx = 0
        while idx <= max_target:
            if idx in target_map:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                reason, score = target_map[idx]
                h, w = bgr.shape[:2]
                new_w, new_h, resized = compute_resized_dimensions(w, h, max_edge_px)
                if resized:
                    bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

                ok_enc, encoded = cv2.imencode(
                    ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
                )
                if not ok_enc:
                    raise MediaProcessingError(f"Failed to JPEG-encode frame {idx} of {video_path}")
                jpg_bytes = encoded.tobytes()

                frame_file: Path | None = None
                if save_frames_dir is not None:
                    frame_file = save_frames_dir / f"{sha_prefix}_frame_{idx:05d}.jpg"
                    frame_file.write_bytes(jpg_bytes)

                ts = ts_by_idx[idx]
                extracted.append(
                    ExtractedVideoFrame(
                        frame_index=idx,
                        timestamp_seconds=round(ts, 3),
                        timestamp_label=format_timestamp_label(ts),
                        selection_reason=reason,  # type: ignore[arg-type]
                        scene_diff_score=score,
                        width=new_w,
                        height=new_h,
                        image_path=frame_file,
                        image_bytes=jpg_bytes,
                        base64_data_url=encode_image_bytes_to_data_url(jpg_bytes, "image/jpeg"),
                    )
                )
            else:
                if not cap.grab():
                    break
            idx += 1
    finally:
        cap.release()

    return extracted


def _extract_audio_via_ffmpeg(
    video_path: Path,
    *,
    ffmpeg_path: str,
    wav_output_path: Path,
) -> tuple[bool, Path | None, Literal["extracted", "no_audio_stream", "ffmpeg_unavailable", "extraction_failed"], str | None]:
    """Detect audio stream and extract mono 16kHz PCM WAV via FFmpeg when present."""
    if not ffmpeg_path or not Path(ffmpeg_path).is_file():
        return False, None, "ffmpeg_unavailable", "FFmpeg executable is missing or unconfigured."

    try:
        probe = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-i", str(video_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, None, "extraction_failed", f"FFmpeg probe failed: {exc}"

    has_audio = bool(_AUDIO_STREAM_RE.search(probe.stderr or ""))
    if not has_audio:
        return False, None, "no_audio_stream", "Video contains no audio stream."

    wav_output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [
                ffmpeg_path,
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(wav_output_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return True, None, "extraction_failed", f"FFmpeg audio extraction failed: {exc}"

    if proc.returncode != 0 or not wav_output_path.is_file() or wav_output_path.stat().st_size <= 44:
        return (
            True,
            None,
            "extraction_failed",
            f"FFmpeg audio extraction returned code {proc.returncode}.",
        )

    return True, wav_output_path, "extracted", None


def extract_video_frames_and_audio(
    asset: str | Path | MediaAsset | MediaAssetRecord,
    *,
    settings: Settings | None = None,
    max_frames: int | None = None,
    max_edge_px: int | None = None,
    output_dir: Path | None = None,
    persist_frames: bool = False,
) -> ExtractedVideoMedia:
    """Extract <= max_video_frames scene/uniform keyframes and 16kHz mono WAV audio."""
    cfg = settings or get_settings()
    frame_limit = max(1, cfg.max_video_frames if max_frames is None else int(max_frames))
    edge_limit = cfg.max_image_edge_px if max_edge_px is None else int(max_edge_px)
    if edge_limit <= 0:
        raise ValueError(f"max_edge_px must be positive, got {edge_limit}")

    resolved = resolve_safe_media_path(asset, settings=cfg, expected_type="video")
    fps, duration_s, total_frames, width, height, probed = _probe_video_frames(
        resolved.resolved_path
    )
    selected = _select_keyframe_indices(
        probed,
        max_frames=frame_limit,
        duration_seconds=duration_s,
    )
    ts_by_idx = {idx: ts for idx, ts, _ in probed}

    work_dir = output_dir or (cfg.cache_dir / "creative_cache" / "extracted_media")
    frames_dir = (work_dir / "frames") if persist_frames else None
    frames = _decode_selected_frames(
        resolved.resolved_path,
        selected,
        ts_by_idx=ts_by_idx,
        max_edge_px=edge_limit,
        save_frames_dir=frames_dir,
        sha_prefix=resolved.sha256[:16],
    )

    wav_path = work_dir / "audio" / f"{resolved.sha256[:16]}_16k_mono.wav"
    has_audio, audio_path, audio_status, audio_note = _extract_audio_via_ffmpeg(
        resolved.resolved_path,
        ffmpeg_path=cfg.ffmpeg_path,
        wav_output_path=wav_path,
    )

    notes: list[str] = []
    if audio_note:
        notes.append(audio_note)

    return ExtractedVideoMedia(
        asset_path=resolved.norm_path,
        resolved_path=resolved.resolved_path,
        sha256=resolved.sha256,
        duration_seconds=duration_s,
        fps=round(fps, 3),
        total_frames=total_frames,
        width=width,
        height=height,
        frames=frames,
        has_audio_stream=has_audio,
        audio_wav_path=audio_path,
        audio_extraction_status=audio_status,
        notes=notes,
    )
