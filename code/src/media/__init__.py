"""Multimodal media preprocessing, OCR/ASR, VL creative caching, and correlation."""

from __future__ import annotations

from src.media.asset_loader import (
    MediaError,
    MediaNotFoundError,
    MediaPathError,
    MediaProcessingError,
    PreparedImage,
    ResolvedMediaAsset,
    compute_file_sha256,
    encode_image_bytes_to_data_url,
    load_and_prepare_image,
    resolve_safe_media_path,
)
from src.media.correlation_engine import (
    CreativeCorrelationRecord,
    DISCLAIMER_TEXT,
    correlate_creative_with_performance,
    summarize_creative_correlations,
)
from src.media.creative_analyzer import (
    CreativeCTA,
    ImageAnalysisOutput,
    StoryboardSegment,
    VideoStoryboardOutput,
    VisualHierarchy,
    analyze_image_creative,
    analyze_video_creative,
)
from src.media.ocr_and_asr import (
    AsrResult,
    OcrResult,
    run_ocr_on_image,
    transcribe_audio_file,
)
from src.media.video_processor import (
    ExtractedVideoFrame,
    ExtractedVideoMedia,
    extract_video_frames_and_audio,
    format_timestamp_label,
)

__all__ = [
    "AsrResult",
    "CreativeCTA",
    "CreativeCorrelationRecord",
    "DISCLAIMER_TEXT",
    "ExtractedVideoFrame",
    "ExtractedVideoMedia",
    "ImageAnalysisOutput",
    "MediaError",
    "MediaNotFoundError",
    "MediaPathError",
    "MediaProcessingError",
    "OcrResult",
    "PreparedImage",
    "ResolvedMediaAsset",
    "StoryboardSegment",
    "VideoStoryboardOutput",
    "VisualHierarchy",
    "analyze_image_creative",
    "analyze_video_creative",
    "compute_file_sha256",
    "correlate_creative_with_performance",
    "encode_image_bytes_to_data_url",
    "extract_video_frames_and_audio",
    "format_timestamp_label",
    "load_and_prepare_image",
    "resolve_safe_media_path",
    "run_ocr_on_image",
    "summarize_creative_correlations",
    "transcribe_audio_file",
]
