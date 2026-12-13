"""Runtime settings, environment loading, binary auto-resolution, and prompt loader."""

from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

_DOTENV_LOADED = False


@lru_cache(maxsize=1)
def _resolve_repo_roots() -> tuple[Path, Path]:
    """Return (worktree_repo_root, main_repo_root).

    When running inside a git worktree (e.g. ``.worktrees/<name>``), ``main_repo_root``
    resolves to the parent of ``--git-common-dir`` (or two levels above ``.worktrees``).
    In a standard checkout or packaged submission without ``.git``, both paths match.
    """
    worktree_root = Path(__file__).resolve().parents[2]
    try:
        proc = subprocess.run(
            ["git", "-C", str(worktree_root), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            common_dir = Path(proc.stdout.strip())
            if not common_dir.is_absolute():
                common_dir = (worktree_root / common_dir).resolve()
            else:
                common_dir = common_dir.resolve()
            return worktree_root, common_dir.parent
    except (OSError, subprocess.SubprocessError):
        pass

    if worktree_root.parent.name == ".worktrees":
        return worktree_root, worktree_root.parent.parent
    return worktree_root, worktree_root


@lru_cache(maxsize=1)
def _auto_resolve_ffmpeg_path() -> str:
    """Resolve bundled imageio-ffmpeg executable, falling back to system ffmpeg."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe:
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg") or ""


def _resolve_cache_dir(worktree_root: Path, main_repo_root: Path, raw_cache_dir: str) -> Path:
    """Resolve CACHE_DIR preferring existing worktree/main-repo .data_cache locations."""
    if raw_cache_dir:
        candidate = Path(raw_cache_dir)
        if candidate.is_absolute():
            return candidate
        wt_candidate = (worktree_root / candidate).resolve()
        if wt_candidate.exists():
            return wt_candidate
        main_candidate = (main_repo_root / candidate).resolve()
        if main_candidate.exists():
            return main_candidate
        return wt_candidate

    wt_default = worktree_root / ".data_cache"
    if wt_default.exists():
        return wt_default
    main_default = main_repo_root / ".data_cache"
    if main_default.exists():
        return main_default
    return wt_default


@lru_cache(maxsize=1)
def _auto_resolve_tesseract_cmd() -> str:
    """Resolve system tesseract executable once per process."""
    return shutil.which("tesseract") or ""


def _parse_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def load_env_files(*, env_file: Path | None = None, force: bool = False) -> None:
    """Load .env files once (unless forced) without overriding explicit environment vars."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED and not force and env_file is None:
        return

    worktree_root, main_repo_root = _resolve_repo_roots()
    if env_file is not None:
        if env_file.is_file():
            load_dotenv(env_file, override=False)
        return

    seen: set[Path] = set()
    for candidate in (worktree_root / ".env", main_repo_root / ".env"):
        resolved = candidate.resolve()
        if resolved not in seen and resolved.is_file():
            load_dotenv(resolved, override=False)
            seen.add(resolved)
    _DOTENV_LOADED = True


class Settings(BaseModel):
    """Typed runtime settings loaded from .env and environment variables."""

    model_config = ConfigDict(frozen=True)

    repo_root: Path
    main_repo_root: Path
    code_dir: Path
    dataset_dir: Path
    media_dir: Path
    briefs_dir: Path
    prompts_dir: Path
    cache_dir: Path
    normalized_db_path: Path
    manifest_path: Path
    audit_log_path: Path
    creative_cache_dir: Path
    traces_dir: Path
    output_csv_path: Path

    nvidia_api_key: str = Field(default="", repr=False)
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_main_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    nvidia_vision_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    nvidia_ocr_url: str = "https://ai.api.nvidia.com/v1/cv/nvidia/nemotron-ocr-v2"
    nvidia_ocr_fallback_url: str = "https://ai.api.nvidia.com/v1/cv/baidu/paddleocr"
    nvidia_asr_url: str = "https://integrate.api.nvidia.com/v1/audio/transcriptions"
    nvidia_asr_model: str = "nvidia/parakeet-tdt-0.6b-v3"
    gemini_api_key: str = Field(default="", repr=False)
    gemini_api_keys: tuple[str, ...] = Field(default=(), repr=False)
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    openai_api_key: str = Field(default="", repr=False)

    ffmpeg_path: str = ""
    tesseract_cmd: str = ""

    llm_timeout_seconds: int = 60
    llm_max_retries: int = 3
    langgraph_max_tool_iterations: int = 12
    max_video_frames: int = 8
    max_image_edge_px: int = 1280

    def redacted_summary(self) -> dict[str, str | int | bool]:
        """Return safe diagnostics dictionary with secrets redacted."""
        return {
            "repo_root": str(self.repo_root),
            "main_repo_root": str(self.main_repo_root),
            "cache_dir": str(self.cache_dir),
            "nvidia_base_url": self.nvidia_base_url,
            "nvidia_main_model": self.nvidia_main_model,
            "nvidia_vision_model": self.nvidia_vision_model,
            "nvidia_api_key_set": bool(self.nvidia_api_key),
            "gemini_api_key_set": bool(self.gemini_api_key),
            "gemini_api_keys_count": len(self.gemini_api_keys),
            "openai_api_key_set": bool(self.openai_api_key),
            "ffmpeg_path": self.ffmpeg_path,
            "llm_timeout_seconds": self.llm_timeout_seconds,
            "llm_max_retries": self.llm_max_retries,
            "langgraph_max_tool_iterations": self.langgraph_max_tool_iterations,
            "max_video_frames": self.max_video_frames,
            "max_image_edge_px": self.max_image_edge_px,
        }


def get_settings(*, env_file: Path | None = None, reload_env: bool = False) -> Settings:
    """Build current runtime Settings from .env and environment variables."""
    load_env_files(env_file=env_file, force=reload_env)
    worktree_root, main_repo_root = _resolve_repo_roots()

    code_dir = worktree_root / "code"
    dataset_dir = worktree_root / "dataset"
    cache_dir = _resolve_cache_dir(
        worktree_root,
        main_repo_root,
        os.environ.get("CACHE_DIR", "").strip(),
    )

    raw_ffmpeg = os.environ.get("FFMPEG_PATH", "").strip()
    ffmpeg_path = raw_ffmpeg if raw_ffmpeg else _auto_resolve_ffmpeg_path()

    raw_tess = os.environ.get("TESSERACT_CMD", "").strip()
    tesseract_cmd = raw_tess if raw_tess else _auto_resolve_tesseract_cmd()

    gemini_keys_raw = [
        os.environ.get(name, "").strip()
        for name in ("GEMINI_API_KEY", "GEMINI_API_KEY1", "GEMINI_API_KEY2", "GEMINI_API_KEY3", "GOOGLE_API_KEY")
    ]
    deduped_gemini_keys: list[str] = []
    for gk in gemini_keys_raw:
        if gk and gk not in deduped_gemini_keys:
            deduped_gemini_keys.append(gk)
    primary_gemini_key = deduped_gemini_keys[0] if deduped_gemini_keys else ""

    return Settings(
        repo_root=worktree_root,
        main_repo_root=main_repo_root,
        code_dir=code_dir,
        dataset_dir=dataset_dir,
        media_dir=dataset_dir / "media",
        briefs_dir=dataset_dir / "campaign_briefs",
        prompts_dir=code_dir / "src" / "prompts",
        cache_dir=cache_dir,
        normalized_db_path=cache_dir / "normalized.sqlite",
        manifest_path=cache_dir / "manifest.json",
        audit_log_path=cache_dir / "audit_log.jsonl",
        creative_cache_dir=cache_dir / "creative_cache",
        traces_dir=cache_dir / "traces",
        output_csv_path=worktree_root / "output.csv",
        nvidia_api_key=os.environ.get("NVIDIA_API_KEY", "").strip(),
        nvidia_base_url=(
            os.environ.get("NVIDIA_BASE_URL", "").strip()
            or "https://integrate.api.nvidia.com/v1"
        ),
        nvidia_main_model=(
            os.environ.get("NVIDIA_MAIN_MODEL", "").strip()
            or "nvidia/nemotron-3.5-lightning-30b-a3b"
        ),
        nvidia_vision_model=(
            os.environ.get("NVIDIA_VISION_MODEL", "").strip()
            or "nvidia/nemotron-3.5-super-vl-120b-a12b"
        ),
        nvidia_ocr_url=(
            os.environ.get("NVIDIA_OCR_URL", "").strip()
            or "https://ai.api.nvidia.com/v1/cv/nvidia/nemotron-ocr-v2"
        ),
        nvidia_ocr_fallback_url=(
            os.environ.get("NVIDIA_OCR_FALLBACK_URL", "").strip()
            or "https://ai.api.nvidia.com/v1/cv/baidu/paddleocr"
        ),
        nvidia_asr_url=(
            os.environ.get("NVIDIA_ASR_URL", "").strip()
            or "https://integrate.api.nvidia.com/v1/audio/transcriptions"
        ),
        nvidia_asr_model=(
            os.environ.get("NVIDIA_ASR_MODEL", "").strip()
            or "nvidia/parakeet-tdt-0.6b-v3"
        ),
        gemini_api_key=primary_gemini_key,
        gemini_api_keys=tuple(deduped_gemini_keys),
        gemini_base_url=(
            os.environ.get("GEMINI_BASE_URL", "").strip()
            or "https://generativelanguage.googleapis.com/v1beta/openai/"
        ),
        openai_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
        ffmpeg_path=ffmpeg_path,
        tesseract_cmd=tesseract_cmd,
        llm_timeout_seconds=_parse_int_env("LLM_TIMEOUT_SECONDS", 60),
        llm_max_retries=_parse_int_env("LLM_MAX_RETRIES", 3),
        langgraph_max_tool_iterations=_parse_int_env("LANGGRAPH_MAX_TOOL_ITERATIONS", 12),
        max_video_frames=_parse_int_env("MAX_VIDEO_FRAMES", 8),
        max_image_edge_px=_parse_int_env("MAX_IMAGE_EDGE_PX", 1280),
    )


def load_prompt(name: str) -> str:
    """Safely load an exact prompt text file from code/src/prompts/."""
    cleaned = name.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned or "\x00" in cleaned:
        raise ValueError(f"Invalid prompt name: {name!r}")

    filename = cleaned if cleaned.endswith(".txt") else f"{cleaned}.txt"
    prompts_dir = (Path(__file__).resolve().parent / "prompts").resolve()
    target = (prompts_dir / filename).resolve()
    if not target.is_relative_to(prompts_dir):
        raise ValueError(f"Prompt path escapes prompts directory: {name!r}")
    if not target.is_file():
        raise FileNotFoundError(f"Prompt file not found: {target.name}")

    return target.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")


PROMPT_VARIANT_FILES: dict[str, str] = {
    "default": "system_prompt.txt",
    "v1": "variants/v1_basic.txt",
    "v1_basic": "variants/v1_basic.txt",
    "v2": "variants/v2_rule_aware.txt",
    "v2_rule_aware": "variants/v2_rule_aware.txt",
    "v3": "variants/v3_evidence_first.txt",
    "v3_evidence_first": "variants/v3_evidence_first.txt",
    "v4": "variants/v4_compact_optimized.txt",
    "v4_compact_optimized": "variants/v4_compact_optimized.txt",
}


def load_prompt_variant(version: str = "default", settings: Settings | None = None) -> str:
    """Safely load a named prompt variant ('default', 'v1'..'v4') from code/src/prompts/."""
    cleaned = version.strip().lower()
    if cleaned not in PROMPT_VARIANT_FILES:
        valid_keys = ", ".join(sorted(PROMPT_VARIANT_FILES))
        raise ValueError(f"Unknown prompt_version {version!r}. Expected one of: {valid_keys}")

    rel_path = PROMPT_VARIANT_FILES[cleaned]
    prompts_dir = (
        settings.prompts_dir.resolve()
        if settings is not None
        else (Path(__file__).resolve().parent / "prompts").resolve()
    )
    target = (prompts_dir / rel_path).resolve()
    if not target.is_relative_to(prompts_dir):
        raise ValueError(f"Prompt variant path escapes prompts directory: {version!r}")
    if not target.is_file():
        raise FileNotFoundError(f"Prompt variant file not found: {target}")

    return target.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")
