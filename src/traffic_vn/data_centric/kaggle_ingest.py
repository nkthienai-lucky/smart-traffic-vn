"""Allowlisted Kaggle REST v1 ingestion with safe ZIP extraction (Zip-Slip guard)."""

from __future__ import annotations

import base64
import json
import os
import shutil
import stat
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import scrub_secrets

_DEFAULT_MAX_TOTAL_BYTES = 20 * 1024**3
_DEFAULT_MAX_FILES = 200_000
_TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})

ALLOWED_KAGGLE_SLUGS: frozenset[str] = frozenset(
    {
        "duydieunguyen/licenseplates",
        "wirqhuy/vietnamese-license-plate-ocr",
    }
)


def validate_kaggle_slug(slug: str) -> str:
    """Enforce hard dataset allowlist; reject any unauthorized slug with CV_DATA_001."""
    cleaned = slug.strip()
    if cleaned not in ALLOWED_KAGGLE_SLUGS:
        allowed = sorted(ALLOWED_KAGGLE_SLUGS)
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"Kaggle dataset slug {cleaned!r} is outside locked allowlist {allowed}",
        )
    return cleaned


def resolve_kaggle_auth_header(
    *,
    access_token_path: Path | None = None,
    kaggle_json_path: Path | None = None,
) -> str:
    """Return Bearer header for KGAT/access_token or Basic header for legacy kaggle.json."""
    env_token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if env_token:
        return f"Bearer {env_token}"

    token_file = access_token_path or (Path.home() / ".kaggle" / "access_token")
    if token_file.is_file():
        token_val = token_file.read_text(encoding="utf-8").strip()
        if token_val:
            return f"Bearer {token_val}"

    json_file = kaggle_json_path or (Path.home() / ".kaggle" / "kaggle.json")
    if json_file.is_file():
        try:
            creds = json.loads(json_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AppError(
                ErrorCode.CV_INGEST_001,
                f"Invalid kaggle.json format: {scrub_secrets(exc)}",
            ) from exc
        username = str(creds.get("username", "")).strip()
        key = str(creds.get("key", "")).strip()
        if username and key:
            b64 = base64.b64encode(f"{username}:{key}".encode()).decode("ascii")
            return f"Basic {b64}"

    raise AppError(
        ErrorCode.CV_INGEST_001,
        "No Kaggle credentials found in KAGGLE_API_TOKEN, "
        "~/.kaggle/access_token, or ~/.kaggle/kaggle.json",
    )


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    max_total_bytes: int = _DEFAULT_MAX_TOTAL_BYTES,
    max_files: int = _DEFAULT_MAX_FILES,
) -> list[Path]:
    """Extract a ZIP archive via staging dir while blocking Zip-Slip and Zip-Bombs."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    staging_dir = Path(tempfile.mkdtemp(prefix=".extract_stage_", dir=dest_dir.parent))
    staging_resolved = staging_dir.resolve()

    try:
        staged_files: list[tuple[Path, Path]] = []
        try:
            zf_cm = zipfile.ZipFile(zip_path, "r")
        except zipfile.BadZipFile as exc:
            raise AppError(
                ErrorCode.CV_INGEST_001,
                f"Corrupt ZIP archive {zip_path}: {exc}",
            ) from exc
        with zf_cm as zf:
            members = zf.infolist()
            file_members = [m for m in members if not m.is_dir()]
            if len(file_members) > max_files or len(members) > max_files:
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"Zip-Bomb guard triggered: file count {len(members)} > limit {max_files}",
                )

            declared_total = sum(max(0, int(m.file_size)) for m in file_members)
            if declared_total > max_total_bytes:
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"Zip-Bomb guard triggered: declared size {declared_total} > "
                    f"limit {max_total_bytes}",
                )

            for member in members:
                if stat.S_ISLNK((member.external_attr >> 16) & 0o170000):
                    raise AppError(
                        ErrorCode.CV_DATA_001,
                        f"Symlink entry blocked in archive: {member.filename!r}",
                    )
                stage_target = (staging_dir / member.filename).resolve()
                final_target = (dest_dir / member.filename).resolve()
                if not stage_target.is_relative_to(staging_resolved) or not (
                    final_target.is_relative_to(dest_resolved)
                ):
                    raise AppError(
                        ErrorCode.CV_DATA_001,
                        f"Zip-Slip path traversal blocked for archive member: {member.filename!r}",
                    )

            total_written = 0
            for member in members:
                stage_target = (staging_dir / member.filename).resolve()
                final_target = (dest_dir / member.filename).resolve()
                if member.is_dir():
                    stage_target.mkdir(parents=True, exist_ok=True)
                    continue
                stage_target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, stage_target.open("wb") as dst:
                    while chunk := src.read(1024 * 1024):
                        total_written += len(chunk)
                        if total_written > max_total_bytes:
                            raise AppError(
                                ErrorCode.CV_DATA_001,
                                f"Zip-Bomb guard triggered: extracted bytes {total_written} > "
                                f"limit {max_total_bytes}",
                            )
                        dst.write(chunk)
                staged_files.append((stage_target, final_target))

            bad_member = zf.testzip()
            if bad_member is not None:
                raise AppError(
                    ErrorCode.CV_INGEST_001,
                    f"Corrupt ZIP CRC for archive member {bad_member!r} in {zip_path}",
                )

        extracted: list[Path] = []
        for stage_target, final_target in staged_files:
            final_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(stage_target), str(final_target))
            extracted.append(final_target)
        return extracted
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def download_kaggle_dataset(
    slug: str,
    dest_dir: Path,
    *,
    force: bool = False,
    access_token_path: Path | None = None,
    kaggle_json_path: Path | None = None,
    max_attempts: int = 3,
    backoff_sec: float = 2.0,
    timeout_sec: float = 180.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Path:
    """Download and safely extract an allowlisted Kaggle dataset via REST API v1."""
    validated_slug = validate_kaggle_slug(slug)
    marker = dest_dir / ".download_complete"
    if marker.is_file() and not force:
        return dest_dir

    auth_header = resolve_kaggle_auth_header(
        access_token_path=access_token_path,
        kaggle_json_path=kaggle_json_path,
    )
    owner, dataset = validated_slug.split("/", 1)
    url = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{dataset}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / f"{dataset}.zip"
    zip_part = dest_dir / f"{dataset}.zip.part"

    attempts = max(1, max_attempts)
    for attempt in range(attempts):
        zip_part.unlink(missing_ok=True)
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": auth_header,
                "User-Agent": "smart-traffic-vn/0.1",
            },
        )
        try:
            with (
                urllib.request.urlopen(req, timeout=timeout_sec) as resp,
                zip_part.open("wb") as out,
            ):
                raw_cl = resp.headers.get("Content-Length") if resp.headers else None
                expected_len = (
                    int(raw_cl) if raw_cl is not None and raw_cl.strip().isdigit() else None
                )
                bytes_read = 0
                while chunk := resp.read(1024 * 1024):
                    out.write(chunk)
                    bytes_read += len(chunk)
                if expected_len is not None and bytes_read != expected_len:
                    raise OSError(
                        f"Incomplete Kaggle download: received {bytes_read} of {expected_len} bytes"
                    )
            break
        except urllib.error.HTTPError as exc:
            zip_part.unlink(missing_ok=True)
            if exc.code in _TRANSIENT_HTTP_CODES and attempt + 1 < attempts:
                sleep_fn(backoff_sec * (2**attempt))
                continue
            raise AppError(
                ErrorCode.CV_INGEST_001,
                f"Kaggle download HTTP {exc.code} for {validated_slug}: "
                f"{scrub_secrets(exc.reason)}",
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            zip_part.unlink(missing_ok=True)
            if attempt + 1 < attempts:
                sleep_fn(backoff_sec * (2**attempt))
                continue
            raise AppError(
                ErrorCode.CV_INGEST_001,
                f"Kaggle download network error for {validated_slug}: {scrub_secrets(exc)}",
            ) from exc

    try:
        zip_part.replace(zip_path)
        safe_extract_zip(zip_path, dest_dir)
    finally:
        zip_part.unlink(missing_ok=True)
        zip_path.unlink(missing_ok=True)

    marker.write_text(validated_slug + "\n", encoding="utf-8")
    return dest_dir
