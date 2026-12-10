"""Allowlisted Kaggle REST v1 ingestion with safe ZIP extraction (Zip-Slip guard)."""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import scrub_secrets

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


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> list[Path]:
    """Extract a ZIP archive while preventing Zip-Slip path traversal."""
    dest_resolved = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_dir / member.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"Zip-Slip path traversal blocked for archive member: {member.filename!r}",
                )
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
            extracted.append(target)
    return extracted


def download_kaggle_dataset(
    slug: str,
    dest_dir: Path,
    *,
    force: bool = False,
    access_token_path: Path | None = None,
    kaggle_json_path: Path | None = None,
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

    req = urllib.request.Request(
        url,
        headers={
            "Authorization": auth_header,
            "User-Agent": "smart-traffic-vn/0.1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, zip_path.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
    except urllib.error.HTTPError as exc:
        raise AppError(
            ErrorCode.CV_INGEST_001,
            f"Kaggle download HTTP {exc.code} for {validated_slug}: {scrub_secrets(exc.reason)}",
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise AppError(
            ErrorCode.CV_INGEST_001,
            f"Kaggle download network error for {validated_slug}: {scrub_secrets(exc)}",
        ) from exc

    safe_extract_zip(zip_path, dest_dir)
    zip_path.unlink(missing_ok=True)
    marker.write_text(validated_slug + "\n", encoding="utf-8")
    return dest_dir
