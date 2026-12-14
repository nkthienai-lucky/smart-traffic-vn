# smart-traffic-vn — Agent Guide

- **Verify gate:** `./ops/verify.sh` (format, lint + `TID251`, `mypy --strict`, `pytest tests/unit`).
- **Layout:** `src/traffic_vn/` (`analytics/`, `api/`, `data_centric/`, `detectors/`, `lpr/`, `mtmc/`, `reid/`, `runtime/`, `tracking/`), `eval/`, `configs/`, `tests/unit/`, `tests/integration/`, `ops/` (`Dockerfile.{cpu,gpu}`, `docker-compose.yml`, `prometheus.yml`, `export_nano.py`, `verify.sh`).
- **SDK Boundary:** Core Rust PyO3 tracking, vector gallery, ingest, OpenVINO/precision helpers, and error registry live in `cv-edge-sdk` (pinned in `pyproject.toml`); avoid duplicating or drifting away from `cv-edge-sdk` contracts.
- **Observability & Containers:** Preserve `/health` liveness (`db_mode`), `/ready` readiness (`503` on shutdown/DB error), Prometheus `/metrics`, and `TRAFFIC_VN_API_KEY` middleware; keep Docker images pinned with `@sha256:` digests.
- **Non-mechanizable rules:**
  - Never record estimated or unverified metrics in `STATUS.md`; record only real command outputs with Git SHA and artifact paths.
  - Never download or mix external Kaggle vehicle datasets outside the locked allowlist (`duydieunguyen/licenseplates`, `wirqhuy/vietnamese-license-plate-ocr`).
  - Record real execution incidents and workarounds in `LESSONS.md` under `Post-Execution Incidents`.
