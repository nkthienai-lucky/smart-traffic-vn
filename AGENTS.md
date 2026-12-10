# smart-traffic-vn — Agent Guide

- **Verify gate:** `./ops/verify.sh` (format, lint + `TID251`, `mypy --strict`, `pytest tests/unit`).
- **Layout:** `src/traffic_vn/` (core, `data_centric/`, `detectors/`, `tracking/`), `eval/`, `configs/`, `tests/unit/`, `tests/integration/`, `ops/`.
- **Non-mechanizable rules:**
  - Never record estimated or unverified metrics in `STATUS.md`; record only real command outputs with Git SHA and artifact paths.
  - Never download or mix external Kaggle vehicle datasets outside the locked allowlist (`duydieunguyen/licenseplates`, `wirqhuy/vietnamese-license-plate-ocr`).
  - Record real execution incidents and workarounds in `LESSONS.md` under `Post-Execution Incidents`.
