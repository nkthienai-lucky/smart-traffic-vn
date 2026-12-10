#!/usr/bin/env bash
set -euo pipefail

# Run Edge Pipeline + FastAPI Live Dashboard locally (WSL2 GPU native or CPU profile)
PROFILE_CFG="${1:-configs/edge_nano_gpu.yaml}"
VIDEO_SRC="${2:-data/prepared/vn_clips/vid1908_img0578_val_01.mp4}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

exec uv run python -c "
import threading, uvicorn
from traffic_vn.api.app import create_app
from traffic_vn.runtime.backends import load_edge_profile
from traffic_vn.runtime.pipeline import LiveFrameHub, run_edge_pipeline_on_source
from traffic_vn.runtime.storage import SQLiteEventStore

cfg = load_edge_profile('${PROFILE_CFG}')
store = SQLiteEventStore(cfg.db_path)
hub = LiveFrameHub()
app = create_app(store, hub=hub)

t = threading.Thread(
    target=lambda: uvicorn.run(app, host='${HOST}', port=int('${PORT}'), log_level='warning'),
    daemon=True,
)
t.start()
print(f'Dashboard listening at http://${HOST}:${PORT}/')
try:
    print(run_edge_pipeline_on_source(cfg, '${VIDEO_SRC}', store=store, hub=hub, encode_hud_jpeg=True))
finally:
    store.close()
"
