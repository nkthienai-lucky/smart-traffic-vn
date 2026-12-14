#!/usr/bin/env bash
set -euo pipefail

# Run Multi-Camera Batched GPU MTMC Pipeline + Live Grid Dashboard (http://127.0.0.1:8000/)
PROFILE_CFG="${1:-configs/edge_multicam_gpu.yaml}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

exec uv run python -c "
import sys, threading, uvicorn
from traffic_vn.api.app import create_app
from traffic_vn.runtime.multicam import MultiCamFrameHub, load_multicam_profile, run_multicam_edge_pipeline
from traffic_vn.runtime.storage import SQLiteEventStore

profile_cfg, host, port_str = sys.argv[1:4]
port = int(port_str)
cfg = load_multicam_profile(profile_cfg)
store = SQLiteEventStore(cfg.db_path)
multi_hub = MultiCamFrameHub([s.camera_id for s in cfg.streams])
app = create_app(store, multi_hub=multi_hub)

t = threading.Thread(
    target=lambda: uvicorn.run(app, host=host, port=port, log_level='warning'),
    daemon=True,
)
t.start()
print(f'Multi-Cam Dashboard listening at http://{host}:{port}/')
try:
    print(run_multicam_edge_pipeline(cfg, store=store, multi_hub=multi_hub, encode_hud_jpeg=True))
finally:
    store.close()
" "$PROFILE_CFG" "$HOST" "$PORT"
