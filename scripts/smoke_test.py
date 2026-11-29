"""Calls a RUNNING service.  uvicorn app.main:app --port 8000   then   python scripts/smoke_test.py"""
import sys

import httpx

base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
good = {"trip_hours": 8, "distance_from_shore_km": 30, "crew": 5, "wave_height_m": 1.2,
        "water_temp_c": 27, "net_length_m": 200, "boat": "trawler", "harbour": "Lagoon"}
checks = [
    ("health", httpx.get(f"{base}/health").json() == {"status": "ok"}),
    ("good request -> 200", httpx.post(f"{base}/predict", json=good).status_code == 200),
    ("distance 101 -> 422", httpx.post(f"{base}/predict", json={**good, "distance_from_shore_km": 101}).status_code == 422),
    ("trip_hours 1 -> 422", httpx.post(f"{base}/predict", json={**good, "trip_hours": 1}).status_code == 422),
]
for name, ok in checks:
    print("PASS" if ok else "FAIL", name)
sys.exit(0 if all(ok for _, ok in checks) else 1)
