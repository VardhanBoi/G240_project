.PHONY: test check clean-data train serve
test:        ; pytest -q
check:       ; python scripts/run_data_checks.py
clean-data:  ; python scripts/clean_data.py
train:       ; python scripts/train_v1.py
serve:       ; uvicorn app.main:app --port 8000
