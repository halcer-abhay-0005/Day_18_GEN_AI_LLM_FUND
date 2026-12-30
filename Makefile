PY ?= .venv/bin/python
PORT ?= 8018

.PHONY: setup tokenizer evalset tokens embed controls context eval report api smoke test all clean

setup:
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

# 11 MB, from the official Qwen3-8B repository (git-ignored).
tokenizer:
	mkdir -p models
	curl -sL -o models/qwen3_tokenizer.json \
		https://huggingface.co/Qwen/Qwen3-8B/resolve/main/tokenizer.json
	shasum -a 256 models/qwen3_tokenizer.json

# Freeze the evaluation set. Run once; do not rerun after results exist.
evalset:
	$(PY) scripts/build_eval_set.py

tokens:
	$(PY) scripts/inspect_tokens.py 2>&1 | tee results/token_inspect.log

embed:
	$(PY) scripts/embed_demo.py 2>&1 | tee results/embed.log

controls:
	$(PY) scripts/controlled_generation.py 2>&1 | tee results/controls.log

context:
	$(PY) scripts/context_window.py 2>&1 | tee results/context.log

eval:
	mkdir -p results
	$(PY) scripts/run_eval.py 2>&1 | tee results/eval_log.txt

# Regenerate eval_summary.md / eval_meta.json / chart from recorded samples.
report:
	$(PY) scripts/report_eval.py

api:
	$(PY) scripts/serve.py --port $(PORT)

# Starts the API, records real request/response bodies, stops it again.
smoke:
	mkdir -p results
	@$(PY) scripts/serve.py --port $(PORT) > results/api_server.log 2>&1 & \
	pid=$$!; sleep 4; \
	$(PY) scripts/api_smoke.py --base http://127.0.0.1:$(PORT); \
	status=$$?; kill $$pid; exit $$status

test:
	$(PY) -m pytest 2>&1 | tee results/test_output.txt

all: tokens embed controls context eval test

clean:
	rm -rf .pytest_cache results/*.log results/api_server.log
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
