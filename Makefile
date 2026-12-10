PYTHON := venv/bin/python

.PHONY: setup test serve clean

setup:
	uv venv venv 2>/dev/null || true
	uv pip install --python $(PYTHON) -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

# Production Kuon 1: llama-server (Nanbeige4.3-3B GGUF) on 127.0.0.1:8081
# must already be running; see deploy/kuon-llama.service.
serve:
	$(PYTHON) -m kuon_agent.server --engine llama-server --llama-url http://127.0.0.1:8081 --bind 127.0.0.1 --port 8000

clean:
	rm -rf checkpoints logs
