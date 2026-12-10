#!/usr/bin/env bash
# Kuon 1 on a 2 vCPU / 7.5 GiB RAM VPS (AMD EPYC AVX2):
#   llama-server (Nanbeige4.3-3B GGUF Q4_K_M) on 127.0.0.1:8081
#   + kuon_agent server on 127.0.0.1:8000 (systemd: kuon-llama, kuon-studio)
#
# Usage (as the ubuntu user, with sudo):
#   NANBEIGE_GGUF_URL="https://.../Nanbeige4.3-3B-Q4_K_M.gguf" bash deploy/setup-vps.sh
# or place the GGUF at $MODEL_PATH yourself first, or point
# NANBEIGE_GGUF_SRC at a local file. Re-running updates the repo and
# services in place. Swap/2G-swap guidance: see deploy/vps.md.
set -euo pipefail

APP_DIR="${APP_DIR:-$HOME/kuon-llm}"
REPO_URL="${KUON_REPO_URL:-https://github.com/virhanali/kuon-llm.git}"
MODEL_DIR="${MODEL_DIR:-$APP_DIR/models}"
MODEL_FILE="${MODEL_FILE:-Nanbeige4.3-3B-Q4_K_M.gguf}"
MODEL_PATH="$MODEL_DIR/$MODEL_FILE"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-/usr/local/bin/llama-server}"

echo "[kuon-setup] APP_DIR=$APP_DIR MODEL_PATH=$MODEL_PATH"

# 1. System packages ---------------------------------------------------------
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip git curl \
    build-essential cmake libcurl4-openssl-dev

# 2. llama-server (built on this machine so GGML_NATIVE matches the EPYC) --
if [[ ! -x "$LLAMA_SERVER_BIN" ]]; then
  echo "[kuon-setup] Building llama-server from ggml-org/llama.cpp ..."
  BUILD_DIR="$(mktemp -d)"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$BUILD_DIR/llama.cpp"
  cmake -S "$BUILD_DIR/llama.cpp" -B "$BUILD_DIR/llama.cpp/build" \
      -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
  cmake --build "$BUILD_DIR/llama.cpp/build" -j 2 --target llama-server
  sudo install -m 0755 "$BUILD_DIR/llama.cpp/build/bin/llama-server" "$LLAMA_SERVER_BIN"
  rm -rf "$BUILD_DIR"
else
  echo "[kuon-setup] llama-server already present at $LLAMA_SERVER_BIN"
fi

# 3. Model weights ------------------------------------------------------------
mkdir -p "$MODEL_DIR"
if [[ ! -f "$MODEL_PATH" ]]; then
  if [[ -n "${NANBEIGE_GGUF_SRC:-}" ]]; then
    echo "[kuon-setup] Copying model from $NANBEIGE_GGUF_SRC"
    cp "$NANBEIGE_GGUF_SRC" "$MODEL_PATH"
  elif [[ -n "${NANBEIGE_GGUF_URL:-}" ]]; then
    echo "[kuon-setup] Downloading GGUF from NANBEIGE_GGUF_URL ..."
    curl -fL --retry 3 -o "$MODEL_PATH.partial" "$NANBEIGE_GGUF_URL"
    mv "$MODEL_PATH.partial" "$MODEL_PATH"
  else
    echo "[kuon-setup] Model file missing: $MODEL_PATH" >&2
    echo "[kuon-setup] Place the Nanbeige4.3-3B Q4_K_M GGUF there, or re-run with:" >&2
    echo "[kuon-setup]   NANBEIGE_GGUF_URL='https://<direct-gguf-download-url>' bash deploy/setup-vps.sh" >&2
    exit 1
  fi
fi
echo "[kuon-setup] Model ready: $(du -h "$MODEL_PATH" | cut -f1)"

# 4. Repo + Python environment -------------------------------------------------
# The server path is stdlib-only, so install with --no-deps: the torch-heavy
# dependency set in pyproject.toml is only for the legacy kuon/ package and
# its tests, which the VPS does not run.
if [[ ! -d "$APP_DIR/.git" ]]; then
  git clone "$REPO_URL" "$APP_DIR"
else
  git -C "$APP_DIR" pull --ff-only
fi
cd "$APP_DIR"
python3 -m venv venv
venv/bin/pip install --no-cache-dir --upgrade pip
venv/bin/pip install --no-cache-dir --no-deps -e .

# 5. Bearer key (kept across re-runs) ------------------------------------------
sudo install -d -m 750 /etc/kuon
if [[ ! -f /etc/kuon/kuon-api.env ]]; then
  printf 'KUON_API_KEY=%s\n' "$(openssl rand -hex 24)" | sudo tee /etc/kuon/kuon-api.env >/dev/null
  sudo chmod 600 /etc/kuon/kuon-api.env
  echo "[kuon-setup] Wrote new KUON_API_KEY to /etc/kuon/kuon-api.env (600)"
else
  echo "[kuon-setup] Keeping existing /etc/kuon/kuon-api.env"
fi

# 6. systemd units ---------------------------------------------------------------
sudo cp deploy/kuon-llama.service /etc/systemd/system/kuon-llama.service
sudo cp deploy/kuon-studio.service /etc/systemd/system/kuon-studio.service
sudo systemctl daemon-reload
sudo systemctl enable --now kuon-llama.service kuon-studio.service

# 7. Smoke checks ------------------------------------------------------------------
echo "[kuon-setup] Waiting for llama-server on 127.0.0.1:8081 ..."
for _ in $(seq 1 30); do
  if curl -fsS --max-time 5 http://127.0.0.1:8081/health >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
curl -fsS --max-time 10 http://127.0.0.1:8081/health; echo
echo "[kuon-setup] Kuon 1 agent health:"
curl -fsS --max-time 10 http://127.0.0.1:8000/api/kuon/health; echo
echo "[kuon-setup] Done. Logs: journalctl -u kuon-llama -f / journalctl -u kuon-studio -f"
