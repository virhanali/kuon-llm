# Kuon 1 on a 2 vCPU / 7.5 GiB VPS (AMD EPYC AVX2)

Kuon 1 = **Nanbeige4.3-3B** (GGUF `Q4_K_M`, ~1.9 GiB) served by
`llama-server` on `127.0.0.1:8081`, with the `kuon_agent` server
(OpenAI-compatible API + grounded search + deterministic business tools)
on `127.0.0.1:8000` in front of it. Alternative: `bash deploy/setup-vps.sh`
does everything below in one run.

## 1. System packages + llama-server

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git curl \
    build-essential cmake libcurl4-openssl-dev caddy

# Build llama-server on this machine (GGML_NATIVE matches this EPYC CPU):
git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build /tmp/llama.cpp/build -j 2 --target llama-server
sudo install -m 0755 /tmp/llama.cpp/build/bin/llama-server /usr/local/bin/llama-server
```

## 2. Model weights

Place the Nanbeige4.3-3B `Q4_K_M` GGUF at
`/home/ubuntu/kuon-llm/models/Nanbeige4.3-3B-Q4_K_M.gguf`
(direct download URL: `curl -fL -o <path>.partial <url>` then rename;
`deploy/setup-vps.sh` accepts `NANBEIGE_GGUF_URL` / `NANBEIGE_GGUF_SRC`).

## 3. Kuon repo + agent server

The server path is stdlib-only, so install without the torch-heavy
dependency set (that set is only for the legacy `kuon/` research package):

```bash
git clone https://github.com/virhanali/kuon-llm.git /home/ubuntu/kuon-llm
cd /home/ubuntu/kuon-llm
python3 -m venv venv
venv/bin/pip install --no-deps -e .
venv/bin/python -m kuon_agent.server --engine llama-server \
    --llama-url http://127.0.0.1:8081 --bind 127.0.0.1 --port 8000 &
curl -s localhost:8000/api/kuon/health
```

## 4. systemd services

```bash
# Bearer auth for /v1/*. Without this file the API accepts anyone.
sudo install -d -m 750 /etc/kuon
printf 'KUON_API_KEY=%s\n' "$(openssl rand -hex 24)" | sudo tee /etc/kuon/kuon-api.env >/dev/null
sudo chmod 600 /etc/kuon/kuon-api.env
# Optional: append EXA_API_KEY=... to that file for Exa-backed web search.
# Without a key, General QA web search uses DuckDuckGo + Wikipedia.

sudo cp deploy/kuon-llama.service deploy/kuon-studio.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now kuon-llama kuon-studio
```

Budgets: `kuon-llama` is capped at `MemoryMax=4500M`
(`-t 2 -c 4096 --cache-ram 256 --parallel 1`); the agent is capped at
1200M and is tiny in practice. `thinking` mode is off by default
(`KUON_ENABLE_THINKING=1` does not belong on this box: reasoning tokens
are the slow path on 2 vCPU).

`/health` and `/api/kuon/health` stay open for the landing page probe
(`status: "ok"`, `model: "kuon-1"`). `/v1/models` and
`/v1/chat/completions` return 401 without the matching Bearer key.

## 5. Caddy (kuonstudio.com + TLS otomatis)

Point the domain's A record at the VPS IP first, then:

```bash
sudo cp deploy/Caddyfile /etc/caddy/Caddyfile
sudo systemctl reload caddy
```

Caddy obtains the certificate automatically. Open https://kuonstudio.com.

## Swap (recommended on 7.5 GiB)

```bash
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

Verify after deploy:

```bash
curl -s 127.0.0.1:8081/health
curl -s 127.0.0.1:8000/api/kuon/health
journalctl -u kuon-llama -u kuon-studio --since -5min --no-pager | tail -n 50
```
