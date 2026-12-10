FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY kuon_agent ./kuon_agent
# Server path is stdlib-only; skip the torch-heavy dependency set.
# llama-server itself is NOT in this image: run it on the host (see
# deploy/kuon-llama.service) and point KUON_LLAMA_SERVER at it.
RUN pip install --no-cache-dir --no-deps -e .

ENV KUON_ENGINE=llama-server \
    KUON_LLAMA_SERVER=http://host.docker.internal:8081 \
    KUON_LLAMA_MODEL=kuon-1
EXPOSE 8000
CMD ["python", "-m", "kuon_agent.server", "--engine", "llama-server", "--llama-url", "http://host.docker.internal:8081", "--bind", "0.0.0.0", "--port", "8000"]
