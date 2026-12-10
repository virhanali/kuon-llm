"""Pluggable answer engines for the agent.

All engines implement a single method: `complete(prompt) -> str`.

- MockEngine          deterministic, for tests and dry runs (no model needed)
- OpenAICompatEngine  llama-server (production Kuon 1: Nanbeige4.3-3B GGUF
                      via /v1/chat/completions), also vLLM/Modal/RunPod
- OllamaEngine        a local model served by Ollama (e.g. qwen2.5-coder:7b)
- LlamaCppEngine      a GGUF file via the llama-cli binary
- KuonEngine          legacy: a trained Kuon checkpoint via the kuon package
                      (torch); kept for tests/research, not the VPS path

Swapping engines changes quality; the agent loop stays identical.
"""

from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Protocol

from kuon_agent.text import ThinkStripper, strip_thinking

# Re-exported for callers that already import the helpers from here.
strip_think_blocks = strip_thinking

__all__ = [
    "Engine", "MockEngine", "KuonEngine", "OllamaEngine", "LlamaCppEngine",
    "OpenAICompatEngine", "PlannerExecutorRouter",
    "ThinkStripper", "strip_thinking", "strip_think_blocks",
]


class Engine(Protocol):
    name: str

    def complete(self, prompt: str, max_tokens: int = 256) -> str:  # pragma: no cover - protocol
        ...


class MockEngine:
    """Deterministic engine for tests: echoes a grounded-looking stub."""

    name = "mock"

    def complete(self, prompt: str, max_tokens: int = 256) -> str:
        return "[mock] Based on the evidence provided, I cannot verify this answer."


class KuonEngine:
    name = "kuon"

    def __init__(self, checkpoint: str, device: str | None = None,
                 *, tokenizer_path: str | Path | None = None, temperature: float = 0.0,
                 repetition_penalty: float = 1.0, no_repeat_ngram_size: int = 4,
                 quantize_cpu: bool | None = None):
        import os
        import torch

        from kuon.config import ModelConfig
        from kuon.model import Transformer
        from kuon.quant import QUANT_FORMAT_INT8, apply_cpu_int8_runtime, dequantize_state_dict_int8
        from kuon.tokenizer import BPETokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            cpu_threads = os.environ.get("KUON_CPU_THREADS")
            if cpu_threads and cpu_threads.isdigit():
                torch.set_num_threads(int(cpu_threads))
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model_cfg = ModelConfig(**state["model_cfg"])
        # the tokenizer lives next to the checkpoint when shipped (release
        # asset), or in the original data dir on the training machine
        candidates = [Path(tokenizer_path)] if tokenizer_path else [
            Path(checkpoint).parent / "tokenizer.json",
            Path(state.get("train_cfg", {}).get("data_dir", "")) / "tokenizer.json",
        ]
        for candidate in candidates:
            if candidate.exists():
                self.tokenizer = BPETokenizer.load(candidate)
                break
        else:
            raise FileNotFoundError(
                "tokenizer.json not found next to the checkpoint. "
                f"Looked in: {[str(c) for c in candidates]}. "
                "Download it from the GitHub release into the checkpoint folder.")
        if self.tokenizer.vocab_size != self.model_cfg.vocab_size:
            raise ValueError("tokenizer vocabulary size does not match checkpoint")
        self.model = Transformer(self.model_cfg).eval()
        is_quant_ckpt = state.get("quant") == QUANT_FORMAT_INT8
        if is_quant_ckpt:
            sd = dequantize_state_dict_int8(
                state["model_quant"], tie_word_embeddings=self.model_cfg.tie_word_embeddings
            )
            self.model.load_state_dict(sd)
        else:
            self.model.load_state_dict(state["model"])
        env_quant = os.environ.get("KUON_QUANT", "").strip().lower()
        if quantize_cpu is not None:
            use_cpu_int8 = bool(quantize_cpu)
        elif env_quant in ("0", "false", "off", "fp32", "none"):
            use_cpu_int8 = False
        else:
            use_cpu_int8 = env_quant in ("dyn_int8", "dynamic", "int8_dyn", "int8", "1", "true")
        self.quant_mode = (
            "int8" if (self.device == "cpu" and use_cpu_int8)
            else ("int8_weights" if is_quant_ckpt else "fp32")
        )
        if self.device == "cpu" and use_cpu_int8:
            self.model = apply_cpu_int8_runtime(self.model)
        else:
            self.model = self.model.to(self.device)

    def prompt_fits(self, prompt: str, max_tokens: int) -> bool:
        return len(self.tokenizer.encode(prompt)) + max_tokens <= self.model_cfg.block_size

    def complete_stream(self, prompt: str, max_tokens: int = 256, *,
                        temperature: float | None = None):
        """Yield incremental decoded text deltas live as each token is generated."""
        from kuon.generate import generate

        temp = self.temperature if temperature is None else float(temperature)
        ids = self.torch.tensor([self.tokenizer.encode(prompt)], dtype=self.torch.long,
                                device=self.device)
        out: list[int] = []
        emitted = ""
        for step in generate(
            self.model, ids, max_new_tokens=max_tokens, temperature=temp,
            top_k=40, top_p=0.9, eos_id=self.tokenizer.eos_id,
            repetition_penalty=self.repetition_penalty,
            no_repeat_ngram_size=self.no_repeat_ngram_size,
        ):
            tid = step[0]
            if self.tokenizer.eos_id is not None and tid == self.tokenizer.eos_id:
                break
            out.append(tid)
            decoded = self.tokenizer.decode(out)
            # Hold back trailing replacement chars from partial multi-byte UTF-8 sequences
            safe = decoded.rstrip("\ufffd")
            if len(safe) > len(emitted):
                delta = safe[len(emitted):]
                emitted = safe
                yield delta
        final = self.tokenizer.decode(out)
        if len(final) > len(emitted):
            yield final[len(emitted):]

    def complete(self, prompt: str, max_tokens: int = 256, *,
                 temperature: float | None = None) -> str:
        from kuon.generate import generate

        temp = self.temperature if temperature is None else float(temperature)
        ids = self.torch.tensor([self.tokenizer.encode(prompt)], dtype=self.torch.long,
                                device=self.device)
        out = [step[0] for step in generate(
            self.model, ids, max_new_tokens=max_tokens, temperature=temp,
            top_k=40, top_p=0.9, eos_id=self.tokenizer.eos_id,
            repetition_penalty=self.repetition_penalty,
            no_repeat_ngram_size=self.no_repeat_ngram_size)]
        if self.tokenizer.eos_id is not None:
            out = [token for token in out if token != self.tokenizer.eos_id]
        return self.tokenizer.decode(out).strip()


class OllamaEngine:
    name = "ollama"

    def __init__(self, model: str = "qwen2.5-coder:7b", host: str = "http://localhost:11434"):
        self.model = model
        self.host = host.rstrip("/")

    def complete(self, prompt: str, max_tokens: int = 256) -> str:
        payload = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0.3},
        }).encode()
        req = urllib.request.Request(self.host + "/api/generate", data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as response:
            return strip_thinking(json.loads(response.read()).get("response", ""))


class LlamaCppEngine:
    name = "llamacpp"

    def __init__(self, model_path: str, binary: str = "llama-cli", n_ctx: int = 4096):
        self.model_path = model_path
        self.binary = binary
        self.n_ctx = n_ctx

    def complete(self, prompt: str, max_tokens: int = 256) -> str:
        cmd = [
            self.binary, "-m", self.model_path, "-p", prompt,
            "-n", str(max_tokens), "--temp", "0.3", "-c", str(self.n_ctx),
            "--no-display-prompt",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        return strip_thinking(result.stdout)


class OpenAICompatEngine:
    """HTTP client for llama-server / vLLM / Modal / RunPod (OpenAI-compatible /v1/chat/completions).

    Production Kuon 1 on the VPS is Nanbeige4.3-3B (GGUF Q4_K_M) served by
    llama-server on 127.0.0.1:8081 under the public alias ``kuon-1``.
    Defaults suit a 2 vCPU / 7.5 GiB box: 4096 context, no thinking mode
    (verbose reasoning tokens are the slow path on CPU), 180s timeout.
    Any ``<think>`` block that still slips through is stripped here, in
    both plain and SSE streaming responses; a separate ``reasoning_content``
    field, when a server sends one, is never returned as the answer.
    """

    name = "kuon-1"
    supports_chat = True

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8081",
        *,
        model: str = "kuon-1",
        api_key: str | None = None,
        n_ctx: int = 4096,
        temperature: float = 0.3,
        quant_mode: str = "q4_k_m",
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        timeout: int = 180,
        stop_tokens: tuple[str, ...] | None = ("<|im_end|>",),
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.n_ctx = n_ctx
        self.temperature = temperature
        self.quant_mode = quant_mode
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        self.timeout = max(1, int(timeout))
        self.stop_tokens = list(stop_tokens) if stop_tokens else []

    def _completions_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def prompt_fits(self, prompt: str, max_tokens: int = 256) -> bool:
        return (len(prompt) // 3) + max_tokens <= self.n_ctx

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _payload(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        temperature: float | None,
        stream: bool,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ) -> bytes:
        temp = self.temperature if temperature is None else float(temperature)
        think = self.enable_thinking if enable_thinking is None else bool(enable_thinking)
        effort = self.reasoning_effort if reasoning_effort is None else reasoning_effort
        body: dict = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temp,
            "top_p": 0.9,
            "stream": stream,
        }
        if self.stop_tokens:
            body["stop"] = list(self.stop_tokens)
        if effort:
            body["reasoning_effort"] = effort
        else:
            body["chat_template_kwargs"] = {"enable_thinking": think}
        return json.dumps(body).encode("utf-8")

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 320,
        *,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        req = urllib.request.Request(
            self._completions_url(),
            data=self._payload(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            ),
            headers=self._headers(),
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            data = json.loads(response.read().decode("utf-8", errors="replace"))
        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return strip_thinking(_content_text(msg.get("content")))

    def chat_stream(
        self,
        messages: list[dict],
        max_tokens: int = 320,
        *,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ):
        req = urllib.request.Request(
            self._completions_url(),
            data=self._payload(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            ),
            headers=self._headers(),
        )
        stripper = ThinkStripper()
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            for raw_line in response:
                line = (
                    raw_line.decode("utf-8", errors="replace").strip()
                    if isinstance(raw_line, (bytes, bytearray))
                    else str(raw_line).strip()
                )
                if not line.startswith("data:"):
                    continue
                chunk_str = line[5:].strip()
                if not chunk_str or chunk_str == "[DONE]":
                    break
                try:
                    frame = json.loads(chunk_str)
                except json.JSONDecodeError:
                    continue
                choices = frame.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                # A separate reasoning_content delta is thinking, not answer text.
                piece = _content_text(delta.get("content"))
                if piece:
                    visible = stripper.feed(piece)
                    if visible:
                        yield visible
        tail = stripper.finish()
        if tail:
            yield tail

    def complete(self, prompt: str, max_tokens: int = 320, *, temperature: float | None = None) -> str:
        return self.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=temperature)

    def complete_stream(self, prompt: str, max_tokens: int = 320, *, temperature: float | None = None):
        return self.chat_stream([{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=temperature)


def _content_text(content) -> str:
    """Flatten OpenAI content (string or text-parts list) to plain text."""
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "")


class PlannerExecutorRouter:
    """Routes heavy reasoning/planning/verification to Kuon 1.1 (27B) and fast steps to Kuon 1.1 (9B)."""

    HEAVY_MODES = frozenset({"plan", "diagnose", "patch", "verify", "judge"})

    def __init__(self, planner, executor=None):
        self.planner = planner
        self.executor = executor or planner

    def select(self, mode: str = "fast"):
        return self.planner if mode in self.HEAVY_MODES else self.executor

    def chat(
        self,
        messages: list[dict],
        *,
        mode: str = "fast",
        max_tokens: int = 1024,
        temperature: float | None = None,
    ) -> str:
        engine = self.select(mode)
        heavy = mode in self.HEAVY_MODES
        if hasattr(engine, "chat"):
            effort = getattr(engine, "reasoning_effort", None) or ("xhigh" if heavy else None)
            try:
                return strip_thinking(engine.chat(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    enable_thinking=heavy,
                    reasoning_effort=effort,
                ))
            except TypeError:
                return strip_thinking(
                    engine.chat(messages, max_tokens=max_tokens, temperature=temperature))
        prompt = "\n\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
        return strip_thinking(engine.complete(prompt, max_tokens=max_tokens))
