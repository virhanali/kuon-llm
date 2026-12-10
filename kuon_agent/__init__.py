"""Kuon Agent: the evidence-grounded loop around the Kuon 1 engine.

No agent framework. Small parts:

    rag.py     BM25 retrieval over local text (implemented here)
    search.py  Wikipedia API + DuckDuckGo HTML search (stdlib urllib),
               relevance filtering, and honest abstention support
    llm.py     pluggable engines: llama-server (production Kuon 1),
               Ollama, llama.cpp, mock, legacy Kuon checkpoint
    agent.py   the loop: gather evidence -> answer with citations,
               or abstain when the evidence does not answer the question

The model is a swappable engine; the agent is the system around it.
Production Kuon 1 is Nanbeige4.3-3B (GGUF) served by llama-server.
"""

__version__ = "0.1.0"

from kuon_agent.agent import AgentConfig, KuonAgent

__all__ = ["AgentConfig", "KuonAgent", "__version__"]
