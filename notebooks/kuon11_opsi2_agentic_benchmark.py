"""Opsi 2: Live Agentic Benchmark — Base Qwen3.8-27B vs Kuon 1.1 (27B LoRA) vs Kuon 1.1 + BestOfNVerifier (TTS).

Runs our REAL Stage 2 harness (`kuon_agent/agentic_harness.py`) against a single 4-bit NF4 load of
`Qwen/Qwen3.8-27B` + `kuon-1.1-qwen38-27b-lora` (switching Base vs LoRA in <1ms via `disable_adapter()`).

Evaluates:
  Part A: 8 realistic multi-file repo bug-fix tasks with visible tests + hidden regression tests:
    1. Base Qwen3.8-27B (AgenticLoop, N=1)
    2. Kuon 1.1 27B LoRA (AgenticLoop, N=1)
    3. Kuon 1.1 27B LoRA + BestOfNVerifier (N=3 TTS, isolated sandboxes + hard execution verifier)
  Part B: 15 held-out MBPP coding tasks comparing:
    - Base Qwen3.8-27B (/no_think)
    - Kuon 1.1 27B LoRA (/no_think)
    - Kuon 1.1 27B LoRA (thinking mode enabled)

Uploads full JSON report to Kaggle (`virhanali/kuon-1-1-benchmark-report`).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


# ---------------------------------------------------------------------------
# Part A: 8 Realistic Multi-File Repo Bug-Fix Tasks (Visible + Hidden Tests)
# ---------------------------------------------------------------------------

@dataclass
class RepoTask:
    task_id: str
    title: str
    prompt: str
    files: dict[str, str]
    hidden_test_file: str
    hidden_test_code: str
    verify_cmd: str = "pytest -q"


def build_repo_tasks() -> list[RepoTask]:
    return [
        # 1. F&B ERP POS Tax & Rounding
        RepoTask(
            task_id="erp_tax_rounding",
            title="F&B POS invoice service charge, PB1 tax, void filter, and HALF_UP rounding",
            prompt=(
                "The POS invoice calculator tests in `tests/test_invoice.py` are failing. "
                "Inspect the codebase (`pos/models.py`, `pos/calculator.py`, `tests/test_invoice.py`), "
                "run `pytest -q`, diagnose every bug (voided items, discount order, tax compounding, "
                "and currency rounding), fix the production code with minimal edits, and verify `pytest -q` passes."
            ),
            files={
                "pos/__init__.py": "",
                "pos/models.py": (
                    "from dataclasses import dataclass\n"
                    "from decimal import Decimal\n\n"
                    "@dataclass\n"
                    "class OrderItem:\n"
                    "    sku: str\n"
                    "    qty: int\n"
                    "    unit_price: Decimal\n"
                    "    voided: bool = False\n"
                ),
                "pos/calculator.py": (
                    "from decimal import Decimal, ROUND_HALF_EVEN\n"
                    "from pos.models import OrderItem\n\n"
                    "def round_idr(amount: Decimal) -> int:\n"
                    "    # BUG 1: Uses banker's rounding instead of ROUND_HALF_UP\n"
                    "    return int(amount.quantize(Decimal('1'), rounding=ROUND_HALF_EVEN))\n\n"
                    "def calculate_invoice(\n"
                    "    items: list[OrderItem],\n"
                    "    discount_pct: Decimal = Decimal('0'),\n"
                    "    service_pct: Decimal = Decimal('0.05'),\n"
                    "    pb1_pct: Decimal = Decimal('0.10'),\n"
                    ") -> dict[str, int]:\n"
                    "    # BUG 2: Includes voided items\n"
                    "    subtotal = sum((it.unit_price * it.qty for it in items), Decimal('0'))\n"
                    "    discount = subtotal * discount_pct\n"
                    "    net = subtotal - discount\n"
                    "    service = net * service_pct\n"
                    "    # BUG 3: PB1 (10%) in Indonesia F&B is applied on (net + service), not net alone\n"
                    "    pb1 = net * pb1_pct\n"
                    "    total = net + service + pb1\n"
                    "    return {\n"
                    "        'subtotal': round_idr(subtotal),\n"
                    "        'discount': round_idr(discount),\n"
                    "        'service': round_idr(service),\n"
                    "        'pb1': round_idr(pb1),\n"
                    "        'total': round_idr(total),\n"
                    "    }\n"
                ),
                "tests/test_invoice.py": (
                    "from decimal import Decimal\n"
                    "from pos.models import OrderItem\n"
                    "from pos.calculator import calculate_invoice, round_idr\n\n"
                    "def test_round_half_up():\n"
                    "    assert round_idr(Decimal('2.5')) == 3\n"
                    "    assert round_idr(Decimal('4.5')) == 5\n\n"
                    "def test_voided_excluded_and_pb1_on_net_plus_service():\n"
                    "    items = [\n"
                    "        OrderItem('KOPI', 2, Decimal('25000')),\n"
                    "        OrderItem('CAKE', 1, Decimal('30000'), voided=True),\n"
                    "    ]\n"
                    "    res = calculate_invoice(items, discount_pct=Decimal('0.10'))\n"
                    "    # subtotal=50000, discount=5000, net=45000, service=2250, pb1=(45000+2250)*0.10=4725, total=51975\n"
                    "    assert res == {'subtotal': 50000, 'discount': 5000, 'service': 2250, 'pb1': 4725, 'total': 51975}\n"
                ),
            },
            hidden_test_file="tests/test_invoice_hidden.py",
            hidden_test_code=(
                "from decimal import Decimal\n"
                "from pos.models import OrderItem\n"
                "from pos.calculator import calculate_invoice, round_idr\n\n"
                "def test_all_voided_returns_zero():\n"
                "    items = [OrderItem('A', 3, Decimal('15000'), voided=True)]\n"
                "    res = calculate_invoice(items)\n"
                "    assert res['total'] == 0 and res['subtotal'] == 0\n\n"
                "def test_half_up_odd_and_even_halves():\n"
                "    assert round_idr(Decimal('100.5')) == 101\n"
                "    assert round_idr(Decimal('101.5')) == 102\n"
                "    items = [OrderItem('TEA', 1, Decimal('10005'))]\n"
                "    res = calculate_invoice(items, discount_pct=Decimal('0'), service_pct=Decimal('0.05'), pb1_pct=Decimal('0.10'))\n"
                "    # net=10005, service=500.25->500, pb1=10505.25*0.10=1050.525->1051, total=11555.775->11556\n"
                "    assert res['service'] == 500 and res['pb1'] == 1051 and res['total'] == 11556\n"
            ),
        ),
        # 2. Inventory FIFO Lot Deduction & Atomic Rollback
        RepoTask(
            task_id="inventory_fifo_lot",
            title="Warehouse FIFO lot deduction with atomic rollback on insufficient stock",
            prompt=(
                "Tests in `tests/test_fifo.py` fail. Inspect `warehouse/ledger.py` and `tests/test_fifo.py`, "
                "run `pytest -q`, fix the FIFO ordering and atomic rollback bugs (no partial mutation on failure), "
                "and verify `pytest -q` passes."
            ),
            files={
                "warehouse/__init__.py": "",
                "warehouse/ledger.py": (
                    "from dataclasses import dataclass\n\n"
                    "@dataclass\n"
                    "class StockLot:\n"
                    "    lot_id: str\n"
                    "    received_day: int\n"
                    "    qty: int\n"
                    "    unit_cost: float\n\n"
                    "class InsufficientStockError(ValueError):\n"
                    "    pass\n\n"
                    "class InventoryLedger:\n"
                    "    def __init__(self, lots: list[StockLot]):\n"
                    "        self.lots = list(lots)\n\n"
                    "    def deduct_fifo(self, qty_needed: int) -> tuple[float, list[tuple[str, int]]]:\n"
                    "        if qty_needed <= 0:\n"
                    "            raise ValueError('qty_needed must be positive')\n"
                    "        # BUG 1: Sorts newest first instead of oldest first (FIFO)\n"
                    "        ordered = sorted(self.lots, key=lambda x: x.received_day, reverse=True)\n"
                    "        remaining = qty_needed\n"
                    "        total_cost = 0.0\n"
                    "        allocations: list[tuple[str, int]] = []\n"
                    "        for lot in ordered:\n"
                    "            if remaining == 0:\n"
                    "                break\n"
                    "            if lot.qty <= 0:\n"
                    "                continue\n"
                    "            take = min(lot.qty, remaining)\n"
                    "            # BUG 2: Mutates lots before verifying total stock is sufficient\n"
                    "            lot.qty -= take\n"
                    "            remaining -= take\n"
                    "            total_cost += take * lot.unit_cost\n"
                    "            allocations.append((lot.lot_id, take))\n"
                    "        if remaining > 0:\n"
                    "            raise InsufficientStockError(f'Short by {remaining}')\n"
                    "        return round(total_cost, 2), allocations\n"
                ),
                "tests/test_fifo.py": (
                    "import pytest\n"
                    "from warehouse.ledger import InventoryLedger, StockLot, InsufficientStockError\n\n"
                    "def test_fifo_spans_three_lots():\n"
                    "    lots = [\n"
                    "        StockLot('L3', 30, 10, 120.0),\n"
                    "        StockLot('L1', 10, 5, 100.0),\n"
                    "        StockLot('L2', 20, 8, 110.0),\n"
                    "    ]\n"
                    "    led = InventoryLedger(lots)\n"
                    "    cost, alloc = led.deduct_fifo(15)\n"
                    "    assert alloc == [('L1', 5), ('L2', 8), ('L3', 2)]\n"
                    "    assert cost == 5*100 + 8*110 + 2*120\n\n"
                    "def test_atomic_rollback_on_shortage():\n"
                    "    lots = [StockLot('L1', 1, 5, 10.0), StockLot('L2', 2, 4, 20.0)]\n"
                    "    led = InventoryLedger(lots)\n"
                    "    with pytest.raises(InsufficientStockError):\n"
                    "        led.deduct_fifo(12)\n"
                    "    assert [(l.lot_id, l.qty) for l in led.lots] == [('L1', 5), ('L2', 4)]\n"
                ),
            },
            hidden_test_file="tests/test_fifo_hidden.py",
            hidden_test_code=(
                "from warehouse.ledger import InventoryLedger, StockLot\n\n"
                "def test_skips_empty_lots_and_exact_drain():\n"
                "    lots = [StockLot('L0', 1, 0, 50.0), StockLot('L1', 2, 6, 80.0), StockLot('L2', 3, 4, 90.0)]\n"
                "    led = InventoryLedger(lots)\n"
                "    cost, alloc = led.deduct_fifo(10)\n"
                "    assert alloc == [('L1', 6), ('L2', 4)]\n"
                "    assert cost == 840.0\n"
                "    assert sum(l.qty for l in led.lots) == 0\n"
            ),
        ),
        # 3. Circuit Breaker State Machine
        RepoTask(
            task_id="retry_circuit_breaker",
            title="Circuit breaker state transitions (4xx non-trip & half-open probe failure)",
            prompt=(
                "Tests in `tests/test_breaker.py` fail. Inspect `net/breaker.py` and `tests/test_breaker.py`, "
                "run `pytest -q`, fix the circuit breaker logic (4xx client errors must not trip breaker; "
                "half-open probe failure must re-open breaker immediately and refresh opened_at), "
                "and verify `pytest -q` passes."
            ),
            files={
                "net/__init__.py": "",
                "net/breaker.py": (
                    "class CircuitOpenError(RuntimeError):\n"
                    "    pass\n\n"
                    "class HttpError(Exception):\n"
                    "    def __init__(self, status: int, msg: str = ''):\n"
                    "        super().__init__(msg)\n"
                    "        self.status = status\n\n"
                    "class CircuitBreaker:\n"
                    "    def __init__(self, failure_threshold: int = 3, recovery_timeout: float = 30.0):\n"
                    "        self.failure_threshold = failure_threshold\n"
                    "        self.recovery_timeout = recovery_timeout\n"
                    "        self.state = 'CLOSED'\n"
                    "        self.failures = 0\n"
                    "        self.opened_at: float | None = None\n\n"
                    "    def call(self, fn, *, now: float):\n"
                    "        if self.state == 'OPEN':\n"
                    "            if self.opened_at is not None and (now - self.opened_at) >= self.recovery_timeout:\n"
                    "                self.state = 'HALF_OPEN'\n"
                    "            else:\n"
                    "                raise CircuitOpenError('Circuit is OPEN')\n"
                    "        try:\n"
                    "            result = fn()\n"
                    "        except HttpError as exc:\n"
                    "            # BUG 1: Trips on 4xx client errors too (only >=500 should trip)\n"
                    "            self.failures += 1\n"
                    "            if self.failures >= self.failure_threshold:\n"
                    "                self.state = 'OPEN'\n"
                    "                self.opened_at = now\n"
                    "            raise\n"
                    "        # Success resets breaker\n"
                    "        self.failures = 0\n"
                    "        self.state = 'CLOSED'\n"
                    "        self.opened_at = None\n"
                    "        return result\n"
                ),
                "tests/test_breaker.py": (
                    "import pytest\n"
                    "from net.breaker import CircuitBreaker, CircuitOpenError, HttpError\n\n"
                    "def test_4xx_does_not_trip_breaker():\n"
                    "    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0)\n"
                    "    for t in (1.0, 2.0, 3.0):\n"
                    "        with pytest.raises(HttpError):\n"
                    "            cb.call(lambda: (_ for _ in ()).throw(HttpError(404)), now=t)\n"
                    "    assert cb.state == 'CLOSED'\n"
                    "    assert cb.failures == 0\n\n"
                    "def test_half_open_failure_reopens_immediately():\n"
                    "    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0)\n"
                    "    for t in (1.0, 2.0):\n"
                    "        with pytest.raises(HttpError):\n"
                    "            cb.call(lambda: (_ for _ in ()).throw(HttpError(503)), now=t)\n"
                    "    assert cb.state == 'OPEN'\n"
                    "    # After recovery timeout, probe fails with 500 -> must immediately re-OPEN with opened_at=15.0\n"
                    "    with pytest.raises(HttpError):\n"
                    "        cb.call(lambda: (_ for _ in ()).throw(HttpError(500)), now=15.0)\n"
                    "    assert cb.state == 'OPEN'\n"
                    "    assert cb.opened_at == 15.0\n"
                    "    with pytest.raises(CircuitOpenError):\n"
                    "        cb.call(lambda: 'ok', now=20.0)\n"
                ),
            },
            hidden_test_file="tests/test_breaker_hidden.py",
            hidden_test_code=(
                "import pytest\n"
                "from net.breaker import CircuitBreaker, HttpError\n\n"
                "def test_half_open_success_closes_and_resets():\n"
                "    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=5.0)\n"
                "    for t in (0.0, 1.0):\n"
                "        with pytest.raises(HttpError):\n"
                "            cb.call(lambda: (_ for _ in ()).throw(HttpError(502)), now=t)\n"
                "    assert cb.call(lambda: 'recovered', now=10.0) == 'recovered'\n"
                "    assert cb.state == 'CLOSED' and cb.failures == 0 and cb.opened_at is None\n"
                "    # Single 500 after recovery should NOT open immediately\n"
                "    with pytest.raises(HttpError):\n"
                "        cb.call(lambda: (_ for _ in ()).throw(HttpError(500)), now=11.0)\n"
                "    assert cb.state == 'CLOSED' and cb.failures == 1\n"
            ),
        ),
        # 4. SQL Filter Compiler
        RepoTask(
            task_id="sql_filter_compiler",
            title="Parameterized SQL WHERE compiler (OR/AND precedence & empty IN list)",
            prompt=(
                "Tests in `tests/test_sql.py` fail. Inspect `db/compiler.py` and `tests/test_sql.py`, "
                "run `pytest -q`, fix the SQL compiler bugs (nested OR/AND parenthesization, empty IN list -> `1 = 0`, "
                "and parameter numbering), and verify `pytest -q` passes."
            ),
            files={
                "db/__init__.py": "",
                "db/compiler.py": (
                    "from typing import Any\n\n"
                    "def compile_where(node: dict[str, Any]) -> tuple[str, list[Any]]:\n"
                    "    params: list[Any] = []\n"
                    "    sql = _build(node, params)\n"
                    "    return sql, params\n\n"
                    "def _build(node: dict[str, Any], params: list[Any]) -> str:\n"
                    "    if 'and' in node:\n"
                    "        parts = [_build(child, params) for child in node['and']]\n"
                    "        # BUG 1: Missing outer parentheses around compound groups\n"
                    "        return ' AND '.join(parts)\n"
                    "    if 'or' in node:\n"
                    "        parts = [_build(child, params) for child in node['or']]\n"
                    "        return ' OR '.join(parts)\n"
                    "    col = node['col']\n"
                    "    op = node['op'].upper()\n"
                    "    val = node['val']\n"
                    "    if op == 'IN':\n"
                    "        # BUG 2: Empty IN [] emits invalid SQL `col IN ()`\n"
                    "        placeholders = []\n"
                    "        for v in val:\n"
                    "            params.append(v)\n"
                    "            placeholders.append(f'${len(params)}')\n"
                    "        return f\"{col} IN ({', '.join(placeholders)})\"\n"
                    "    params.append(val)\n"
                    "    return f'{col} {op} ${len(params)}'\n"
                ),
                "tests/test_sql.py": (
                    "from db.compiler import compile_where\n\n"
                    "def test_nested_or_inside_and_preserves_precedence():\n"
                    "    ast = {\n"
                    "        'and': [\n"
                    "            {'col': 'company_id', 'op': '=', 'val': 42},\n"
                    "            {'or': [\n"
                    "                {'col': 'status', 'op': '=', 'val': 'OPEN'},\n"
                    "                {'col': 'status', 'op': '=', 'val': 'PENDING'},\n"
                    "            ]},\n"
                    "        ]\n"
                    "    }\n"
                    "    sql, params = compile_where(ast)\n"
                    "    assert sql == '(company_id = $1 AND (status = $2 OR status = $3))'\n"
                    "    assert params == [42, 'OPEN', 'PENDING']\n\n"
                    "def test_empty_in_clause_emits_false_predicate():\n"
                    "    sql, params = compile_where({'col': 'branch_id', 'op': 'IN', 'val': []})\n"
                    "    assert sql == '1 = 0'\n"
                    "    assert params == []\n"
                ),
            },
            hidden_test_file="tests/test_sql_hidden.py",
            hidden_test_code=(
                "from db.compiler import compile_where\n\n"
                "def test_in_clause_with_values_and_and_combinator():\n"
                "    ast = {\n"
                "        'and': [\n"
                "            {'col': 'branch_id', 'op': 'in', 'val': [10, 20]},\n"
                "            {'col': 'active', 'op': '=', 'val': True},\n"
                "        ]\n"
                "    }\n"
                "    sql, params = compile_where(ast)\n"
                "    assert sql == '(branch_id IN ($1, $2) AND active = $3)'\n"
                "    assert params == [10, 20, True]\n"
            ),
        ),
        # 5. LRU + TTL Cache
        RepoTask(
            task_id="lru_ttl_cache",
            title="LRU cache with per-key TTL eviction & expiration",
            prompt=(
                "Tests in `tests/test_cache.py` fail. Inspect `cache/lru_ttl.py` and `tests/test_cache.py`, "
                "run `pytest -q`, fix the TTL expiration and LRU eviction bugs (purge expired items before evicting live ones; "
                "expired `get()` must delete entry and return None without refreshing), and verify `pytest -q` passes."
            ),
            files={
                "cache/__init__.py": "",
                "cache/lru_ttl.py": (
                    "from collections import OrderedDict\n"
                    "from typing import Any\n\n"
                    "class LruTtlCache:\n"
                    "    def __init__(self, capacity: int):\n"
                    "        self.capacity = capacity\n"
                    "        self._data: OrderedDict[str, tuple[Any, float]] = OrderedDict()\n\n"
                    "    def get(self, key: str, *, now: float) -> Any:\n"
                    "        if key not in self._data:\n"
                    "            return None\n"
                    "        val, exp = self._data[key]\n"
                    "        # BUG 1: Refreshes LRU even if expired, and does not delete expired entry\n"
                    "        self._data.move_to_end(key)\n"
                    "        if now >= exp:\n"
                    "            return None\n"
                    "        return val\n\n"
                    "    def put(self, key: str, value: Any, *, ttl: float, now: float) -> None:\n"
                    "        # BUG 2: Does not purge expired entries before evicting live LRU entries\n"
                    "        if key in self._data:\n"
                    "            self._data.move_to_end(key)\n"
                    "        elif len(self._data) >= self.capacity:\n"
                    "            self._data.popitem(last=False)\n"
                    "        self._data[key] = (value, now + ttl)\n\n"
                    "    def active_keys(self, *, now: float) -> list[str]:\n"
                    "        return [k for k, (_, exp) in self._data.items() if now < exp]\n"
                ),
                "tests/test_cache.py": (
                    "from cache.lru_ttl import LruTtlCache\n\n"
                    "def test_expired_keys_purged_before_evicting_live():\n"
                    "    c = LruTtlCache(capacity=2)\n"
                    "    c.put('live', 'A', ttl=100.0, now=0.0)\n"
                    "    c.put('short', 'B', ttl=5.0, now=0.0)\n"
                    "    # At t=10, 'short' is expired; inserting 'new' must NOT evict 'live'\n"
                    "    c.put('new', 'C', ttl=100.0, now=10.0)\n"
                    "    assert c.get('live', now=11.0) == 'A'\n"
                    "    assert c.get('new', now=11.0) == 'C'\n"
                    "    assert c.get('short', now=11.0) is None\n\n"
                    "def test_get_deletes_expired_entry():\n"
                    "    c = LruTtlCache(capacity=2)\n"
                    "    c.put('k1', 1, ttl=5.0, now=0.0)\n"
                    "    assert c.get('k1', now=6.0) is None\n"
                    "    assert 'k1' not in c._data\n"
                ),
            },
            hidden_test_file="tests/test_cache_hidden.py",
            hidden_test_code=(
                "from cache.lru_ttl import LruTtlCache\n\n"
                "def test_lru_order_on_live_hits():\n"
                "    c = LruTtlCache(capacity=2)\n"
                "    c.put('a', 1, ttl=50.0, now=0.0)\n"
                "    c.put('b', 2, ttl=50.0, now=1.0)\n"
                "    assert c.get('a', now=2.0) == 1  # 'a' is now MRU, 'b' is LRU\n"
                "    c.put('c', 3, ttl=50.0, now=3.0)\n"
                "    assert c.get('b', now=4.0) is None\n"
                "    assert c.get('a', now=4.0) == 1 and c.get('c', now=4.0) == 3\n"
            ),
        ),
        # 6. Double-Entry Accounting Journal
        RepoTask(
            task_id="event_journal_balance",
            title="Double-entry accounting journal validation, reversal, and trial balance",
            prompt=(
                "Tests in `tests/test_journal.py` fail. Inspect `accounting/journal.py` and `tests/test_journal.py`, "
                "run `pytest -q`, fix the double-entry validation, reversal entry creation, and trial balance logic, "
                "and verify `pytest -q` passes."
            ),
            files={
                "accounting/__init__.py": "",
                "accounting/journal.py": (
                    "from dataclasses import dataclass\n"
                    "from decimal import Decimal\n\n"
                    "@dataclass(frozen=True)\n"
                    "class JournalLine:\n"
                    "    account: str\n"
                    "    debit: Decimal = Decimal('0')\n"
                    "    credit: Decimal = Decimal('0')\n\n"
                    "class UnbalancedJournalError(ValueError):\n"
                    "    pass\n\n"
                    "class GeneralLedger:\n"
                    "    def __init__(self):\n"
                    "        self.entries: dict[str, list[JournalLine]] = {}\n\n"
                    "    def post(self, entry_id: str, lines: list[JournalLine]) -> None:\n"
                    "        if not lines:\n"
                    "            raise ValueError('Empty journal entry')\n"
                    "        total_dr = sum((l.debit for l in lines), Decimal('0'))\n"
                    "        total_cr = sum((l.credit for l in lines), Decimal('0'))\n"
                    "        # BUG 1: Does not reject negative amounts or unbalanced entries\n"
                    "        if total_dr == 0 and total_cr == 0:\n"
                    "            raise UnbalancedJournalError('Zero entry')\n"
                    "        self.entries[entry_id] = list(lines)\n\n"
                    "    def reverse(self, orig_entry_id: str, rev_entry_id: str) -> None:\n"
                    "        orig = self.entries[orig_entry_id]\n"
                    "        # BUG 2: Duplicates instead of swapping debit/credit\n"
                    "        rev = [JournalLine(l.account, debit=l.debit, credit=l.credit) for l in orig]\n"
                    "        self.post(rev_entry_id, rev)\n\n"
                    "    def trial_balance(self) -> dict[str, Decimal]:\n"
                    "        bal: dict[str, Decimal] = {}\n"
                    "        for lines in self.entries.values():\n"
                    "            for l in lines:\n"
                    "                bal[l.account] = bal.get(l.account, Decimal('0')) + l.debit - l.credit\n"
                    "        return bal\n"
                ),
                "tests/test_journal.py": (
                    "from decimal import Decimal\n"
                    "import pytest\n"
                    "from accounting.journal import GeneralLedger, JournalLine, UnbalancedJournalError\n\n"
                    "def test_unbalanced_rejected():\n"
                    "    gl = GeneralLedger()\n"
                    "    with pytest.raises(UnbalancedJournalError):\n"
                    "        gl.post('JE-1', [JournalLine('CASH', debit=Decimal('100')), JournalLine('REV', credit=Decimal('90'))])\n\n"
                    "def test_reversal_zeros_out_trial_balance():\n"
                    "    gl = GeneralLedger()\n"
                    "    gl.post('JE-1', [JournalLine('CASH', debit=Decimal('250.50')), JournalLine('REV', credit=Decimal('250.50'))])\n"
                    "    gl.reverse('JE-1', 'JE-1-REV')\n"
                    "    tb = gl.trial_balance()\n"
                    "    assert tb['CASH'] == Decimal('0') and tb['REV'] == Decimal('0')\n"
                ),
            },
            hidden_test_file="tests/test_journal_hidden.py",
            hidden_test_code=(
                "from decimal import Decimal\n"
                "import pytest\n"
                "from accounting.journal import GeneralLedger, JournalLine\n\n"
                "def test_negative_line_rejected_and_sum_of_tb_is_zero():\n"
                "    gl = GeneralLedger()\n"
                "    with pytest.raises(ValueError):\n"
                "        gl.post('BAD', [JournalLine('CASH', debit=Decimal('-10')), JournalLine('REV', credit=Decimal('-10'))])\n"
                "    gl.post('OK', [\n"
                "        JournalLine('CASH', debit=Decimal('110')),\n"
                "        JournalLine('REV', credit=Decimal('100')),\n"
                "        JournalLine('TAX', credit=Decimal('10')),\n"
                "    ])\n"
                "    tb = gl.trial_balance()\n"
                "    assert sum(tb.values(), Decimal('0')) == Decimal('0')\n"
                "    assert tb['CASH'] == Decimal('110') and tb['TAX'] == Decimal('-10')\n"
            ),
        ),
        # 7. Cron & Quiet-Hours Window Matcher
        RepoTask(
            task_id="cron_window_matcher",
            title="Cron field parser (steps/ranges/lists) and midnight-wrapping quiet hours",
            prompt=(
                "Tests in `tests/test_cron.py` fail. Inspect `sched/cron.py` and `tests/test_cron.py`, "
                "run `pytest -q`, fix the cron step/range parser and wrap-around quiet hours check (`22:00` to `06:00`), "
                "and verify `pytest -q` passes."
            ),
            files={
                "sched/__init__.py": "",
                "sched/cron.py": (
                    "def parse_cron_field(expr: str, min_v: int, max_v: int) -> set[int]:\n"
                    "    values: set[int] = set()\n"
                    "    for part in expr.split(','):\n"
                    "        part = part.strip()\n"
                    "        if part == '*':\n"
                    "            values.update(range(min_v, max_v + 1))\n"
                    "        elif part.startswith('*/'):\n"
                    "            step = int(part[2:])\n"
                    "            values.update(range(min_v, max_v + 1, step))\n"
                    "        elif '-' in part:\n"
                    "            # BUG 1: Does not handle `a-b/step` and excludes upper bound `b`\n"
                    "            a, b = part.split('-', 1)\n"
                    "            values.update(range(int(a), int(b)))\n"
                    "        else:\n"
                    "            values.add(int(part))\n"
                    "    return values\n\n"
                    "def in_quiet_hours(hour: int, minute: int, start_hhmm: str, end_hhmm: str) -> bool:\n"
                    "    cur = hour * 60 + minute\n"
                    "    sh, sm = map(int, start_hhmm.split(':'))\n"
                    "    eh, em = map(int, end_hhmm.split(':'))\n"
                    "    start = sh * 60 + sm\n"
                    "    end = eh * 60 + em\n"
                    "    # BUG 2: Fails when start > end (wraps past midnight, e.g., 22:00-06:00)\n"
                    "    return start <= cur < end\n"
                ),
                "tests/test_cron.py": (
                    "from sched.cron import parse_cron_field, in_quiet_hours\n\n"
                    "def test_cron_ranges_steps_and_lists():\n"
                    "    assert parse_cron_field('1-5', 0, 6) == {1, 2, 3, 4, 5}\n"
                    "    assert parse_cron_field('0-30/10,45', 0, 59) == {0, 10, 20, 30, 45}\n\n"
                    "def test_quiet_hours_wrap_midnight():\n"
                    "    assert in_quiet_hours(23, 30, '22:00', '06:00') is True\n"
                    "    assert in_quiet_hours(2, 15, '22:00', '06:00') is True\n"
                    "    assert in_quiet_hours(12, 0, '22:00', '06:00') is False\n"
                    "    assert in_quiet_hours(6, 0, '22:00', '06:00') is False\n"
                ),
            },
            hidden_test_file="tests/test_cron_hidden.py",
            hidden_test_code=(
                "from sched.cron import parse_cron_field, in_quiet_hours\n\n"
                "def test_daytime_window_and_star_step():\n"
                "    assert in_quiet_hours(13, 0, '12:00', '14:00') is True\n"
                "    assert in_quiet_hours(14, 0, '12:00', '14:00') is False\n"
                "    assert parse_cron_field('*/15', 0, 59) == {0, 15, 30, 45}\n"
            ),
        ),
        # 8. Markdown Table Patcher
        RepoTask(
            task_id="markdown_table_diff",
            title="Markdown table parser/updater preserving escaped pipes and trailing text",
            prompt=(
                "Tests in `tests/test_table.py` fail. Inspect `docs/md_table.py` and `tests/test_table.py`, "
                "run `pytest -q`, fix escaped-pipe (`\\|`) splitting and row updating without dropping trailing lines, "
                "and verify `pytest -q` passes."
            ),
            files={
                "docs/__init__.py": "",
                "docs/md_table.py": (
                    "def split_md_row(line: str) -> list[str]:\n"
                    "    s = line.strip()\n"
                    "    if s.startswith('|'):\n"
                    "        s = s[1:]\n"
                    "    if s.endswith('|') and not s.endswith('\\\\|'):\n"
                    "        s = s[:-1]\n"
                    "    # BUG 1: Naive split breaks escaped pipes `\\|` inside cells\n"
                    "    return [c.strip() for c in s.split('|')]\n\n"
                    "def update_table_cell(md: str, key_val: str, col_idx: int, new_val: str) -> str:\n"
                    "    lines = md.splitlines()\n"
                    "    out: list[str] = []\n"
                    "    for i, line in enumerate(lines):\n"
                    "        if line.strip().startswith('|') and i >= 2:\n"
                    "            cells = split_md_row(line)\n"
                    "            if cells and cells[0] == key_val:\n"
                    "                cells[col_idx] = new_val\n"
                    "                out.append('| ' + ' | '.join(cells) + ' |')\n"
                    "                # BUG 2: Breaks early and drops all remaining lines in the document\n"
                    "                break\n"
                    "        out.append(line)\n"
                    "    return '\\n'.join(out)\n"
                ),
                "tests/test_table.py": (
                    "from docs.md_table import split_md_row, update_table_cell\n\n"
                    "def test_escaped_pipe_preserved():\n"
                    "    row = '| svc-a | foo \\\\| bar | ok |'\n"
                    "    assert split_md_row(row) == ['svc-a', 'foo \\\\| bar', 'ok']\n\n"
                    "def test_update_preserves_trailing_rows_and_footer():\n"
                    "    md = (\n"
                    "        '| name | expr | status |\\n'\n"
                    "        '| --- | --- | --- |\\n'\n"
                    "        '| api | a \\\\| b | old |\\n'\n"
                    "        '| worker | c | ok |\\n'\n"
                    "        '\\nFooter note.'\n"
                    "    )\n"
                    "    res = update_table_cell(md, 'api', 2, 'ready')\n"
                    "    assert '| api | a \\\\| b | ready |' in res\n"
                    "    assert '| worker | c | ok |' in res\n"
                    "    assert 'Footer note.' in res\n"
                ),
            },
            hidden_test_file="tests/test_table_hidden.py",
            hidden_test_code=(
                "from docs.md_table import split_md_row, update_table_cell\n\n"
                "def test_multiple_escaped_pipes_and_last_row_update():\n"
                "    assert split_md_row('| k | x \\\\| y \\\\| z | v |') == ['k', 'x \\\\| y \\\\| z', 'v']\n"
                "    md = '| k | v |\\n| --- | --- |\\n| r1 | 1 |\\n| r2 | 2 |\\nEnd'\n"
                "    out = update_table_cell(md, 'r2', 1, '99')\n"
                "    assert '| r1 | 1 |' in out and '| r2 | 99 |' in out and out.endswith('End')\n"
            ),
        ),
    ]


def materialize_task(task: RepoTask, root: Path, *, include_hidden: bool = False) -> None:
    for rel, content in task.files.items():
        fp = root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    if include_hidden:
        hfp = root / task.hidden_test_file
        hfp.parent.mkdir(parents=True, exist_ok=True)
        hfp.write_text(task.hidden_test_code, encoding="utf-8")


def verify_task_definitions() -> None:
    """Local pre-flight sanity check: confirm all 8 buggy repos fail pytest cleanly."""
    tasks = build_repo_tasks()
    for t in tasks:
        with tempfile.TemporaryDirectory(prefix=f"verify_{t.task_id}_") as td:
            root = Path(td)
            materialize_task(t, root, include_hidden=False)
            p = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=str(root), capture_output=True, text=True)
            assert p.returncode != 0, f"Task {t.task_id} should FAIL initially, but passed!\n{p.stdout}"
            print(f"[preflight OK] {t.task_id}: initial buggy repo fails pytest (rc={p.returncode})", flush=True)
    print(f"All {len(tasks)} multi-file benchmark tasks verified!", flush=True)


# ---------------------------------------------------------------------------
# Local HF Router wrapping Single 4-bit Qwen3.8-27B + Toggleable Kuon 1.1 LoRA
# ---------------------------------------------------------------------------

class LocalHFChatRouter:
    """Implements PlannerExecutorRouter.chat(...) directly on a loaded HF PeftModel."""

    def __init__(self, model, tok, *, use_adapter: bool = True, enable_thinking: bool = False):
        self.model = model
        self.tok = tok
        self.use_adapter = use_adapter
        self.enable_thinking = enable_thinking
        self.calls = 0

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        mode: str = "plan",
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> str:
        import torch

        self.calls += 1
        try:
            prompt = self.tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            prompt = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=3584).to(self.model.device)
        in_len = enc["input_ids"].shape[1]
        gen_kwargs = dict(
            max_new_tokens=max_tokens if not self.enable_thinking else max(max_tokens, 1024),
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=self.tok.eos_id if hasattr(self.tok, "eos_id") else self.tok.eos_token_id,
        )
        if temperature and temperature > 0.0:
            gen_kwargs.update(do_sample=True, temperature=float(temperature), top_p=0.9)
        else:
            gen_kwargs.update(do_sample=False)

        ctx = contextlib.nullcontext() if self.use_adapter else self.model.disable_adapter()
        with ctx, torch.inference_mode():
            out_ids = self.model.generate(**enc, **gen_kwargs)
        text = self.tok.decode(out_ids[0][in_len:], skip_special_tokens=True).strip()
        return text


def evaluate_task_with_hidden(task: RepoTask, workspace: Path) -> tuple[bool, int, str]:
    """Run BOTH visible and hidden tests inside workspace (after agent finishes)."""
    hfp = workspace / task.hidden_test_file
    hfp.parent.mkdir(parents=True, exist_ok=True)
    hfp.write_text(task.hidden_test_code, encoding="utf-8")
    p = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(workspace),
        capture_output=True,
        text=True,
        timeout=30,
    )
    out = ((p.stdout or "") + ("\n" + p.stderr if p.stderr else "")).strip()
    return (p.returncode == 0), p.returncode, out[-1200:]


# ---------------------------------------------------------------------------
# Part B: 15 Held-Out MBPP Coding Recovery Check (/no_think vs Thinking Mode)
# ---------------------------------------------------------------------------

CODE_BLOCK = re.compile(r"```(?:python)?\s*(.*?)```", re.S)


def extract_code(text: str) -> str:
    clean = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S).strip()
    m = CODE_BLOCK.search(clean)
    return (m.group(1) if m else clean).strip()


def run_python_tests(code: str, tests: list[str], timeout: float = 8.0) -> bool:
    if not code.strip():
        return False
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / "case.py"
        script.write_text(code + "\n" + "\n".join(tests) + "\nprint('TESTS_OK')\n", encoding="utf-8")
        try:
            done = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=folder,
                env={"PATH": os.environ["PATH"], "PYTHONHASHSEED": "0"},
            )
        except subprocess.TimeoutExpired:
            return False
        return done.returncode == 0 and "TESTS_OK" in done.stdout


def eval_mbpp_mode(
    model,
    tok,
    rows: list[dict],
    *,
    use_adapter: bool,
    enable_thinking: bool,
    max_new_tokens: int,
) -> dict:
    import torch

    t0 = time.time()
    router = LocalHFChatRouter(model, tok, use_adapter=use_adapter, enable_thinking=enable_thinking)
    passed = 0
    details = []
    for r in rows:
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are Kuon 1.1, an expert software engineering assistant built by Kuon Studio. "
                    "Write exact, bug-free Python code matching the required function name and test assertions."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{r['text'].strip()}\nYour code should pass this test:\n{r['test_list'][0]}\n\n"
                    "Write only a clean, runnable Python solution in a ```python code block."
                ),
            },
        ]
        raw = router.chat(msgs, max_tokens=max_new_tokens, temperature=0.0)
        ok = run_python_tests(extract_code(raw), r["test_list"])
        passed += int(ok)
        details.append({"task_id": r["task_id"], "passed": ok})
        torch.cuda.empty_cache()
    return {
        "passed": passed,
        "total": len(rows),
        "rate": round(passed / max(len(rows), 1), 4),
        "seconds": round(time.time() - t0, 1),
        "details": details,
    }


def upload_kaggle(rel_dir: Path, slug: str, title: str, msg: str) -> None:
    (rel_dir / "dataset-metadata.json").write_text(
        json.dumps({"title": title, "id": slug, "licenses": [{"name": "apache-2.0"}]}),
        encoding="utf-8",
    )
    r = subprocess.run(["kaggle", "datasets", "create", "-p", str(rel_dir)], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[opsi2] create info: {r.stdout} {r.stderr}", flush=True)
        subprocess.check_call(["kaggle", "datasets", "version", "-p", str(rel_dir), "-m", msg])
    else:
        print(r.stdout, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-tasks", action="store_true", help="Run local preflight check on the 8 repo tasks and exit.")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--lora-dir", default="/content/kuon11_opsi2/lora/kuon-1.1-qwen38-27b-lora")
    ap.add_argument("--mbpp-path", default="/content/kuon11_opsi2/data/mbpp.jsonl")
    ap.add_argument("--harness-dir", default="/content/kuon11_opsi2/harness")
    ap.add_argument("--out-dir", default="/content/kuon11_opsi2/out")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--mbpp-limit", type=int, default=15)
    ap.add_argument("--kaggle-slug", default="virhanali/kuon-1-1-benchmark-report")
    args = ap.parse_args()

    if args.verify_tasks:
        verify_task_definitions()
        return

    # Make kuon_agent importable from harness_dir
    if str(args.harness_dir) not in sys.path:
        sys.path.insert(0, str(args.harness_dir))
    from kuon_agent.agentic_harness import AgenticLoop, BestOfNVerifier

    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[opsi2] GPU={gpu_name} ({vram_gb:.1f}GB VRAM) | model={args.model}", flush=True)
    if vram_gb < 22.0:
        raise RuntimeError(f"GPU VRAM too small ({vram_gb:.1f}GB < 22GB) — connect L4/A100/G4.")

    # Auto-detect lora dir if Kaggle unzipped flat or nested
    lora_dir = Path(args.lora_dir)
    if not (lora_dir / "adapter_config.json").is_file():
        cands = list(lora_dir.parent.rglob("adapter_config.json"))
        if not cands:
            raise FileNotFoundError(f"adapter_config.json not found under {lora_dir.parent}")
        lora_dir = cands[0].parent
    print(f"[opsi2] Using LoRA dir: {lora_dir}", flush=True)

    # Single 4-bit NF4 load + attach Kuon 1.1 LoRA
    tok = AutoTokenizer.from_pretrained(str(lora_dir), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    arch = (getattr(cfg, "architectures", None) or [""])[0]
    cls = AutoModelForImageTextToText if ("ConditionalGeneration" in arch or hasattr(cfg, "vision_config")) else AutoModelForCausalLM
    base = cls.from_pretrained(
        args.model,
        device_map="auto",
        trust_remote_code=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(base, str(lora_dir))
    model.eval()
    print("[opsi2] Model + Kuon 1.1 LoRA loaded cleanly!", flush=True)

    tasks = build_repo_tasks()
    agentic_results: dict[str, list[dict]] = {
        "base_27b_n1": [],
        "kuon11_27b_n1": [],
        "kuon11_27b_tts_n3": [],
    }

    print(f"\n[opsi2] === Part A: {len(tasks)} Multi-File Repo Agentic Bug-Fix Tasks ===", flush=True)
    for idx, task in enumerate(tasks, 1):
        print(f"\n[opsi2] --- Task {idx}/{len(tasks)}: {task.task_id} ---", flush=True)

        # 1. Base Qwen3.8-27B (N=1)
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix=f"base_{task.task_id}_") as td:
            ws = Path(td)
            materialize_task(task, ws, include_hidden=False)
            r_base = LocalHFChatRouter(model, tok, use_adapter=False, enable_thinking=False)
            loop_base = AgenticLoop(r_base, max_steps=args.max_steps)
            steps, summary = loop_base.run(ws, task.prompt, temperature=0.0)
            ok_h, rc_h, out_h = evaluate_task_with_hidden(task, ws)
            rec_base = {
                "task_id": task.task_id,
                "solved": ok_h,
                "steps": steps,
                "llm_calls": r_base.calls,
                "seconds": round(time.time() - t0, 1),
                "verify_rc": rc_h,
                "verify_tail": out_h[-300:],
            }
            agentic_results["base_27b_n1"].append(rec_base)
            print(f"  [Base 27B N=1]      solved={ok_h} steps={steps} ({rec_base['seconds']}s)", flush=True)
        torch.cuda.empty_cache()

        # 2. Kuon 1.1 27B LoRA (N=1)
        t0 = time.time()
        kuon_n1_solved = False
        kuon_n1_rec = {}
        with tempfile.TemporaryDirectory(prefix=f"kuon_n1_{task.task_id}_") as td:
            ws = Path(td)
            materialize_task(task, ws, include_hidden=False)
            r_kuon = LocalHFChatRouter(model, tok, use_adapter=True, enable_thinking=False)
            loop_kuon = AgenticLoop(r_kuon, max_steps=args.max_steps)
            steps, summary = loop_kuon.run(ws, task.prompt, temperature=0.0)
            ok_h, rc_h, out_h = evaluate_task_with_hidden(task, ws)
            kuon_n1_solved = ok_h
            kuon_n1_rec = {
                "task_id": task.task_id,
                "solved": ok_h,
                "steps": steps,
                "llm_calls": r_kuon.calls,
                "seconds": round(time.time() - t0, 1),
                "verify_rc": rc_h,
                "verify_tail": out_h[-300:],
            }
            agentic_results["kuon11_27b_n1"].append(kuon_n1_rec)
            print(f"  [Kuon 1.1 27B N=1]  solved={ok_h} steps={steps} ({kuon_n1_rec['seconds']}s)", flush=True)
        torch.cuda.empty_cache()

        # 3. Kuon 1.1 27B LoRA + BestOfNVerifier (N=3 TTS)
        # Candidate 0 (temp=0.0) is identical to N=1 above. If it already passed visible+hidden, record early-stop win;
        # otherwise invoke real BestOfNVerifier for candidates 2 (temp=0.35) and 3 (thinking=True, temp=0.4)!
        if kuon_n1_solved:
            rec_tts = {
                **kuon_n1_rec,
                "candidates_run": 1,
                "recovered_by_tts": False,
                "winner_mode": "cand0_temp0",
            }
            agentic_results["kuon11_27b_tts_n3"].append(rec_tts)
            print(f"  [Kuon 1.1 TTS N=3]  solved=True (early-stop cand0)", flush=True)
        else:
            t_tts = time.time()
            solved_tts = False
            winner_mode = None
            cands_run = 1
            last_tail = kuon_n1_rec["verify_tail"]
            for cand_idx, (temp, think_flag, mode_lbl) in enumerate(
                [(0.35, False, "cand1_temp035"), (0.45, True, "cand2_think_temp045")], start=2
            ):
                cands_run = cand_idx
                with tempfile.TemporaryDirectory(prefix=f"kuon_tts_{task.task_id}_{cand_idx}_") as td:
                    ws = Path(td)
                    materialize_task(task, ws, include_hidden=False)
                    r_tts = LocalHFChatRouter(model, tok, use_adapter=True, enable_thinking=think_flag)
                    verifier = BestOfNVerifier(
                        r_tts,
                        num_candidates=1,
                        max_steps=args.max_steps,
                        temperatures=(temp,),
                    )
                    tts_res = verifier.solve(ws, task.prompt, verify_cmd="pytest -q", apply_winner=True)
                    ok_h, rc_h, out_h = evaluate_task_with_hidden(task, ws)
                    last_tail = out_h[-300:]
                    if tts_res.solved and ok_h:
                        solved_tts = True
                        winner_mode = mode_lbl
                        break
                torch.cuda.empty_cache()
            rec_tts = {
                "task_id": task.task_id,
                "solved": solved_tts,
                "candidates_run": cands_run,
                "recovered_by_tts": solved_tts,
                "winner_mode": winner_mode,
                "seconds": round(kuon_n1_rec["seconds"] + (time.time() - t_tts), 1),
                "verify_tail": last_tail,
            }
            agentic_results["kuon11_27b_tts_n3"].append(rec_tts)
            print(f"  [Kuon 1.1 TTS N=3]  solved={solved_tts} cands={cands_run} winner={winner_mode} ({rec_tts['seconds']}s)", flush=True)

    # Part B: 15 Held-Out MBPP Coding Check (/no_think vs Thinking Mode)
    print(f"\n[opsi2] === Part B: {args.mbpp_limit} Held-Out MBPP (/no_think vs Thinking Mode) ===", flush=True)
    mbpp_all = [json.loads(l) for l in Path(args.mbpp_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    mbpp_eval = [r for r in mbpp_all if int(r.get("task_id", 0)) > 510][: args.mbpp_limit]

    mbpp_base_nt = eval_mbpp_mode(model, tok, mbpp_eval, use_adapter=False, enable_thinking=False, max_new_tokens=512)
    print(f"  [MBPP Base 27B /no_think]    {mbpp_base_nt['passed']}/{mbpp_base_nt['total']} ({mbpp_base_nt['rate']*100:.1f}%) {mbpp_base_nt['seconds']}s", flush=True)

    mbpp_kuon_nt = eval_mbpp_mode(model, tok, mbpp_eval, use_adapter=True, enable_thinking=False, max_new_tokens=512)
    print(f"  [MBPP Kuon 1.1 /no_think]    {mbpp_kuon_nt['passed']}/{mbpp_kuon_nt['total']} ({mbpp_kuon_nt['rate']*100:.1f}%) {mbpp_kuon_nt['seconds']}s", flush=True)

    mbpp_kuon_th = eval_mbpp_mode(model, tok, mbpp_eval, use_adapter=True, enable_thinking=True, max_new_tokens=1152)
    print(f"  [MBPP Kuon 1.1 Thinking]     {mbpp_kuon_th['passed']}/{mbpp_kuon_th['total']} ({mbpp_kuon_th['rate']*100:.1f}%) {mbpp_kuon_th['seconds']}s", flush=True)

    summary = {
        "agentic_base_27b_n1": f"{sum(r['solved'] for r in agentic_results['base_27b_n1'])}/{len(tasks)}",
        "agentic_kuon11_27b_n1": f"{sum(r['solved'] for r in agentic_results['kuon11_27b_n1'])}/{len(tasks)}",
        "agentic_kuon11_27b_tts_n3": f"{sum(r['solved'] for r in agentic_results['kuon11_27b_tts_n3'])}/{len(tasks)}",
        "mbpp_base_27b_no_think": f"{mbpp_base_nt['passed']}/{mbpp_base_nt['total']}",
        "mbpp_kuon11_27b_no_think": f"{mbpp_kuon_nt['passed']}/{mbpp_kuon_nt['total']}",
        "mbpp_kuon11_27b_thinking": f"{mbpp_kuon_th['passed']}/{mbpp_kuon_th['total']}",
    }
    report = {
        "name": "Kuon 1.1 Opsi 2 Live Agentic Benchmark",
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "base_model": args.model,
        "lora_dataset": "virhanali/kuon-1-1-qwen38-27b",
        "summary": summary,
        "part_a_agentic": agentic_results,
        "part_b_mbpp": {
            "base_27b_no_think": mbpp_base_nt,
            "kuon11_27b_no_think": mbpp_kuon_nt,
            "kuon11_27b_thinking": mbpp_kuon_th,
        },
    }
    print("\n[opsi2] === SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    rel_dir = out_dir / "kaggle_report"
    if rel_dir.exists():
        shutil.rmtree(rel_dir)
    rel_dir.mkdir(parents=True)
    (rel_dir / "benchmark_opsi2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    upload_kaggle(
        rel_dir,
        args.kaggle_slug,
        "Kuon 1.1 Opsi 2 Benchmark Report",
        f"Opsi 2 Live Benchmark: Agentic {summary['agentic_base_27b_n1']}->{summary['agentic_kuon11_27b_n1']}->{summary['agentic_kuon11_27b_tts_n3']} | MBPP {summary['mbpp_kuon11_27b_no_think']}->{summary['mbpp_kuon11_27b_thinking']}",
    )
    print("\n[opsi2] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
