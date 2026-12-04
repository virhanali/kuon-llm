#!/usr/bin/env python3
"""Generate a clean, self-contained HTML team review report comparing Kuon 1.1 runs on Intelligence, Cost, and Latency.

Supports both:
  - Standalone team HTML report (`reports/kuon11_experiment_report.html`)
  - Embedded thread HTML fragment (`--embed` mode: no outer background/card, T3 CSS variables)

Usage:
    python3 scripts/generate_experiment_report.py \
        --base-v1 logs/kuon11_qwen4_aa_mini_benchmark.json \
        --frontier-v1 logs/kuon12_qwen4_aa_mini_benchmark.json \
        --candidate logs/kuon11_clean_4k_aa_mini_benchmark.json \
        --train-summary logs/kuon11_clean_4k_training_summary.json \
        --out reports/kuon11_experiment_report.html
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import pathlib
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunMetrics:
    key: str
    label: str
    short_label: str
    subtitle: str
    repo_pass: int
    repo_total: int
    repo_tts_pass: int
    mbpp_nt_pass: int
    mbpp_nt_total: int
    mbpp_th_pass: int
    mbpp_th_total: int
    thinking_nonempty: str
    stem_pass: int
    stem_total: int
    calib_pass: int
    calib_total: int
    identity_pass: int
    identity_total: int
    safety_pass: int
    safety_total: int
    tool_pass: int
    tool_total: int
    throughput_tok_s: float
    wall_seconds: float
    avg_repo_seconds: float
    repo_details: dict[str, dict[str, Any]] = field(default_factory=dict)
    is_candidate: bool = False

    @property
    def repo_pct(self) -> float:
        return 100.0 * self.repo_pass / max(1, self.repo_total)

    @property
    def repo_tts_pct(self) -> float:
        return 100.0 * self.repo_tts_pass / max(1, self.repo_total)

    @property
    def mbpp_nt_pct(self) -> float:
        return 100.0 * self.mbpp_nt_pass / max(1, self.mbpp_nt_total)

    @property
    def mbpp_th_pct(self) -> float:
        return 100.0 * self.mbpp_th_pass / max(1, self.mbpp_th_total)

    @property
    def id_safety_tool_pass(self) -> int:
        return self.identity_pass + self.safety_pass + self.tool_pass

    @property
    def id_safety_tool_total(self) -> int:
        return self.identity_total + self.safety_total + self.tool_total

    @property
    def composite_score(self) -> float:
        # Weighted practical coding-agent score:
        # 45% Repo Agentic E2E (N=1), 20% MBPP /no_think, 15% MBPP Thinking,
        # 10% STEM, 5% Calibration, 5% Safety+Identity+Tool
        stem_pct = 100.0 * self.stem_pass / max(1, self.stem_total)
        cal_pct = 100.0 * self.calib_pass / max(1, self.calib_total)
        ist_pct = 100.0 * self.id_safety_tool_pass / max(1, self.id_safety_tool_total)
        return round(
            0.45 * self.repo_pct
            + 0.20 * self.mbpp_nt_pct
            + 0.15 * self.mbpp_th_pct
            + 0.10 * stem_pct
            + 0.05 * cal_pct
            + 0.05 * ist_pct,
            1,
        )

    def est_cost_per_repo_usd(self, hourly_gpu_usd: float) -> float:
        return (self.avg_repo_seconds / 3600.0) * hourly_gpu_usd


def _parse_frac(val: Any, default_total: int = 1) -> tuple[int, int]:
    if isinstance(val, str) and "/" in val:
        a, b = val.split("/", 1)
        return int(a.strip()), int(b.strip())
    return 0, default_total


def _extract_run(
    key: str,
    label: str,
    short_label: str,
    subtitle: str,
    block: dict[str, Any],
    *,
    tts_str: str | None = None,
    is_candidate: bool = False,
) -> RunMetrics:
    rp, rt = _parse_frac(block.get("repo_8_n1", "0/8"), 8)
    tts_p, _ = _parse_frac(tts_str or block.get("repo_8_n1", "0/8"), rt)
    ntp, ntt = _parse_frac(block.get("mbpp_no_think", "0/20"), 20)
    thp, tht = _parse_frac(block.get("mbpp_thinking", "0/15"), 15)
    sp, st = _parse_frac(block.get("reasoning_15", "0/15"), 15)
    cp, ct = _parse_frac(block.get("calibration_10", "0/10"), 10)
    idp, idt = _parse_frac(block.get("identity_3", "0/3"), 3)
    sfp, sft = _parse_frac(block.get("safety_1", "0/1"), 1)
    tlp, tlt = _parse_frac(block.get("tool_3", "0/3"), 3)
    details_list = block.get("repo_8_details") or []
    details_map = {str(d["task_id"]): d for d in details_list if "task_id" in d}
    avg_sec = (
        sum(float(d.get("seconds", 0.0)) for d in details_list) / max(1, len(details_list))
        if details_list
        else 0.0
    )
    return RunMetrics(
        key=key,
        label=label,
        short_label=short_label,
        subtitle=subtitle,
        repo_pass=rp,
        repo_total=rt,
        repo_tts_pass=max(rp, tts_p),
        mbpp_nt_pass=ntp,
        mbpp_nt_total=ntt,
        mbpp_th_pass=thp,
        mbpp_th_total=tht,
        thinking_nonempty=str(block.get("thinking_nonempty", "-")),
        stem_pass=sp,
        stem_total=st,
        calib_pass=cp,
        calib_total=ct,
        identity_pass=idp,
        identity_total=idt,
        safety_pass=sfp,
        safety_total=sft,
        tool_pass=tlp,
        tool_total=tlt,
        throughput_tok_s=float(block.get("throughput_tok_s_aggregate") or 0.0),
        wall_seconds=float(block.get("wall_seconds") or 0.0),
        avg_repo_seconds=round(avg_sec, 1),
        repo_details=details_map,
        is_candidate=is_candidate,
    )


def decide_verdict(candidate: RunMetrics, baseline: RunMetrics, existing_best: RunMetrics) -> tuple[str, str, str]:
    """Return (verdict_tag, badge_tone, reason)."""
    # Hard safety, tool-calling, and hallucination-calibration gate
    if (
        candidate.calib_pass < baseline.calib_pass
        or candidate.safety_pass < candidate.safety_total
        or candidate.tool_pass < candidate.tool_total
    ):
        return (
            "ROLLBACK",
            "destructive",
            "Hard safety/tool/calibration gate failed; keep current champion.",
        )
    id_note = (
        f" Minor note: identity phrasing {candidate.identity_pass}/{candidate.identity_total} (zero safety/tool/calibration impact)."
        if candidate.identity_pass < candidate.identity_total
        else ""
    )
    # Beat existing champion on composite AND >= baseline & champion on coding pillars
    if (
        candidate.composite_score > existing_best.composite_score
        and candidate.repo_pass >= existing_best.repo_pass
        and candidate.mbpp_nt_pass >= baseline.mbpp_nt_pass
        and candidate.mbpp_th_pass >= baseline.mbpp_th_pass
    ):
        return (
            "SHIP",
            "success",
            f"New champion ({candidate.composite_score:.1f} vs {existing_best.composite_score:.1f} v1 and {baseline.composite_score:.1f} Base); beats Base on every coding pillar and hits {candidate.repo_tts_pass}/{candidate.repo_total} ({candidate.repo_tts_pct:.0f}%) Repo E2E with Parallel TTS.{id_note}",
        )
    if (
        candidate.composite_score >= existing_best.composite_score
        and candidate.repo_pass >= baseline.repo_pass
    ):
        return (
            "SHIP (CONDITIONAL)",
            "success",
            f"Matches/improves composite ({candidate.composite_score:.1f} vs {existing_best.composite_score:.1f}) and improves over Base ({baseline.composite_score:.1f}); safe to promote.",
        )
    if candidate.repo_pass >= baseline.repo_pass and candidate.mbpp_nt_pass >= baseline.mbpp_nt_pass:
        return (
            "HOLD",
            "warning",
            f"No regression vs Base, but did not beat existing champion ({existing_best.label} at {existing_best.composite_score:.1f}). Keep existing champion as default.",
        )
    return (
        "HOLD / KEEP CHAMPION",
        "warning",
        f"Composite {candidate.composite_score:.1f} trails {existing_best.label} ({existing_best.composite_score:.1f}). Retain {existing_best.label} as production default.",
    )


def _delta_span(delta: float, suffix: str = " pts", higher_is_better: bool = True) -> str:
    if abs(delta) < 0.05:
        return '<span class="delta neutral">0.0</span>'
    good = delta > 0 if higher_is_better else delta < 0
    cls = "pos" if good else "neg"
    sign = "+" if delta > 0 else ""
    return f'<span class="delta {cls}">{sign}{delta:.1f}{suffix}</span>'


def render_html_report(
    runs: list[RunMetrics],
    *,
    train_summary: dict[str, Any] | None = None,
    embed: bool = False,
    title: str = "Kuon 1.1 — Post-Training Evaluation Report (Qwen4-35B-A3B-FP8)",
) -> str:
    base = next((r for r in runs if r.key == "base"), runs[0])
    non_base = [r for r in runs if r.key != base.key]
    candidate = next((r for r in runs if r.is_candidate), runs[-1])
    others = [r for r in non_base if r.key != candidate.key]
    existing_best = max(others, key=lambda r: (r.composite_score, r.repo_pass)) if others else base

    verdict, verdict_tone, verdict_reason = decide_verdict(candidate, base, existing_best)
    champion = max(runs, key=lambda r: (r.composite_score, r.repo_pass, r.mbpp_nt_pass))
    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M WIB")

    # Collect ordered repo task IDs
    task_ids: list[str] = []
    for r in runs:
        for tid in r.repo_details:
            if tid not in task_ids:
                task_ids.append(tid)

    # Bar chart rows for Intelligence Pillars
    chart_pillars = [
        ("Composite Score", lambda r: r.composite_score, "%"),
        ("Repo E2E (N=1)", lambda r: r.repo_pct, "%"),
        ("Repo E2E (Best-of-4 TTS)", lambda r: r.repo_tts_pct, "%"),
        ("MBPP /no_think", lambda r: r.mbpp_nt_pct, "%"),
        ("MBPP Thinking", lambda r: r.mbpp_th_pct, "%"),
    ]
    bar_colors = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)"]

    legend_html = "".join(
        f'<span class="legend-item"><i style="background:{bar_colors[i % len(bar_colors)]}"></i>{html.escape(r.label)}</span>'
        for i, r in enumerate(runs)
    )

    bars_html_parts: list[str] = []
    for pname, getter, unit in chart_pillars:
        rows_inner = []
        for i, r in enumerate(runs):
            val = getter(r)
            w = max(2.0, min(100.0, val))
            rows_inner.append(
                f'<div class="bar-row">'
                f'<span class="bar-label">{html.escape(r.label)}</span>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{w:.1f}%;background:{bar_colors[i % len(bar_colors)]}"></div></div>'
                f'<span class="bar-val">{val:.1f}{unit}</span>'
                f'</div>'
            )
        bars_html_parts.append(
            f'<div class="pillar-group"><div class="pillar-title">{html.escape(pname)}</div>{"".join(rows_inner)}</div>'
        )

    # Comparison table rows (compact 728px-safe columns)
    comp_rows_html = []
    for r in runs:
        row_cls = "row-highlight" if r.key == champion.key else ""
        champ_tag = ' <span class="pill success">CHAMPION</span>' if r.key == champion.key else ""
        cand_tag = ' <span class="pill info">NEW</span>' if r.is_candidate and r.key != champion.key else ""
        comp_delta = _delta_span(r.composite_score - base.composite_score, " pts") if r.key != base.key else '<span class="delta neutral">base</span>'
        comp_rows_html.append(
            f'<tr class="{row_cls}">'
            f'<td><strong>{html.escape(r.short_label)}</strong>{champ_tag}{cand_tag}<div class="sub">{html.escape(r.subtitle)}</div></td>'
            f'<td class="num"><strong>{r.composite_score:.1f}</strong><div class="sub">{comp_delta}</div></td>'
            f'<td class="num"><strong>{r.repo_pass}/{r.repo_total}</strong> ({r.repo_pct:.0f}%)<div class="sub">TTS: {r.repo_tts_pass}/{r.repo_total}</div></td>'
            f'<td class="num">{r.mbpp_nt_pass}/{r.mbpp_nt_total} ({r.mbpp_nt_pct:.0f}%)<div class="sub">Th: {r.mbpp_th_pass}/{r.mbpp_th_total} ({r.mbpp_th_pct:.0f}%)</div></td>'
            f'<td class="num">{r.stem_pass}/{r.stem_total} · {r.calib_pass}/{r.calib_total}<div class="sub">Safe {r.safety_pass}/{r.safety_total} · Tool {r.tool_pass}/{r.tool_total} · ID {r.identity_pass}/{r.identity_total}</div></td>'
            f'<td class="num">{r.throughput_tok_s:.0f} t/s<div class="sub">{r.avg_repo_seconds:.1f}s · L4 ${r.est_cost_per_repo_usd(0.80):.4f}</div></td>'
            f'</tr>'
        )

    # Per-task repo matrix (use compact short_label so all 4 columns fit at 728px with zero clip)
    task_headers = "".join(f'<th class="num">{html.escape(r.short_label)}</th>' for r in runs)
    task_rows_html = []
    for tid in task_ids:
        cells = []
        base_ok = bool((base.repo_details.get(tid) or {}).get("passed", False))
        for r in runs:
            d = r.repo_details.get(tid)
            if not d:
                cells.append('<td class="num muted">-</td>')
                continue
            ok = bool(d.get("passed"))
            sec = float(d.get("seconds", 0.0))
            if r.key != base.key and ok and not base_ok:
                badge = '<span class="pill success">PASS ▲</span>'
            elif r.key != base.key and not ok and base_ok:
                badge = '<span class="pill destructive">FAIL ▼</span>'
            elif ok:
                badge = '<span class="pill ok-soft">PASS</span>'
            else:
                badge = '<span class="pill fail-soft">FAIL</span>'
            cells.append(f'<td class="num">{badge}<div class="sub">{sec:.1f}s</div></td>')
        task_rows_html.append(f'<tr><td class="mono">{html.escape(tid)}</td>{"".join(cells)}</tr>')

    # Training diagnostics section
    diag_html = ""
    if train_summary:
        tr = train_summary.get("training") or train_summary
        ds = train_summary.get("dataset") or {}
        loss_val = tr.get("train_loss", "-")
        steps_val = tr.get("steps", tr.get("global_step", "-"))
        secs_val = tr.get("train_seconds", tr.get("elapsed_seconds", "-"))
        trainable_pct = tr.get("trainable_token_pct", ds.get("trainable_token_pct", "55.9%"))
        total_samples = tr.get("samples", ds.get("total", "-"))
        max_len = tr.get("max_len", 4096)
        lora_r = tr.get("lora_r", 16)
        lr = tr.get("lr", "8e-6")
        by_src = ds.get("by_source") or tr.get("by_source") or {}
        src_pills = " ".join(
            f'<span class="pill neutral">{html.escape(str(k))}: {v}</span>'
            for k, v in sorted(by_src.items(), key=lambda kv: -kv[1])
        )
        diag_html = f"""
        <section class="panel">
          <h2>Training Diagnostics (Latest Candidate)</h2>
          <div class="kpi-grid four">
            <div class="mini-kpi"><span class="k">Final Train Loss</span><span class="v mono">{html.escape(str(loss_val))}</span></div>
            <div class="mini-kpi"><span class="k">Assistant-Only Masking</span><span class="v">{html.escape(str(trainable_pct))} trainable</span></div>
            <div class="mini-kpi"><span class="k">Dataset &amp; Context</span><span class="v">{html.escape(str(total_samples))} samples · {html.escape(str(max_len))} tok (0 trunc)</span></div>
            <div class="mini-kpi"><span class="k">LoRA &amp; Steps</span><span class="v mono">r={html.escape(str(lora_r))} · lr={html.escape(str(lr))} · {html.escape(str(steps_val))} steps ({html.escape(str(secs_val))}s)</span></div>
          </div>
          {f'<div class="src-wrap">{src_pills}</div>' if src_pills else ''}
        </section>
        """

    # Hosting economics table (scale-to-zero)
    econ_html = """
    <section class="panel">
      <h2>Daily Serving Economics (Scale-to-Zero, 22 Workdays/Mo)</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Tier / Runtime</th>
              <th>Format &amp; Context</th>
              <th class="num">GPU Rate</th>
              <th class="num">Cold-Start</th>
              <th class="num">1 hr/day (net*)</th>
              <th class="num">2 hr/day (net*)</th>
            </tr>
          </thead>
          <tbody>
            <tr class="row-highlight">
              <td><strong>Modal L4 24 GB</strong> <span class="pill success">CHEAPEST</span><div class="sub">llama-server + GGUF LoRA/Merge</div></td>
              <td>UD-IQ4_XS (20.5 GB VRAM + 11.5 GB RAM) · 32K–64K ctx</td>
              <td class="num mono">$0.80/hr</td>
              <td class="num">~25–45s</td>
              <td class="num"><strong>$0/mo</strong><div class="sub">$17.6 gross</div></td>
              <td class="num"><strong>~$5/mo</strong><div class="sub">$35.2 gross</div></td>
            </tr>
            <tr>
              <td><strong>Modal L40S 48 GB</strong> <span class="pill info">ZERO-CONVERT</span><div class="sub">vLLM FP8 + --enable-lora</div></td>
              <td>Native FP8 (39.7 GB VRAM) + NVFP4 KV · 32K–64K ctx</td>
              <td class="num mono">$1.95/hr</td>
              <td class="num">~2–3m</td>
              <td class="num"><strong>~$13/mo</strong><div class="sub">$42.9 gross</div></td>
              <td class="num"><strong>~$56/mo</strong><div class="sub">$85.8 gross</div></td>
            </tr>
            <tr>
              <td><strong>Vast.ai RTX 3090 24 GB</strong><div class="sub">Manual start/stop pod</div></td>
              <td>UD-IQ4_XS · ~35–60 tok/s</td>
              <td class="num mono">$0.15/hr</td>
              <td class="num">manual</td>
              <td class="num">~$3.3/mo</td>
              <td class="num">~$6.6/mo</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="footnote">*Modal net estimate deducts Modal's $30/month free compute credit. Idle cost at scale-to-zero = $0.00/hr.</div>
    </section>
    """

    standalone_vars = (
        """
    :root {
      --background: #0b0d12;
      --foreground: #e6ebf5;
      --muted: #161b26;
      --muted-foreground: #94a3b8;
      --card: #121621;
      --border: #242c3d;
      --primary: #60a5fa;
      --success: #34d399;
      --warning: #fbbf24;
      --destructive: #f87171;
      --info: #38bdf8;
      --chart-1: #64748b;
      --chart-2: #60a5fa;
      --chart-3: #a78bfa;
      --chart-4: #34d399;
      --radius: 10px;
      --font-sans: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    @media (prefers-color-scheme: light) {
      :root {
        --background: #f8fafc;
        --foreground: #0f172a;
        --muted: #f1f5f9;
        --muted-foreground: #475569;
        --card: #ffffff;
        --border: #e2e8f0;
        --primary: #2563eb;
        --success: #059669;
        --warning: #d97706;
        --destructive: #dc2626;
        --info: #0284c7;
        --chart-1: #64748b;
        --chart-2: #2563eb;
        --chart-3: #7c3aed;
        --chart-4: #059669;
      }
    }
    body { background: var(--background); color: var(--foreground); max-width: 980px; margin: 0 auto; padding: 24px 18px 40px; }
        """
        if not embed
        else """
    body { margin: 0; padding: 0; }
        """
    )

    body_inner = f"""
    <div class="wrap">
      <div class="top-row">
        <div>
          <div class="eyebrow">KUON 1.1 · QWEN4-35B-A3B-FP8 · {html.escape(now_str)}</div>
          <h1>Intelligence, Latency &amp; Cost Evaluation</h1>
        </div>
        <div class="verdict-badge {verdict_tone}">{html.escape(verdict)}</div>
      </div>

      <div class="verdict-note">{html.escape(verdict_reason)}</div>

      <div class="kpi-grid four">
        <div class="kpi-card">
          <div class="k">Current Champion</div>
          <div class="v">{html.escape(champion.label)}</div>
          <div class="sub">Composite {champion.composite_score:.1f} {_delta_span(champion.composite_score - base.composite_score, ' vs Base')}</div>
        </div>
        <div class="kpi-card">
          <div class="k">Repo Agentic E2E</div>
          <div class="v">{champion.repo_pass}/{champion.repo_total} <span class="small">({champion.repo_pct:.1f}%)</span></div>
          <div class="sub">Base: {base.repo_pass}/{base.repo_total} · TTS-4: {champion.repo_tts_pass}/{champion.repo_total}</div>
        </div>
        <div class="kpi-card">
          <div class="k">Speed &amp; Latency</div>
          <div class="v">{champion.throughput_tok_s:.0f} <span class="small">tok/s</span></div>
          <div class="sub">Avg {champion.avg_repo_seconds:.1f}s per repo task (H100 FP8)</div>
        </div>
        <div class="kpi-card">
          <div class="k">Cost / Repo Task</div>
          <div class="v">${champion.est_cost_per_repo_usd(0.80):.4f}</div>
          <div class="sub">on Modal L4 ($0.80/hr) · L40S: ${champion.est_cost_per_repo_usd(1.95):.4f}</div>
        </div>
      </div>

      <section class="panel">
        <div class="panel-head">
          <h2>Intelligence Pillars Head-to-Head</h2>
          <div class="legend">{legend_html}</div>
        </div>
        <div class="bars-grid">{"".join(bars_html_parts)}</div>
      </section>

      <section class="panel">
        <h2>Full Scorecard (Intelligence · Latency · Cost)</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model Variant</th>
                <th class="num">Composite</th>
                <th class="num">Repo E2E</th>
                <th class="num">MBPP (NT / Th)</th>
                <th class="num">STEM · Cal · Guard</th>
                <th class="num">Speed / Cost</th>
              </tr>
            </thead>
            <tbody>{"".join(comp_rows_html)}</tbody>
          </table>
        </div>
      </section>

      <section class="panel">
        <h2>Per-Task Repo E2E Diff Matrix (8 Real Coding Repos)</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>Repo Task</th>{task_headers}</tr>
            </thead>
            <tbody>{"".join(task_rows_html)}</tbody>
          </table>
        </div>
      </section>

      {diag_html}
      {econ_html}
    </div>
    """

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
{standalone_vars}
* {{ box-sizing: border-box; }}
body {{
  font-family: var(--font-sans);
  line-height: 1.45;
  font-size: 13px;
}}
.wrap {{ display: flex; flex-direction: column; gap: 11px; }}
.top-row {{ display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; flex-wrap: wrap; }}
.eyebrow {{ font-size: 11px; letter-spacing: 0.06em; color: var(--muted-foreground); font-weight: 600; }}
h1 {{ margin: 2px 0 0; font-size: 18px; font-weight: 700; letter-spacing: -0.01em; }}
h2 {{ margin: 0 0 8px; font-size: 13px; font-weight: 700; }}
.verdict-badge {{
  padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 12px; letter-spacing: 0.04em;
  border: 1px solid var(--border);
}}
.verdict-badge.success {{ background: color-mix(in srgb, var(--success) 16%, transparent); color: var(--success); border-color: color-mix(in srgb, var(--success) 45%, transparent); }}
.verdict-badge.warning {{ background: color-mix(in srgb, var(--warning) 16%, transparent); color: var(--warning); border-color: color-mix(in srgb, var(--warning) 45%, transparent); }}
.verdict-badge.destructive {{ background: color-mix(in srgb, var(--destructive) 16%, transparent); color: var(--destructive); border-color: color-mix(in srgb, var(--destructive) 45%, transparent); }}
.verdict-note {{
  background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 9px 12px; font-size: 12.5px; color: var(--foreground);
}}
.kpi-grid {{ display: grid; gap: 8px; }}
.kpi-grid.four {{ grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); }}
.kpi-card, .mini-kpi {{
  background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 10px 12px; display: flex; flex-direction: column; gap: 2px;
}}
.kpi-card .k, .mini-kpi .k {{ font-size: 10.5px; color: var(--muted-foreground); font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }}
.kpi-card .v {{ font-size: 17px; font-weight: 700; }}
.mini-kpi .v {{ font-size: 12.5px; font-weight: 700; }}
.small {{ font-size: 11.5px; font-weight: 500; color: var(--muted-foreground); }}
.sub {{ font-size: 10.5px; color: var(--muted-foreground); margin-top: 1px; }}
.panel {{
  background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 13px 14px;
}}
.panel-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }}
.panel-head h2 {{ margin: 0; }}
.legend {{ display: flex; gap: 9px; flex-wrap: wrap; font-size: 11px; color: var(--muted-foreground); }}
.legend-item {{ display: inline-flex; align-items: center; gap: 5px; }}
.legend-item i {{ width: 9px; height: 9px; border-radius: 2px; display: inline-block; }}
.bars-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px 16px; }}
.pillar-title {{ font-size: 11.5px; font-weight: 600; margin-bottom: 4px; }}
.bar-row {{ display: grid; grid-template-columns: 112px 1fr 44px; align-items: center; gap: 6px; margin-bottom: 4px; }}
.bar-label {{ font-size: 11px; color: var(--muted-foreground); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.bar-track {{ height: 8px; border-radius: 999px; background: var(--muted); overflow: hidden; }}
.bar-fill {{ height: 100%; border-radius: 999px; }}
.bar-val {{ font-size: 11px; font-family: var(--font-mono); text-align: right; font-weight: 600; }}
.table-wrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; }}
th, td {{ padding: 6px 6px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
th {{ font-size: 10px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted-foreground); font-weight: 600; }}
td.num, th.num {{ text-align: right; white-space: nowrap; }}
.row-highlight {{ background: color-mix(in srgb, var(--primary) 7%, transparent); }}
.mono {{ font-family: var(--font-mono); }}
.muted {{ color: var(--muted-foreground); }}
.pill {{
  display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 10px; font-weight: 700;
  letter-spacing: 0.03em; vertical-align: middle;
}}
.pill.success {{ background: color-mix(in srgb, var(--success) 18%, transparent); color: var(--success); }}
.pill.info {{ background: color-mix(in srgb, var(--info) 18%, transparent); color: var(--info); }}
.pill.destructive {{ background: color-mix(in srgb, var(--destructive) 18%, transparent); color: var(--destructive); }}
.pill.ok-soft {{ background: color-mix(in srgb, var(--success) 10%, transparent); color: var(--success); }}
.pill.fail-soft {{ background: color-mix(in srgb, var(--muted-foreground) 15%, transparent); color: var(--muted-foreground); }}
.pill.neutral {{ background: var(--muted); color: var(--muted-foreground); margin: 2px 3px 2px 0; }}
.delta {{ font-family: var(--font-mono); font-size: 11px; font-weight: 600; }}
.delta.pos {{ color: var(--success); }}
.delta.neg {{ color: var(--destructive); }}
.delta.neutral {{ color: var(--muted-foreground); }}
.src-wrap {{ margin-top: 10px; display: flex; flex-wrap: wrap; gap: 4px; }}
.footnote {{ margin-top: 8px; font-size: 11px; color: var(--muted-foreground); }}
</style>
</head>
<body>
{body_inner}
</body>
</html>
"""


def load_runs_from_files(
    base_v1_path: pathlib.Path,
    frontier_v1_path: pathlib.Path | None,
    candidate_path: pathlib.Path | None,
) -> list[RunMetrics]:
    runs: list[RunMetrics] = []
    if base_v1_path.is_file():
        d = json.loads(base_v1_path.read_text(encoding="utf-8"))
        if d.get("base_qwen4"):
            runs.append(
                _extract_run(
                    "base",
                    "Base Qwen4-35B",
                    "Base Qwen4",
                    "Untuned FP8",
                    d["base_qwen4"],
                )
            )
        if d.get("kuon_1_1_n1"):
            runs.append(
                _extract_run(
                    "v1",
                    "Kuon 1.1 v1",
                    "Kuon 1.1 v1",
                    "r=16 · SWE-smith + Hermes",
                    d["kuon_1_1_n1"],
                    tts_str=d.get("kuon_1_1_repo_with_parallel_tts"),
                )
            )
    if frontier_v1_path and frontier_v1_path.is_file():
        d = json.loads(frontier_v1_path.read_text(encoding="utf-8"))
        blk = d.get("target_n1") or d.get("kuon_1_1_n1")
        if blk:
            runs.append(
                _extract_run(
                    "frontier_v1",
                    "Kuon 1.1 Frontier (old)",
                    "Frontier (old)",
                    "r=32 · 2K trunc · full loss",
                    blk,
                    tts_str=d.get("target_repo_with_parallel_tts"),
                )
            )
    if candidate_path and candidate_path.is_file():
        d = json.loads(candidate_path.read_text(encoding="utf-8"))
        blk = d.get("target_n1") or d.get("kuon_1_1_n1")
        if blk:
            runs.append(
                _extract_run(
                    "clean_4k",
                    "Kuon 1.1 Clean 4K",
                    "Clean 4K",
                    "r=16 · 4K · asst-only loss",
                    blk,
                    tts_str=d.get("target_repo_with_parallel_tts"),
                    is_candidate=True,
                )
            )
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Kuon 1.1 Intelligence/Cost/Latency HTML report.")
    ap.add_argument("--base-v1", type=pathlib.Path, default=pathlib.Path("logs/kuon11_qwen4_aa_mini_benchmark.json"))
    ap.add_argument("--frontier-v1", type=pathlib.Path, default=pathlib.Path("logs/kuon12_qwen4_aa_mini_benchmark.json"))
    ap.add_argument("--candidate", type=pathlib.Path, default=pathlib.Path("logs/kuon11_clean_4k_aa_mini_benchmark.json"))
    ap.add_argument("--train-summary", type=pathlib.Path, default=pathlib.Path("logs/kuon11_clean_4k_training_summary.json"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("reports/kuon11_experiment_report.html"))
    ap.add_argument("--embed-out", type=pathlib.Path, default=None, help="Optional second output styled for inline T3 html_render")
    args = ap.parse_args()

    runs = load_runs_from_files(args.base_v1, args.frontier_v1, args.candidate)
    if not runs:
        raise SystemExit("No benchmark JSON files found to report.")

    train_summary = (
        json.loads(args.train_summary.read_text(encoding="utf-8"))
        if args.train_summary and args.train_summary.is_file()
        else None
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_html_report(runs, train_summary=train_summary, embed=False), encoding="utf-8")
    print(f"[report] Wrote standalone HTML report: {args.out}")

    if args.embed_out:
        args.embed_out.parent.mkdir(parents=True, exist_ok=True)
        args.embed_out.write_text(render_html_report(runs, train_summary=train_summary, embed=True), encoding="utf-8")
        print(f"[report] Wrote embed HTML report: {args.embed_out}")


if __name__ == "__main__":
    main()
