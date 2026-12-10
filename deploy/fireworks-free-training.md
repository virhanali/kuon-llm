# Fireworks free-tier pilot: Kuon LoRA on GLM-5.3-Flash

Promo: free Serverless Training (LoRA SFT) for `glm-5p3-flash` and
`inkling-2-small` on Fireworks through January 7. Training + rollout
sampling during the run are free; serving afterwards is billed per token.

## Dataset (already built)

Built by `scripts/prepare_fireworks_kuon_dataset.py` (seed 42):

- `data/fireworks-kuon/train.jsonl` — 877 chat rows
- `data/fireworks-kuon/eval.jsonl` — 154 held-out rows

Sources: `data/kuon11_v2_level2_sft.jsonl` (identity/abstain/business,
normalized to role/content only) + 600 sampled rows from
`data/kuon11-nemo3-distill/sft_train.jsonl`, deduplicated by first user
message. Pool 1031 unique rows, split 85/15.

Regenerate anytime:

```bash
cd ~/project/kuon
venv/bin/python scripts/prepare_fireworks_kuon_dataset.py
```

## Execute (needs your own API key — never paste it in chat or commit it)

1. Log in to the Fireworks dashboard with your SSO account and create an
   API key: https://app.fireworks.ai/settings/users/api-keys
2. Clone the cookbook and install its training venv (Python 3.11+):

```bash
git clone --depth 1 https://github.com/fw-ai-external/cookbook ~/cookbook
cd ~/cookbook/training
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
export FIREWORKS_API_KEY="fw_..."        # paste in your shell only
export FIREWORKS_TRAINING_TIER=free
```

3. Dry-run first (validates dataset, prints exact commands), then execute:

```bash
cd ~/project/kuon
venv/bin/python scripts/fireworks_free_pilot.py --cookbook-dir ~/cookbook
venv/bin/python scripts/fireworks_free_pilot.py --cookbook-dir ~/cookbook \
  --python ~/cookbook/training/.venv/bin/python --execute
```

`--execute` runs the starter's `prepare` (777 train / 100 eval holdout from
`data/fireworks-kuon/train.jsonl`), then `plan` (read-only cost/parameter
check), then `launch` (1 epoch LoRA rank 16). Logs and `summary.json`
(base vs tuned exact-match) land in `muse_starter_logs/<run-id>/` inside
the cookbook checkout.

## Limits and costs after training

- 1 active free run per model per account; free runs use spare capacity
  and can queue behind paid work.
- Sampling is free only while the training session is active. After it is
  deleted/expires, checkpoint sampling is billed at paid sampler rates.
- Promote the tuned checkpoint (the starter does this by default) and
  evaluate/serve it via Specialized Model Inference or a dedicated
  deployment — per-token pricing applies from then on.
- GLM-5.3-Flash is a 320B-total / 18B-active MoE. This pilot proves the
  Kuon behavior bundle on a cloud-served model; it does not produce a
  local artifact for the 8 GB VPS or a consumer GPU.

## Troubleshooting

- `FIREWORKS_API_KEY is not set` — export it in the same shell as `--execute`.
- `cookbook starter not found` — pass `--cookbook-dir` pointing at the
  clone root (the folder containing `training/`).
- Dataset validation errors — rebuild with the prepare script above.
