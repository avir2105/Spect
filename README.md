# Spect

**Does speculative decoding actually make my LLM faster?** Spect is a small, honest benchmark harness that measures wall-clock tokens/sec for plain autoregressive decoding versus Hugging Face *assisted generation* (speculative decoding) on a fixed prompt suite, using a same-family draft + target pair that fits a free Colab T4.

<p align="center"><a href="docs/walkthrough.mp4"><b>▶ Walkthrough clip (docs/walkthrough.mp4)</b></a></p>

> **Status: Week 1 scaffold.** The harness, configs and prompt suite are done and smoke-testable. **No benchmark numbers are published yet**: the full T4 run is still to do, and this README will not claim a speedup until `results/*.json` exists. Roadmap in [PROJECT_PLAN.md](PROJECT_PLAN.md).

## The idea

```
draft model (Qwen2.5-0.5B)  --proposes K tokens-->  target model (Qwen2.5-3B, 4-bit)  --verifies in one pass-->  accepted tokens
```

A small draft model guesses the next *K* tokens cheaply; the large target model checks them all in a single forward pass and keeps the longest correct prefix. With greedy decoding the output is identical to running the target alone, so the only question is **speed**.

| Role | Model | Notes |
|---|---|---|
| Draft | `Qwen/Qwen2.5-0.5B-Instruct` | fp16, same tokenizer family as the target |
| Target | `Qwen/Qwen2.5-3B-Instruct` | 4-bit (bitsandbytes), ~2-3 GB of weights |
| Optional bigger target | `Qwen/Qwen2.5-7B-Instruct` | `configs/week1_qwen_7b.yaml` |

## What the benchmark does

1. Loads the draft + target pair (`src/spect/models.py`).
2. Runs a **baseline** pass (target only) and a **speculative** pass (target + draft) over `data/prompts.json`: 8 fixed prompts in four categories (chat, code, short, long), identical decoding settings in both arms (`src/spect/decode.py`).
3. Records wall time, new tokens, tokens/sec, prompt length and peak VRAM per prompt, then aggregates (`src/spect/metrics.py`).
4. Writes `results/<config>.json` and prints a summary table with **speedup = speculative tok/s ÷ baseline tok/s**.

**Week 1 success bar:** aggregate speedup **≥ 1.3×**, *or* a documented explanation of why not (both are valid results).

## Quick start

### Colab T4 (recommended)

1. Open [`notebooks/week1_colab.ipynb`](notebooks/week1_colab.ipynb) in Google Colab.
2. Runtime → Change runtime type → **T4 GPU**.
3. Run all cells.

### Local / CLI

```bash
git clone https://github.com/avir2105/Spect.git && cd Spect
pip install -e ".[gpu]"        # Linux + CUDA. On Windows: pip install -e .  (skip bitsandbytes if needed)

# Smoke test: 2 prompts, short generations
python -m spect --config configs/week1_qwen.yaml --limit 2 --max-new-tokens 32

# Full Week 1 run
python -m spect --config configs/week1_qwen.yaml --device cuda
```

Useful flags: `--config`, `--device cuda|cpu`, `--max-new-tokens`, `--limit`. Run `python -m spect --help` for the rest.

## Configs

| File | Purpose |
|---|---|
| `configs/week1_qwen.yaml` | Default: 0.5B draft, 3B 4-bit target, K = 5, greedy |
| `configs/week1_qwen_k_sweep.yaml` | Sweep the speculation length K over 2, 4, 8 |
| `configs/week1_qwen_fp16_k4.yaml` | fp16 target, K = 4 (lossless check against the 4-bit sweep) |
| `configs/week1_qwen_7b.yaml` | Larger 7B 4-bit target |

## Layout

```
configs/            YAML run configs
data/prompts.json   Fixed evaluation prompts (8)
src/spect/          models, decode, metrics, benchmark, CLI
notebooks/          Colab Week 1 notebook
scripts/            Import smoke test
results/            Benchmark JSON (gitignored)
docs/               Walkthrough clip
```

## Roadmap

- **Week 2:** acceptance rate, mean accepted length, draft-vs-verify time, p50/p95 latency; baseline vs speculative side by side.
- **Week 3:** ablations over K and prompt type, quantisation sensitivity, a write-up of when speculation wins and loses.
- **Week 4 (stretch):** failure modes of remote/cross-machine speculation; EAGLE-style heads if VRAM allows.

## Author

Avinash Rajput · [GitHub](https://github.com/avir2105) · [LinkedIn](https://www.linkedin.com/in/avinashsinghrajput21052003)
