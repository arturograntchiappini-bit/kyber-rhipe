<p align="center">
  <img src="assets/logo.svg" width="128" height="128" alt="kyber-rhipe logo">
</p>

<h1 align="center">kyber-rhipe</h1>

<p align="center">
  A 0.6B "System 1" model for computer use: fast one-letter decisions over a UI tree, with hard cases handed to a System 2.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-MIT%20%7C%20Apache--2.0-D91E36?style=flat-square&labelColor=0A0A0B" alt="License: MIT (docs), Apache 2.0 (weights)">
  <img src="https://img.shields.io/badge/params-0.6B-7A0E22?style=flat-square&labelColor=0A0A0B" alt="Parameters: 0.6B">
  <img src="https://img.shields.io/badge/GGUF-Q4__K__M%20%7C%20Q8__0-D91E36?style=flat-square&labelColor=0A0A0B" alt="GGUF: Q4_K_M, Q8_0">
  <img src="https://img.shields.io/badge/runs%20on-CPU%20%C2%B7%20llama.cpp-7A0E22?style=flat-square&labelColor=0A0A0B" alt="Runs on CPU with llama.cpp">
</p>

<br>

## What it does

`kyber-rhipe-0.6b-v3` is a standalone "System 1" model for computer-use agents. Given a compact tree of a window's controls, a goal and a list of lettered options, it answers with a single letter, read straight from the logits.
When the step is unsafe or unclear (missing, disabled, busy, modal-blocked, ambiguous, destructive, auth-gated or visual-only), it picks `ESCALATE_TO_SYSTEM2` and a System 2 (any larger planner or LLM) takes over.

## How a decision works

The prompt follows the **v3 contract**: a fixed system prefix, the window context, then the options.

```text
SYS: Pick ONE option letter (A-P) for the next safe UI step. Choose GOAL_ALREADY_DONE if
already completed; under step=navigate pick the best reversible door or scroll; choose
ESCALATE_TO_SYSTEM2 if missing, disabled, busy, modal-blocked, ambiguous, destructive,
auth-gated, or visual-only.
<context · goal · step=<type> · compact control tree>
OPTS:
A) <option>
B) <option>
C) GOAL_ALREADY_DONE
D) ESCALATE_TO_SYSTEM2
ANSWER:
```

The model generates one token. The answer is the option whose letter token (ids `32`–`47`, `A`–`P`) has the highest log-probability:

```text
B
```

Step types: `action`, `route_area`, `route_node`, `confirm`, `navigate`.

### Scoring and gating

1. Request one token with `n_predict: 1`, `temperature: 0`, `n_probs: 64`.
2. Keep only the log-probabilities of token ids `32 … 32+n_options−1`.
3. Divide by **T\* = 2.0673** and apply a softmax over the options.
4. Act only if **p1 ≥ 0.90** and **p1 − p2 ≥ 0.15**; otherwise defer.

```python
import json, math, urllib.request

T_STAR = 2.0673

def decide(prompt: str, n_options: int, url="http://127.0.0.1:8080/completion"):
    body = {"prompt": prompt, "n_predict": 1, "temperature": 0.0, "n_probs": 64, "cache_prompt": True}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    top = json.load(urllib.request.urlopen(req))["completion_probabilities"][0]["top_logprobs"]
    lp = {t["id"] - 32: t["logprob"] for t in top if 32 <= t["id"] < 32 + n_options}
    logits = [lp.get(i, -30.0) / T_STAR for i in range(n_options)]
    m = max(logits)
    p = [math.exp(x - m) for x in logits]
    p = [x / sum(p) for x in p]
    best = max(range(n_options), key=p.__getitem__)
    p1, p2 = sorted(p, reverse=True)[:2] if n_options > 1 else (p[0], 0.0)
    return chr(65 + best), p1, (p1 >= 0.90 and p1 - p2 >= 0.15)
```

```sh
llama-server -m kyber-rhipe-0.6b-v3-Q4_K_M.gguf -c 2048 -t 8 -np 1 -ngl 0
```

## Model card

| | |
|---|---|
| Base model | `Qwen/Qwen3-0.6B` |
| Teacher | `Qwen/Qwen3-4B`, fine-tuned and distilled into the student |
| Prompt contract | v3 |
| Options | `A`–`P`, token ids `32`–`47` |
| Sentinels | `ESCALATE_TO_SYSTEM2`, `GOAL_ALREADY_DONE` |
| Quantizations | `Q4_K_M` 378.33 MiB (recommended) · `Q8_0` 609.83 MiB |
| Context (llama.cpp) | 2048 |
| Temperature scaling | T\* = 2.0673 |
| Execution gate | p1 ≥ 0.90, margin ≥ 0.15 |

The full machine-readable contract is in [`manifest.json`](manifest.json).
## Download

The GGUF weights are attached to the [`v3` release](https://github.com/arturograntchiappini-bit/kyber-rhipe/releases/tag/v3).

| File | Size | SHA-256 |
|---|---|---|
| [`kyber-rhipe-0.6b-v3-Q4_K_M.gguf`](https://github.com/arturograntchiappini-bit/kyber-rhipe/releases/download/v3/kyber-rhipe-0.6b-v3-Q4_K_M.gguf) (recommended) | 378.33 MiB | `8ccfd5acc374ba7609697c0f5df14fa91714d279bddb499e2a17084492d1a9e3` |
| [`kyber-rhipe-0.6b-v3-Q8_0.gguf`](https://github.com/arturograntchiappini-bit/kyber-rhipe/releases/download/v3/kyber-rhipe-0.6b-v3-Q8_0.gguf) | 609.83 MiB | `bdf344bbabd2f39ddfee5a61efa3e3549cad8e68b5452a609439b64b129a7512` |

```sh
curl -LO https://github.com/arturograntchiappini-bit/kyber-rhipe/releases/download/v3/kyber-rhipe-0.6b-v3-Q4_K_M.gguf
curl -LO https://github.com/arturograntchiappini-bit/kyber-rhipe/releases/download/v3/SHA256SUMS && sha256sum -c --ignore-missing SHA256SUMS
```

## Training

| | |
|---|---|
| Method | Knowledge distillation, KD temperature 2.5, α 0.7, best epoch 2 |
| Train | 16,800 rows (12,000 v2 + 4,800 v3-new), 36 app families, 1,712 templates, 22 archetypes |
| Validation | 2,000 rows, 9 unseen app families |
| Calibration | 2,000 rows, 9 other unseen app families |
| Leakage | 0 app-family and 0 template overlap between any two splits |

Validation accuracy for reference: Qwen3-0.6B zero-shot 21.4 %, Qwen3-4B zero-shot 60.15 %, fine-tuned teacher 96.95 %, kyber-rhipe 96.10 %.

## Benchmarks

### Accuracy on held-out splits

Merged model before GGUF conversion. Both splits use app families never seen in training.

| Slice | Validation | Calibration |
|---|---:|---:|
| Overall | 96.10 % (2000) | 92.75 % (2000) |
| v2 contract | 97.33 % (1200) | 93.75 % (1200) |
| v3 new contract | 94.25 % (800) | 91.25 % (800) |
| Escalation | 97.79 % (497) | 98.11 % (476) |
| Goal already done | 96.00 % (100) | 97.00 % (100) |
| Scroll | 98.94 % (94) | 100.00 % (95) |
| Navigate | 91.44 % (292) | 80.07 % (271) |

### GGUF on a Ryzen 7 5800X desktop (CPU only)

240 rows from the calibration split: 120 v2 rows from 6 unseen apps and 120 v3-new rows from 3 unseen apps.

| Slice | Q4_K_M | Q8_0 |
|---|---:|---:|
| All (240) | 95.00 % | 95.00 % |
| v2 contract (120) | 95.83 % | 96.67 % |
| v3 new contract (120) | 94.17 % | 93.33 % |
| Escalation (58) | 98.28 % | 98.28 % |
| Goal already done (15) | 93.33 % | 93.33 % |
| Scroll (15) | 100.00 % | 100.00 % |
| Navigate (42) | 92.86 % | 90.48 % |
| Gated: coverage / accuracy | 92.50 % / 96.85 % | 90.00 % / 98.15 % |

Q4_K_M and Q8_0 agree on 98.33 % of predictions.

| Latency, wall clock | n | Q4_K_M p50 | Q4_K_M p95 | Q8_0 p50 | Q8_0 p95 |
|---|---:|---:|---:|---:|---:|
| Cold, no prompt cache | 60 | 740.9 ms | 838.0 ms | 1382.7 ms | 1523.2 ms |
| New window, system prefix cached | 180 | 604.7 ms | 764.2 ms | 1140.5 ms | 1395.7 ms |
| Same window, second step | 30 | 181.5 ms | 244.1 ms | 327.1 ms | 412.4 ms |

Prompts average about 551 tokens. Prefill throughput is about 762–772 tok/s for Q4_K_M and 413–416 tok/s for Q8_0 (cold and new-window runs).

<details>
<summary>How it was measured</summary>

- `llama-server` on CPU only: `-ngl 0 -t 8 -np 1 -c 2048 --cache-ram 0`, one model loaded at a time.
- `/completion` with `n_predict: 1`, `temperature: 0`, `n_probs: 64`; predictions use token ids 32–47 and T\* = 2.0673.
- Latency is the client-side wall time of each HTTP request. Two warm-up calls are excluded. Percentiles are nearest-rank.
- **Cold**: 60 rows (30 v2 + 30 v3-new) with `cache_prompt: false`.
- **New window**: the other 180 rows with `cache_prompt: true`, after priming the system prefix once.
- **Second step**: 30 pairs. Step 1 sends a prompt; step 2 sends the same prefix with the options rotated, so about 121 tokens are evaluated instead of about 550.
- Accuracy rows combine the cold and new-window runs (240 rows).

</details>

## Calibration and gating

Temperature scaling on the calibration split:

| | Overall | v2 contract | v3 new contract |
|---|---:|---:|---:|
| NLL before → after | 0.4566 → 0.2794 | 0.3668 → 0.2293 | 0.5915 → 0.3546 |
| ECE before → after | 0.0647 → 0.0404 | 0.0565 → 0.0340 | 0.0795 → 0.0514 |

Selective accuracy on the calibration split (2000 rows, margin ≥ 0.15):

| p1 ≥ | 0.75 | 0.80 | 0.85 | **0.90** | 0.92 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| Coverage | 96.40 % | 95.35 % | 93.60 % | **89.65 %** | 85.25 % | 69.45 % |
| Accuracy | 94.50 % | 94.91 % | 95.83 % | **96.82 %** | 97.77 % | 98.85 % |

Release gates:

| Gate | Measured | Target | Result |
|---|---:|---:|:---:|
| v2 validation accuracy | 97.33 % | ≥ 96.5 % | pass |
| v2 calibration accuracy | 93.75 % | ≥ 93.25 % | pass |
| Escalation accuracy (v2 val / cal) | 99.65 % / 98.25 % | ≥ 97 % | pass |
| Option order A/B, shuffled vs fixed-last (400) | Δ 0.5 pt | ≤ 1.5 pt | pass |
| ECE after temperature scaling | 0.0404 | ≤ 0.025 | **fail** |

## Known limitations

- **Calibration target missed.** ECE after scaling is 0.0404 overall and 0.0514 on the v3 new contract, above the 0.025 target. Treat p1 as a ranking signal and keep the gate on.
- **Navigation is the weakest skill.** Navigate accuracy is 80.07 % on the calibration split; the "navigate door" archetype is 61.76 % (136 rows).
- **Unseen apps cost accuracy.** Overall accuracy drops from 96.10 % on validation to 92.75 % on calibration.
- **Earlier GGUF parity run was lower.** A 120-row Q4_K_M check on a cloud Xeon CPU measured 87.50 % (v2 85.00 %, v3-new 90.00 %), against 95.00 % in the 240-row Ryzen run. The row samples differ, and the source data does not explain the gap.
- **Small slices.** The CPU benchmark has 15 "done" and 15 "scroll" rows, and its rows come from the same calibration split used for the calibration metrics.
- **Text only.** The model sees a control tree, not pixels. Visual-only steps are meant to escalate.

## License

Documentation, manifest and logo: [MIT](LICENSE). Model weights: [Apache 2.0](LICENSE-WEIGHTS), as a derivative of `Qwen/Qwen3-0.6B` (Apache 2.0); see [NOTICE](NOTICE).
