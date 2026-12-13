# Overthink-Meter

**Do small reasoning models think past the right answer?**
A reproduction and extension of *Thinking Past the Answer: Evaluating Harmful Overthinking
in Large Reasoning Models* (Caldarella et al., [project page](https://simonecaldarella.github.io/thinking-past-the-answer))
on a small open model, run entirely on a free Colab T4 GPU.

![Actual vs optimal reasoning length, and correctness retention](results/n100.png)

## TL;DR

On 100 MATH-500 problems with DeepSeek-R1-Distill-Qwen-1.5B:

- Stopping at the first correct reasoning step would raise accuracy from **84% to 93%** (oracle).
- About **two-thirds of all reasoning happens after the model already has the right answer**.
- Most "harmful overthinking" in this small model is **runaway reasoning**: in 6 of the 9 harmful cases
  the model found the answer, kept going, and hit the 16k-token limit without answering.
  Genuine "talked itself out of it" flips are rare (**3.3%**).
- A simple deployable stopping rule (**stop when the answer is unchanged for 10 probes, after at least 80 steps**)
  keeps accuracy at **84%** while using **56% less reasoning** (in-sample, see Limitations).
- **No deployable rule reduced harmful overthinking**: efficiency and reliability are separate problems,
  as the paper argues.

## Method

The paper's prefix-level trajectory protocol:

1. Generate a full reasoning trace per question.
2. Split the thinking into *utterances* at line breaks.
3. For each prefix `t≤i` (including the empty prefix), append a termination template
   (`"Oh, I suddenly got the answer to the whole problem. </think> ### Final Answer: \boxed{"`)
   and let the model output a short answer.
4. Mark each prefix correct/incorrect. The first correct prefix is `τ`.

- **Verbose overthinking**: correct at `τ`, still correct at the end (wasted compute).
- **Harmful overthinking (H)**: correct at `τ`, wrong at the end.

### Setup

| | |
|---|---|
| Model | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (fp16) |
| Data | MATH-500, first 100 problems |
| Decoding | temperature 0.6, top-p 0.95, max 16,384 tokens, seed 0 |
| Probing | greedy, ≤48 tokens, up to 150 evenly spaced prefixes per trace |
| Answer check | `\boxed{}` parsing + `math-verify` (the paper uses an LLM extractor) |
| Hardware | 1× NVIDIA T4 (free Colab), vLLM with prefix caching |

## Results

### 1. Overthinking ([`results/metrics_n100.json`](results/metrics_n100.json))

| | All 100 | Excluding 9 truncated |
|---|---|---|
| No-CoT accuracy (empty prefix) | 22.0 | 23.1 |
| Actual accuracy (model's own answer) | 84.0 | 92.3 |
| **Optimal accuracy (oracle stop)** | **93.0** | **95.6** |
| Harmful overthinking rate H | 9.0 | 3.3 |
| Actual length (utterances) | 136.9 | 88.7 |
| Optimal length (utterances) | 47.0 | 28.1 |
| Wasted utterances after first correct | 96.7 | 63.4 |
| Verbose share of solved | 90% | 97% |
| Truncated after being correct | 6 | — |

**Step-to-step transitions** (all 100): C→C 4165, C→W 109, W→C 171, W→W 3238.
A correct answer has a **2.6%** chance of becoming wrong at each step; a wrong one a 5.0% chance of becoming correct.
Reasoning is non-monotonic, but for this model and dataset correctness is fairly sticky:
the retention curve stays around 0.8–0.95 for the first ~100 steps (the jagged tail beyond that comes from very few long traces).

### 2. Deployable stopping policies ([`results/policies.csv`](results/policies.csv), `explore.py`)

None of these policies looks at the ground truth to decide when to stop.

| Policy | Acc | Utterances | H | Reasoning saved |
|---|---|---|---|---|
| Actual (baseline) | 84.0 | 136.9 | 9.0 | 0% |
| Runaway rescue (force answer at token limit) | 85.0 | 136.9 | 8.0 | 0% |
| stop@3, min=0 | 38.0 | 6.5 | 55.0 | 95% |
| stop@3, min=80 | 82.0 | 55.0 | 11.0 | 60% |
| stop@5, min=80 | 82.0 | 55.7 | 11.0 | 59% |
| stop@10, min=40 | 79.0 | 43.9 | 14.0 | 68% |
| **stop@10, min=80** | **84.0** | **60.7** | **9.0** | **56%** |
| Vote over last 50% of probes | 79.0 | 136.9 | 14.0 | 0% |
| Oracle (not deployable) | 93.0 | 47.0 | 0.0 | 66% |

`stop@K, min=M`: stop when the probed answer is unchanged for K consecutive probes **and** at least M utterances have been generated.

## Conclusions

1. **The paper's main result holds for a small text-only model.** The 9-point gap between actual
   and oracle-stopped accuracy (84 → 93) matches the ~10-point average gap the paper reports.
2. **Verbose overthinking dominates.** Roughly two-thirds of the reasoning is generated after the
   answer is already correct, and 90% of solved problems show it.
3. **For a 1.5B model, harmful overthinking is mostly runaway reasoning.** Two-thirds of harmful cases
   are traces that reached the right answer and then never stopped. True correct→wrong flips are rare
   (3.3%), and correctness is much more stable than the paper's larger models show (retention
   ~0.8 vs ~0.2 after 100 steps). This failure mode is not separated out in the paper.
4. **Rescuing runaway traces at the budget limit is too late.** Forcing an answer when the token limit
   is hit recovered only 1 of 6 runaway cases: by then the model's answer had usually drifted.
5. **Minimum reasoning matters more than stability.** Early probe answers often agree on a wrong
   answer (No-CoT is only 22%), so "stop when the answer stabilises" fails unless a minimum number of
   steps is enforced. With min=80, a stopping rule matches baseline accuracy at 44% of the cost.
6. **Efficiency ≠ reliability.** Every deployable rule left H at or above baseline. Shortening
   reasoning removes waste but does not prevent correct answers from being lost, which confirms the paper's
   Takeaway E. The 9-point gap to the oracle remains open.
7. **Negative result:** majority voting over the trajectory's probe answers *hurts* (77–79% vs 84%),
   because long traces contain many early wrong answers.

## Limitations

- One model, one dataset, 100 problems, one seed. A 2-point difference is 2 problems.
- The stopping rule was **selected on the same 100 problems** it is reported on. It needs a held-out
  test (`probe.py --start 100 --n 200`) before it can be claimed to generalise.
- Traces longer than 150 utterances are probed at evenly spaced points, so `τ` is approximate for them.
- The reasoning savings ignore probe overhead (one ~48-token forced answer per probe).
- Answers are checked with `math-verify` instead of the paper's LLM extractor.

## Future work

- Held-out validation of the stopping rule.
- A learned stop signal: a hidden-state probe trained on `probe_correct` labels, to close the gap to the oracle.
- Other datasets (GSM8K, AIME25) and model families.

## Reproduce

```bash
pip install -r requirements.txt
python test_offline.py                      # CPU sanity checks

# GPU (free Colab T4: add --dtype half)
python probe.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
    --bench math500 --n 100 --max-tokens 16384 --max-utts 150 --dtype half \
    --out runs/r1d15_math500_n100.jsonl

# CPU
python metrics.py runs/r1d15_math500_n100.jsonl --plot results/n100.png
python metrics.py runs/r1d15_math500_n100.jsonl --exclude-truncated
python explore.py runs/r1d15_math500_n100.jsonl --csv results/policies.csv
```

| File | Purpose |
|---|---|
| `probe.py` | generates traces and probes every prefix (vLLM) |
| `metrics.py` | accuracy, H, wasted budget, transitions, retention curve, stop@K |
| `explore.py` | deployable stopping policies |
| `answers.py` | `\boxed{}` parsing and answer checking |
| `data.py` | GSM8K, MATH-500, AIME25 loaders |
| `test_offline.py` | CPU unit tests |

## Citation

This project builds on:

> Simone Caldarella, Davide Talon, Rahaf Aljundi, Elisa Ricci, Massimiliano Mancini.
> *Thinking Past the Answer: Evaluating Harmful Overthinking in Large Reasoning Models.* Preprint.
> https://simonecaldarella.github.io/thinking-past-the-answer
