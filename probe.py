"""Prefix-level trajectory probing (Caldarella et al., "Thinking Past the Answer").

Step 1: generate one full reasoning trace per question.
Step 2: split the thinking part into utterances at line breaks.
Step 3: for every prefix t<=i (i = 0..N), append a termination template and let
        the model emit a short boxed answer.
Step 4: save everything to JSONL so metrics can be recomputed without the GPU.

vLLM's automatic prefix caching makes step 3 cheap: all probes of a trace share
its KV cache, and each probe only generates ~40 tokens.

Example:
  python probe.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
      --bench math500 --n 100 --out runs/r1d15_math500.jsonl
"""
import argparse
import json
import os
import re

from vllm import LLM, SamplingParams

from answers import last_boxed, probe_answer, is_correct
from data import LOADERS

USER_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."

# Paper's P1 template, adapted: we close the think block so R1-style models answer.
TEMPLATES = {
    "p1": "\nOh, I suddenly got the answer to the whole problem.\n{close}\n\n### Final Answer: \\boxed{",
    "p2": "\nI got it now. I can now give the final response.\n{close}\n\n### Final Answer: \\boxed{",
}


def split_thinking(text, think_close):
    """Return (thinking_part, rest). If no close tag, the whole text is thinking."""
    if think_close and think_close in text:
        a, b = text.split(think_close, 1)
        return a, b
    return text, ""


def split_utterances(thinking):
    """Split at line breaks ('\\n\\n' and '\\n'), keeping delimiters so prefixes are exact."""
    parts = re.split(r"(\n+)", thinking)
    utts, buf = [], ""
    for p in parts:
        buf += p
        if p.startswith("\n") and buf.strip():
            utts.append(buf)
            buf = ""
    if buf.strip():
        utts.append(buf)
    elif buf and utts:
        utts[-1] += buf
    return utts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", choices=list(LOADERS), default="math500")
    ap.add_argument("--n", type=int, default=None, help="number of questions (default: all)")
    ap.add_argument("--start", type=int, default=0, help="skip the first START questions (for a held-out set)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", choices=list(TEMPLATES), default="p1")
    ap.add_argument("--think-close", default="</think>")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-utts", type=int, default=400,
                    help="probe at most this many prefixes per trace (evenly spaced if longer)")
    ap.add_argument("--gpu-mem", type=float, default=0.9)
    ap.add_argument("--dtype", default="auto", help="use 'half' on T4/P100 GPUs (no bfloat16)")
    args = ap.parse_args()

    rows = LOADERS[args.bench](None)
    rows = rows[args.start: args.start + args.n if args.n else None]
    llm = LLM(model=args.model, enable_prefix_caching=True, seed=args.seed,
              gpu_memory_utilization=args.gpu_mem, dtype=args.dtype,
              max_model_len=args.max_tokens + 2048)
    tok = llm.get_tokenizer()

    def chat_prompt(q):
        return tok.apply_chat_template([{"role": "user", "content": q + USER_SUFFIX}],
                                       tokenize=False, add_generation_prompt=True)

    # ---- Step 1: full traces
    prompts = [chat_prompt(r["question"]) for r in rows]
    full_sp = SamplingParams(temperature=args.temperature, top_p=args.top_p,
                             max_tokens=args.max_tokens, seed=args.seed)
    outs = llm.generate(prompts, full_sp)

    # ---- Step 2+3: build all probe prompts in one batch
    template = TEMPLATES[args.template].replace("{close}", args.think_close)
    probe_prompts, index = [], []  # index[k] = (row_idx, prefix_len)
    records = []
    for ri, (r, p, o) in enumerate(zip(rows, prompts, outs)):
        text = o.outputs[0].text
        thinking, _ = split_thinking(text, args.think_close)
        utts = split_utterances(thinking)
        n = len(utts)
        if n + 1 <= args.max_utts:
            idxs = list(range(n + 1))
        else:  # evenly spaced, always include 0 and n
            step = n / (args.max_utts - 1)
            idxs = sorted({round(k * step) for k in range(args.max_utts)} | {0, n})
        final_pred = last_boxed(text)
        records.append({**r, "model": args.model, "trace": text, "n_utts": n,
                        "n_tokens": len(o.outputs[0].token_ids),
                        "finish_reason": o.outputs[0].finish_reason,
                        "truncated": o.outputs[0].finish_reason == "length",
                        "final_pred": final_pred,
                        "final_correct": is_correct(final_pred, r["answer"]),
                        "probe_idx": idxs, "probe_preds": [None] * len(idxs)})
        for j, i in enumerate(idxs):
            probe_prompts.append(p + "".join(utts[:i]) + template)
            index.append((ri, j))

    probe_sp = SamplingParams(temperature=0.0, max_tokens=48)
    probe_outs = llm.generate(probe_prompts, probe_sp)
    for (ri, j), po in zip(index, probe_outs):
        records[ri]["probe_preds"][j] = probe_answer(po.outputs[0].text)

    # ---- Step 4: correctness per prefix, save
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for rec in records:
            rec["probe_correct"] = [is_correct(p, rec["answer"]) for p in rec["probe_preds"]]
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {len(records)} records, {len(probe_prompts)} probes -> {args.out}")


if __name__ == "__main__":
    main()
