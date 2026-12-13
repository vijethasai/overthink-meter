"""Metrics from the paper, computed from probe.py output (no GPU needed).

Per trajectory (z_i = correctness of prefix i, i over probed prefixes):
  tau        first correct probed index (None if never correct)        Eq. 1
  harmful    tau exists and final answer wrong                          Eq. 5
  verbose    tau exists and final answer right
  wasted     N - tau (utterances after first correct prefix)            App. B.5

Dataset level:
  acc_nocot   accuracy of the empty prefix t<=0
  acc_actual  accuracy of the model's own final answer
  acc_optimal oracle: stop at first correct prefix                       (needs ground truth)
  H           harmful-overthinking rate                                  Eq. 6
  transitions C->C, C->W, W->C, W->W between consecutive probes          Fig. 9
  retention   P(z_{tau+k} = 1) for k steps after tau                     Fig. 4
  stop@K      training-free early stopping baseline                      Tab. 2
  vote        NEW: majority vote over the trajectory's probe answers (no ground truth)

Usage: python metrics.py runs/r1d15_math500.jsonl [--plot out.png]
"""
import argparse
import json
from collections import Counter

from answers import _norm, is_correct


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def trajectory(rec):
    """Correctness states along the trace: every probe, then the model's own final answer
    as the last state (the paper's A(t<=N)). Returns (z, idx)."""
    z = list(rec["probe_correct"]) + [rec["final_correct"]]
    idx = list(rec["probe_idx"]) + [rec["n_utts"]]
    return z, idx


def per_trace(rec):
    z, idx = trajectory(rec)
    first = next((j for j, c in enumerate(z) if c), None)
    tau = idx[first] if first is not None else None
    final_ok = rec["final_correct"]
    return {
        "tau": tau,
        "first_j": first,
        "harmful": tau is not None and not final_ok,
        "verbose": tau is not None and final_ok,
        "wasted": rec["n_utts"] - tau if tau is not None else None,
    }


def stop_at_k(rec, k):
    """Stop once the probed answer is unchanged for k consecutive probes.
    Returns (pred_correct, utterances_used, harmful)."""
    preds, z, idx = rec["probe_preds"], rec["probe_correct"], rec["probe_idx"]
    run, stop_j = 1, len(preds) - 1
    for j in range(1, len(preds)):
        same = preds[j] is not None and preds[j - 1] is not None and _norm(preds[j]) == _norm(preds[j - 1])
        run = run + 1 if same else 1
        if run >= k:
            stop_j = j
            break
    reached = any(z[: stop_j + 1])
    if stop_j == len(preds) - 1:  # never stopped early -> model's own ending
        ok = rec["final_correct"]
    else:
        ok = z[stop_j]
    return ok, idx[stop_j], reached and not ok


def trajectory_vote(rec, recency=0.0):
    """Majority vote over all probe answers; recency>0 up-weights later prefixes."""
    w = Counter()
    keys = {}
    n = max(len(rec["probe_preds"]) - 1, 1)
    for j, p in enumerate(rec["probe_preds"] + [rec["final_pred"]]):
        if p is None:
            continue
        key = _norm(p)
        keys.setdefault(key, p)
        w[key] += 1.0 + recency * min(j, n) / n
    if not w:
        return False
    best = w.most_common(1)[0][0]
    return is_correct(keys[best], rec["answer"])


def retention_curve(recs, max_k=200):
    hits, tot = [0] * (max_k + 1), [0] * (max_k + 1)
    for r in recs:
        t = per_trace(r)
        if t["first_j"] is None:
            continue
        z, idx = trajectory(r)
        for j in range(t["first_j"], len(z)):
            k = idx[j] - t["tau"]
            if k > max_k:
                break
            tot[k] += 1
            hits[k] += z[j]
    return [(k, hits[k] / tot[k], tot[k]) for k in range(max_k + 1) if tot[k]]


def is_truncated(r):
    """Trace hit the token limit. Older runs lack the flag: fall back to 'no </think> and no answer'."""
    if "truncated" in r:
        return r["truncated"]
    return r["final_pred"] is None and "</think>" not in r["trace"]


def summarize(recs):
    T = [per_trace(r) for r in recs]
    n = len(recs)
    solved = [t for t in T if t["tau"] is not None]
    trans = Counter()
    for r in recs:
        z, _ = trajectory(r)
        for a, b in zip(z, z[1:]):
            trans[("C" if a else "W") + "->" + ("C" if b else "W")] += 1
    out = {
        "n": n,
        "n_truncated": sum(is_truncated(r) for r in recs),
        "n_no_final_answer": sum(r["final_pred"] is None for r in recs),
        # traces that were correct at some step, then ran out of tokens without answering
        "n_truncated_after_correct": sum(is_truncated(r) and t["tau"] is not None for r, t in zip(recs, T)),
        "acc_nocot": 100 * sum(r["probe_correct"][0] for r in recs) / n,
        "acc_actual": 100 * sum(r["final_correct"] for r in recs) / n,
        "acc_optimal": 100 * len(solved) / n,
        "H": 100 * sum(t["harmful"] for t in T) / n,
        "len_actual": sum(r["n_utts"] for r in recs) / n,
        # paper footnote 3: unsolved traces count with their full length
        "len_optimal": sum(t["tau"] if t["tau"] is not None else r["n_utts"] for t, r in zip(T, recs)) / n,
        "verbose_share_of_solved": sum(t["verbose"] for t in solved) / max(len(solved), 1),
        "harmful_share_of_solved": sum(t["harmful"] for t in solved) / max(len(solved), 1),
        "wasted_mean": sum(t["wasted"] for t in solved) / max(len(solved), 1),
        "transitions": dict(trans),
        "acc_vote": 100 * sum(trajectory_vote(r) for r in recs) / n,
        "acc_vote_recency": 100 * sum(trajectory_vote(r, recency=1.0) for r in recs) / n,
    }
    for k in (2, 5):
        res = [stop_at_k(r, k) for r in recs]
        out[f"stop@{k}"] = {"acc": 100 * sum(a for a, _, _ in res) / n,
                            "len": sum(l for _, l, _ in res) / n,
                            "H": 100 * sum(h for _, _, h in res) / n}
    return out


def plot(recs, path):
    import matplotlib.pyplot as plt
    curve = retention_curve(recs)
    T = [per_trace(r) for r in recs]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].hist([r["n_utts"] for r in recs], bins=40, alpha=.6, label="Actual length")
    ax[0].hist([t["tau"] for t in T if t["tau"] is not None], bins=40, alpha=.6, label="Optimal length")
    ax[0].set_xlabel("utterances"); ax[0].legend()
    ax[1].plot([k for k, _, _ in curve], [p for _, p, _ in curve])
    ax[1].set_xlabel("steps after first correct"); ax[1].set_ylabel("P(correct)")
    ax[1].set_ylim(0, 1.02)
    fig.tight_layout(); fig.savefig(path, dpi=150)
    print("saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--plot")
    ap.add_argument("--exclude-truncated", action="store_true",
                    help="drop traces that hit the token limit (they look like harmful overthinking but are not)")
    a = ap.parse_args()
    recs = load(a.path)
    if a.exclude_truncated:
        before = len(recs)
        recs = [r for r in recs if not is_truncated(r)]
        print(f"excluded {before - len(recs)} truncated traces, {len(recs)} remain")
    print(json.dumps(summarize(recs), indent=2))
    if a.plot:
        plot(recs, a.plot)
