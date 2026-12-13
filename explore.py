"""Offline stopping-policy experiments on probe.py output (CPU only, seconds).

Every policy below is DEPLOYABLE: it never looks at the ground truth to decide
when to stop or what to answer. Ground truth is used only to score the result.

Policies
  actual            the model's own final answer (baseline)
  rescue            actual, but if the trace hit the token limit, use the last
                    probe answer instead of nothing ("runaway rescue")
  stop@K,min=M      stop at the first probe where the answer has been unchanged
                    for K consecutive probes AND at least M utterances were used
  vote_last=F       majority vote over the last F fraction of probes (+ final)
  oracle            first correct prefix (upper bound, NOT deployable)

Reported per policy: acc (%), mean utterances used, H (% reached correct but
answered wrong), and saved utterances vs actual.

Usage: python explore.py runs/r1d15_math500_n100.jsonl [--csv out.csv]
"""
import argparse
import csv
from collections import Counter

from answers import _norm, is_correct
from metrics import load, is_truncated, per_trace


def _same(a, b):
    return a is not None and b is not None and _norm(a) == _norm(b)


def policy_actual(r):
    return r["final_pred"], r["n_utts"]


def policy_rescue(r):
    if is_truncated(r) or r["final_pred"] is None:
        # last non-empty probe answer = forcing an answer at the budget limit
        for p in reversed(r["probe_preds"]):
            if p is not None:
                return p, r["n_utts"]
    return r["final_pred"], r["n_utts"]


def make_stop(K, M):
    def pol(r):
        preds, idx = r["probe_preds"], r["probe_idx"]
        run = 1
        for j in range(1, len(preds)):
            run = run + 1 if _same(preds[j], preds[j - 1]) else 1
            if run >= K and idx[j] >= M:
                return preds[j], idx[j]
        return policy_rescue(r)  # never stopped early: model's own ending (rescued)
    pol.__name__ = f"stop@{K},min={M}"
    return pol


def make_vote_last(frac):
    def pol(r):
        preds = r["probe_preds"]
        start = int(len(preds) * (1 - frac))
        pool = preds[start:] + [r["final_pred"]]
        c = Counter(_norm(p) for p in pool if p is not None)
        if not c:
            return None, r["n_utts"]
        best = c.most_common(1)[0][0]
        return next(p for p in pool if p is not None and _norm(p) == best), r["n_utts"]
    pol.__name__ = f"vote_last={frac}"
    return pol


def policy_oracle(r):
    t = per_trace(r)
    if t["tau"] is None:
        return r["final_pred"], r["n_utts"]
    return r["answer"], t["tau"]


def evaluate(recs, pol):
    n = len(recs)
    acc = used = harmful = 0
    for r in recs:
        pred, u = pol(r)
        ok = is_correct(pred, r["answer"])
        acc += ok
        used += u
        harmful += per_trace(r)["tau"] is not None and not ok
    base = sum(r["n_utts"] for r in recs) / n
    return {"policy": pol.__name__.replace("policy_", ""), "acc": 100 * acc / n,
            "len": used / n, "H": 100 * harmful / n, "saved_%": 100 * (1 - used / n / base)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--csv")
    ap.add_argument("--K", type=int, nargs="+", default=[3, 5, 10])
    ap.add_argument("--M", type=int, nargs="+", default=[0, 20, 40, 80])
    ap.add_argument("--only", help="evaluate one rule, e.g. 10,80 (for the held-out test)")
    a = ap.parse_args()
    recs = load(a.path)

    policies = [policy_actual, policy_rescue]
    if a.only:
        K, M = map(int, a.only.split(","))
        policies += [make_stop(K, M)]
    else:
        policies += [make_stop(K, M) for K in a.K for M in a.M]
        policies += [make_vote_last(f) for f in (0.1, 0.25, 0.5)]
    policies += [policy_oracle]

    rows = [evaluate(recs, p) for p in policies]
    print(f"{'policy':22s} {'acc':>6s} {'len':>7s} {'H':>6s} {'saved%':>7s}")
    for row in rows:
        print(f"{row['policy']:22s} {row['acc']:6.1f} {row['len']:7.1f} {row['H']:6.1f} {row['saved_%']:7.1f}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print("saved", a.csv)


if __name__ == "__main__":
    main()
