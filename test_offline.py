"""CPU-only sanity checks: run `python test_offline.py`."""
import re
import sys
import types

# probe.py imports vllm at module level; stub it so we can test the splitter on CPU.
sys.modules.setdefault("vllm", types.SimpleNamespace(LLM=None, SamplingParams=None))

from answers import last_boxed, probe_answer, is_correct
from metrics import summarize, per_trace, stop_at_k, trajectory_vote
from probe import split_utterances, split_thinking


def test_parsing():
    assert probe_answer("\\frac{1}{2}} done") == "\\frac{1}{2}"
    assert last_boxed("a \\boxed{3} then \\boxed{\\sqrt{2}}") == "\\sqrt{2}"
    assert is_correct("0.5", "\\frac{1}{2}") or is_correct("\\frac12", "\\frac{1}{2}")
    assert is_correct("72", "72") and not is_correct("71", "72")
    assert not is_correct(None, "1")


def test_split():
    t = "Step one.\n\nStep two.\nStep three.\n\n\nStep four</think>\n\nans"
    th, rest = split_thinking(t, "</think>")
    u = split_utterances(th)
    assert "".join(u) == th, "prefixes must reconstruct the trace exactly"
    assert len(u) == 4, u


def rec(z, final_ok, preds=None, n_utts=None):
    preds = preds or [("ok" if c else "bad") for c in z]
    return {"answer": "ok", "probe_correct": z, "probe_preds": preds,
            "probe_idx": list(range(len(z))), "n_utts": n_utts or len(z) - 1,
            "final_correct": final_ok, "final_pred": preds[-1]}


def test_metrics():
    verbose = rec([0, 1, 1, 1], True)
    harmful = rec([1, 1, 0, 0], False)
    never = rec([0, 0, 0], False)
    assert per_trace(verbose)["tau"] == 1 and per_trace(verbose)["verbose"]
    assert per_trace(harmful)["harmful"] and per_trace(harmful)["wasted"] == 3
    # model's own final answer counts as the last state: optimal >= actual always
    only_final = rec([0, 0, 0], True)
    assert per_trace(only_final)["tau"] == 2 and per_trace(only_final)["verbose"]
    assert per_trace(never)["tau"] is None
    s = summarize([verbose, harmful, never])
    assert round(s["acc_actual"], 1) == 33.3 and round(s["acc_optimal"], 1) == 66.7
    assert round(s["H"], 1) == 33.3
    assert s["transitions"]["C->W"] == 1, s["transitions"]
    # vote rescues the harmful trace? 2 'ok' vs 2 'bad' + final 'bad' -> no; add a longer correct run
    rescued = rec([1, 1, 1, 0], False)
    assert trajectory_vote(rescued)
    # stop@2 on harmful stops at index 1 (two equal answers) -> correct
    ok, used, h = stop_at_k(harmful, 2)
    assert ok and used == 1 and not h


if __name__ == "__main__":
    test_parsing(); test_split(); test_metrics()
    print("all offline tests passed")
