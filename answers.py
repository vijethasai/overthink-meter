"""Answer extraction and checking.

The paper uses an LLM extractor (Qwen3-4B). For math benchmarks the forced probe
ends in "\\boxed{", so a brace-balanced parser recovers the answer reliably and
costs nothing. Answers are compared with HF `math-verify` when installed,
otherwise with a normalised string match.
"""
import re


def read_braced(text, start):
    """Return the contents of a {...} group whose opening brace is just before `start`."""
    depth, out = 1, []
    for ch in text[start:]:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out).strip()
        out.append(ch)
    return "".join(out).strip() or None  # unterminated: keep what we have


def last_boxed(text):
    """Contents of the last \\boxed{...} in text, or None."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    return read_braced(text, idx + len("\\boxed{"))


def probe_answer(continuation):
    """The probe prompt already opened \\boxed{, so read until its closing brace."""
    return read_braced(continuation, 0)


def _norm(s):
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = s.replace(" ", "").replace(",", "").rstrip(".")
    s = re.sub(r"^\\?\(?(.*?)\)?$", r"\1", s) if s.count("(") == 1 and s.count(")") == 1 else s
    try:
        return str(float(s)).rstrip("0").rstrip(".")
    except ValueError:
        return s.lower()


try:
    from math_verify import parse as _mv_parse, verify as _mv_verify

    def is_correct(pred, gold):
        if pred is None:
            return False
        try:
            if _mv_verify(_mv_parse(f"${gold}$"), _mv_parse(f"${pred}$")):
                return True
        except Exception:
            pass
        return _norm(pred) == _norm(gold)
except ImportError:  # pragma: no cover
    def is_correct(pred, gold):
        return pred is not None and _norm(pred) == _norm(gold)
