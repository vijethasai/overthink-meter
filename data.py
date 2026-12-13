"""Benchmark loaders. Each returns a list of dicts: {"id", "question", "answer"}."""
try:
    from datasets import load_dataset
except ImportError:  # only needed when loading benchmarks
    load_dataset = None


def load_gsm8k(n=None):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = [{"id": f"gsm8k-{i}", "question": r["question"],
             "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
            for i, r in enumerate(ds)]
    return rows[:n] if n else rows


def load_math500(n=None):
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = [{"id": r["unique_id"], "question": r["problem"], "answer": r["answer"]} for r in ds]
    return rows[:n] if n else rows


def load_aime25(n=None):
    ds = load_dataset("math-ai/aime25", split="test")
    rows = [{"id": f"aime25-{i}", "question": r["problem"], "answer": str(r["answer"])}
            for i, r in enumerate(ds)]
    return rows[:n] if n else rows


LOADERS = {"gsm8k": load_gsm8k, "math500": load_math500, "aime25": load_aime25}
