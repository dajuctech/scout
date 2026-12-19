"""Offline evaluation: score answers with an LLM-as-a-judge against known answers."""
import json

from pydantic import BaseModel

from src.answer import answer
from src.config import COMPARE_MODELS, FALLBACK_MODELS, JUDGE_MODEL, PRIMARY_MODEL
from src.gateway import chat


class Verdict(BaseModel):
    correct: bool
    grounded: bool
    relevant: bool
    score: int  # 1..5
    reason: str


JUDGE_SYSTEM = (
    "You are a strict grader. You receive a question, the reference (known-correct) answer, "
    "the system's answer, and the CONTEXT passages the system actually retrieved. "
    "Return JSON with keys: correct (bool), grounded (bool), relevant (bool), "
    "score (1-5 integer), reason (string). "
    "correct = matches the reference answer. "
    "grounded = every claim in the system's answer is supported by the CONTEXT passage TEXT "
    "(judge against the passages, not just filenames). "
    "relevant = the answer actually addresses the question."
)

# Include some questions whose correct answer is "I don't have that in your documents."
DATASET = [
    {"question": "REPLACE with a real question about your documents",
     "ground_truth": "REPLACE with the known-correct answer"},
    {"question": "Something your documents do not cover",
     "ground_truth": "I don't have that in your documents."},
]


def judge(question, ground_truth, system_answer, context):
    out = chat(
        [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": json.dumps({
                "question": question,
                "reference": ground_truth,
                "answer": system_answer,
                "context": context,  # the retrieved passage TEXT
            })},
        ],
        model=JUDGE_MODEL,   # fixed judge model, so scores stay comparable
        label="judge",       # FR-25: this hidden call is cost-logged too
        response_format={"type": "json_object"},
    )
    return Verdict(**json.loads(out["text"]))


def _score(model=None):
    """Run the dataset (optionally with a forced model) and return averaged metrics.
    The judge model is always fixed, so scores stay comparable across the models tested."""
    rows = []
    for ex in DATASET:
        a = answer(ex["question"], model=model)
        v = judge(ex["question"], ex["ground_truth"], a["text"], a.get("context", ""))
        rows.append(v)
    n = len(rows) or 1
    return {
        "correct": sum(r.correct for r in rows) / n,
        "grounded": sum(r.grounded for r in rows) / n,
        "relevant": sum(r.relevant for r in rows) / n,
        "score": sum(r.score for r in rows) / n,
    }


def run():
    rows = []
    for ex in DATASET:
        a = answer(ex["question"])
        v = judge(ex["question"], ex["ground_truth"], a["text"], a.get("context", ""))
        rows.append(v)
        print(f"{ex['question'][:45]:45}  score={v.score} correct={v.correct} grounded={v.grounded}")
    n = len(rows) or 1
    print(f"\nCorrectness : {sum(r.correct for r in rows) / n:.2f}")
    print(f"Groundedness: {sum(r.grounded for r in rows) / n:.2f}")
    print(f"Relevance   : {sum(r.relevant for r in rows) / n:.2f}")
    print(f"Avg score   : {sum(r.score for r in rows) / n:.2f}")


def compare(models=None):
    """Score the dataset with several models and print one row per model, so you can
    pick the best. Defaults to COMPARE_MODELS, else PRIMARY_MODEL + FALLBACK_MODELS."""
    models = models or COMPARE_MODELS or [PRIMARY_MODEL, *FALLBACK_MODELS]
    print(f"{'model':40} {'correct':>8} {'grounded':>9} {'relevant':>9} {'avg':>6}")
    for m in models:
        try:
            s = _score(model=m)
            print(f"{m[:40]:40} {s['correct']:>8.2f} {s['grounded']:>9.2f} {s['relevant']:>9.2f} {s['score']:>6.2f}")
        except Exception as e:
            print(f"{m[:40]:40} failed: {e}")


if __name__ == "__main__":
    import sys

    compare() if "--compare" in sys.argv else run()
