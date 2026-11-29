# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "transformers>=5.23",
#     "torch",
#     "accelerate",
#     "datasets",
# ]
# ///
"""Teaser, Job 1: a small model decides 100 court cases before any training.

The model is Qwen3.5 with 0.8 billion parameters, a plain chat model. The
decision pipeline of Transformers reads its answer as one probability per
option. Nothing is trained here.

Run it as a Job, from the repository root:

    hf jobs uv run --flavor a10g-small --timeout 30m scripts/teaser_before.py

The Job needs no access token. The dataset and the model are public, and
nothing is uploaded. The result is at the end of the log.

A Job receives only this one file. That is why the court cases and the report
live here, and why scripts/teaser_llm.py imports them from here.
"""

import argparse
import json
import re
import time
from collections import Counter

DATASET = "vaclavpechtor/swiss-german-decisions"
CONFIG = "swiss_de"
SPLIT = "calibration"
CASES = 100
MAX_STATE_CHARS = 25_000  # longer court cases are cut here, as everywhere in the tutorial
MODEL = "unsloth/Qwen3.5-0.8B"
PLAIN = {"law_area": "area of law", "approved": "appeal approved"}
# The court case that every script of the teaser prints with its full answer: a driver
# who lost his licence for speeding. Its area of law is public law.
EXAMPLE = "724d8dc5-a2f1-4e67-b61d-919e02d2f863"


def load_cases(repo: str, split: str, count: int) -> list[dict]:
    """The same court cases in the same order, in all three scripts of the teaser."""
    from datasets import load_dataset

    data = load_dataset(repo, CONFIG, split=split).shuffle(seed=7)
    cases = []
    for row in data.select(range(min(count, len(data)))):
        cases.append(
            {
                "id": row["id"],
                "state": row["state"][:MAX_STATE_CHARS],
                "questions": json.loads(row["questions"]),
                "gold": json.loads(row["gold"]),
            }
        )
    return cases


def say(value) -> str:
    """An answer as text. The dataset stores yes and no as true and false."""
    return "yes" if value is True else "no" if value is False else str(value)


def short(text: str, length: int = 110) -> str:
    """The start of a text on one line."""
    text = " ".join(text.split())
    return text if len(text) <= length else text[:length] + " ..."


def opening(text: str, limit: int = 260) -> str:
    """The first sentence or two of a text on one line."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    ends = [match.end() for match in re.finditer(r"[a-zäöüß]\.(?= [A-ZÄÖÜ])", text[:limit])]
    return text[: ends[-1]] if ends else text[:limit] + " ..."


def spread(chances: dict) -> str:
    """All options with their probabilities, the most likely one first."""
    ordered = sorted(chances.items(), key=lambda item: -item[1])
    return " | ".join(f"{option} {chance:.2f}" for option, chance in ordered)


def show_case(case: dict, shown: dict) -> None:
    """One court case with its full answer, to show what a decision looks like."""
    print(f'\nOne of the court cases: "{opening(case["state"])}"')
    for name, text in shown.items():
        correct = f"   (correct: {say(case['gold'][name])})" if name in case["gold"] else ""
        print(f"    {PLAIN.get(name, name):<18}{text}{correct}", flush=True)


def example_of(cases: list[dict]) -> int:
    """The position of the example among the cases, or the first case if it is not among them."""
    return next((position for position, case in enumerate(cases) if case["id"] == EXAMPLE), 0)


def report(title: str, cases: list[dict], answers: dict, notes: list[str]) -> None:
    """How many answers are right, next to always giving the most frequent answer."""
    print("\n===== TEASER RESULT =====")
    print(title)
    print(f"    {'':<18}{'right':<14}always the same answer")
    for name in cases[0]["questions"]:
        gold = [case["gold"][name] for case in cases]
        right = sum(answer == truth for answer, truth in zip(answers[name], gold))
        most, count = Counter(gold).most_common(1)[0]
        print(f"    {PLAIN.get(name, name):<18}{f'{right} of {len(gold)}':<14}{count} of {len(gold)} ({say(most)})")
    for note in notes:
        print(f"    {note}")
    print("===== END =====", flush=True)


def read(decision: dict, questions: dict) -> tuple[dict, dict]:
    """The answer to every question, and its probabilities as text."""
    answers, shown = {}, {}
    for name, question in questions.items():
        entry = decision[name]
        if question["type"] == "noul":  # a yes-or-no question
            yes = float(entry["noul"])
            answers[name] = yes > 0.5
            chances = {"yes": yes, "no": 1 - yes}
        else:
            answers[name] = entry["choice"]
            chances = entry["probabilities"]
        shown[name] = f"{spread(chances)}  ->  {say(answers[name])}"
    return answers, shown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=DATASET, help="the dataset with the court cases")
    parser.add_argument("--model", default=MODEL, help="a plain chat model")
    parser.add_argument("--limit", type=int, default=CASES, help="court cases to decide")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    gpu = torch.cuda.is_available()
    hardware = torch.cuda.get_device_name(0) if gpu else "a CPU"
    cases = load_cases(args.repo, SPLIT, args.limit)
    print(f"{len(cases)} court cases from {args.repo}, split {SPLIT}")
    print(f"Model: {args.model}, untrained, on {hardware}", flush=True)
    if not gpu:
        print("No GPU was found, so this will be slow.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if gpu else torch.float32)
    decide = pipeline("decision", model=model, tokenizer=tokenizer, device="cuda" if gpu else "cpu")

    answers = {name: [] for name in cases[0]["questions"]}
    failed = 0
    example, example_shown = example_of(cases), {}
    start = time.time()
    for number, case in enumerate(cases, start=1):
        try:
            given, shown = read(decide({"state": case["state"], "questions": case["questions"]}), case["questions"])
        except Exception as error:
            # One court case that fails should not cost the result of the other 99.
            failed += 1
            given, shown = {}, {"problem": f"{type(error).__name__}: {short(str(error))}"}
        for name in answers:
            answers[name].append(given.get(name))
        if number - 1 == example:
            example_shown = shown
        if number % 25 == 0 or number == len(cases):
            print(f"    {number} of {len(cases)} decided, {time.time() - start:.0f} seconds", flush=True)
    seconds = time.time() - start
    show_case(cases[example], example_shown)

    notes = [f"{seconds / len(cases):.2f} seconds per court case"]
    if gpu:
        notes.append(f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB of GPU memory at the peak")
    if failed:
        notes.append(f"{failed} court cases got no answer, they count as wrong")
    report(f"{args.model}, untrained, on {hardware}", cases, answers, notes)


if __name__ == "__main__":
    main()
