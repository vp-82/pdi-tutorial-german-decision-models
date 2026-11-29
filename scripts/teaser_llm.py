# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "huggingface_hub>=1.0",
#     "datasets>=4",
# ]
# ///
"""Teaser: a hosted LLM decides the same 100 court cases as the two Jobs.

The model is Gemma 4 with 31 billion parameters. It runs at an inference
provider, and your machine only sends requests. The LLM is asked to reply in
JSON, and the provider allows only the listed answers.

Run it from the repository root:

    uv run scripts/teaser_llm.py

Your token must be allowed to call Inference Providers. The 100 court cases
are about 125,000 tokens, which costs between 1 and 10 cents depending on
the provider.

How the question is put to the LLM is the subject of a later chapter. This
script takes that part from scripts/three_ways_hosted.py and
scripts/evaluate_hosted.py.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluate_hosted import ask_with_retries
from teaser_before import CASES, DATASET, SPLIT, load_cases, report, say, short, show_first
from three_ways_hosted import MODEL, check_reply, explain, extract_json


def read(record: dict, questions: dict) -> dict:
    """The answers in one reply. A yes-or-no answer becomes true or false, as in the dataset."""
    if "error" in record:
        return {}
    answers, _ = check_reply(extract_json(record["reply"]), questions)
    given = {}
    for name, answer in answers.items():
        value = answer["answer"]
        given[name] = (value == "ja") if questions[name]["type"] == "noul" else value
    return given


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=DATASET, help="the dataset with the court cases")
    parser.add_argument("--model", default=MODEL, help="a chat model served by Inference Providers")
    parser.add_argument("--provider", default="auto", help="a provider name, or auto for the first one available")
    parser.add_argument("--limit", type=int, default=CASES, help="court cases to decide")
    parser.add_argument("--workers", type=int, default=4, help="requests sent at the same time")
    parser.add_argument("--out", default="build/teaser/llm.json", help="where the replies are saved")
    args = parser.parse_args()

    cases = load_cases(args.repo, SPLIT, args.limit)
    print(f"{len(cases)} court cases from {args.repo}, split {SPLIT}")
    print(f"Model: {args.model}, at an inference provider", flush=True)

    records = []
    start = time.time()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            replies = pool.map(lambda case: ask_with_retries(case, args.model, args.provider), cases)
            for number, record in enumerate(replies, start=1):
                records.append(record)
                if number == 1:
                    reply = short(record.get("reply") or record["error"], 160)
                    correct = ", ".join(f"{name} {say(value)}" for name, value in cases[0]["gold"].items())
                    show_first(cases[0], {"reply": reply, "correct": correct})
                if number % 25 == 0 or number == len(cases):
                    print(f"    {number} of {len(cases)} decided, {time.time() - start:.0f} seconds", flush=True)
    except Exception as error:
        print(f"\nThe run stopped: {type(error).__name__}: {error}")
        sys.exit(explain(error, schema=True))
    seconds = time.time() - start

    answers = {name: [] for name in cases[0]["questions"]}
    saved = []
    for case, record in zip(cases, records):
        given = read(record, case["questions"])
        for name in answers:
            answers[name].append(given.get(name))
        saved.append({"id": case["id"], "correct": case["gold"], "answers": given, **record})

    usable = [record for record in records if "error" not in record]
    tokens_in = sum(record["prompt_tokens"] for record in usable)
    tokens_out = sum(record["completion_tokens"] for record in usable)
    missing = sum(1 for values in answers.values() for value in values if value is None)
    notes = [
        f"{seconds:.0f} seconds for all court cases, with {args.workers} requests at the same time",
        f"{tokens_in:,} tokens in, {tokens_out:,} tokens out",
    ]
    if missing:
        notes.append(f"{missing} decisions have no usable answer, they count as wrong")
    report(f"{args.model}, hosted", cases, answers, notes)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"model": args.model, "provider": args.provider, "cases": saved}
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
