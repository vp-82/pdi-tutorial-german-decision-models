# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "transformers>=5.23",
#     "torch",
#     "accelerate",
#     "datasets>=4",
#     "strands-decider>=0.4",
# ]
# ///
"""Chapter 4: answer every court case of the calibration and the test split, on a GPU.

Runs way 2 (plain Gemma 4 E4B through the Transformers decision pipeline)
and way 3 (Strands Decider v2) over the Swiss court cases of your dataset.
Every decision becomes one row. The rows go to a dataset repo on the Hub,
because the machine of a Job is gone when the Job ends.

Run it as a Job, from the repository root:

    hf jobs uv run --flavor a10g-large --timeout 90m --secrets HF_TOKEN \
        scripts/evaluate_gpu.py --repo YOUR_NAME/swiss-german-decisions \
        --answers YOUR_NAME/swiss-german-decisions-answers

A Job receives only this one file. That is why the scripts for way 1 and
for the scores import what they share from here.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PLAIN_MODEL = "google/gemma-4-E4B-it"
DECISION_MODEL = "StrandsAgents/strands-decider-E4B-gemma4-v2-2611"
CONFIG = "swiss_de"
SPLITS = ["calibration", "test"]

# Every state is cut at this length, for all systems alike. A few court cases
# are too long for a GPU with 24 GB. 16 of the 1,000 test cases are longer.
MAX_STATE_CHARS = 25_000


def load_cases(repo: str, split: str, limit: int | None = None) -> list[dict]:
    """The court cases of one split, with the state cut to the common length."""
    from datasets import load_dataset

    data = load_dataset(repo, CONFIG, split=split)
    if limit:
        data = data.select(range(min(limit, len(data))))
    cases = []
    for row in data:
        gold = json.loads(row["gold"])
        cases.append(
            {
                "id": row["id"],
                "state": row["state"][:MAX_STATE_CHARS],
                "state_chars": row["state_chars"],
                "cut": row["state_chars"] > MAX_STATE_CHARS,
                "questions": json.loads(row["questions"]),
                "gold": {name: label(value) for name, value in gold.items()},
            }
        )
    return cases


def label(value) -> str:
    """Answers as text. Yes and no are written as ja and nein, as in chapter 3."""
    if isinstance(value, bool):
        return "ja" if value else "nein"
    return str(value)


def distribution(answer: dict) -> dict[str, float]:
    """The probability of every possible answer, from one answer in the System One format."""
    if answer["type"] == "noul":
        return {"ja": answer["noul"], "nein": 1 - answer["noul"]}
    if answer["type"] == "score":
        return {answer["legend"][index]: p for index, p in answer["probabilities"].items()}
    return dict(answer["probabilities"])


def decision_rows(case: dict, probabilities: dict | None, seconds: float, problem: str = "") -> list[dict]:
    """One row per question of a case. `probabilities` maps each question to its distribution."""
    rows = []
    for name, question in case["questions"].items():
        chances = (probabilities or {}).get(name) or {}
        answer = max(chances, key=chances.get) if chances else ""
        rows.append(
            {
                "id": case["id"],
                "question": name,
                "type": question["type"],
                "gold": case["gold"][name],
                "answer": answer,
                "confidence": chances[answer] if chances else None,
                "probabilities": json.dumps(chances, ensure_ascii=False),
                "problem": problem if not chances else "",
                "seconds": round(seconds, 3),
                "state_chars": case["state_chars"],
                "cut": case["cut"],
            }
        )
    return rows


def save(rows: list[dict], way: str, split: str, args) -> None:
    """Write the rows of one way and one split to a local folder, to the Hub, or to both."""
    from datasets import Dataset

    data = Dataset.from_list(rows)
    if args.out:
        path = Path(args.out) / way / f"{split}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_parquet(str(path))
        print(f"    saved {len(rows):,} rows to {path}", flush=True)
    if args.answers:
        data.push_to_hub(args.answers, config_name=way, split=split, private=args.private)
        print(f"    pushed {len(rows):,} rows to {args.answers}, config {way}, split {split}", flush=True)


def run_way(way: str, model_id: str, decide, load_seconds: float, args) -> None:
    """Send every case of every split through one system and save the answers."""
    import torch

    for split in SPLITS:
        cases = load_cases(args.repo, split, args.limit)
        if split == SPLITS[0]:
            # One decision that is not counted. The first call on a GPU is slower than the rest.
            decide(cases[0]["state"], cases[0]["questions"])
        print(f"\n{way}, {split}: {len(cases):,} court cases", flush=True)
        rows, failed, started = [], 0, time.time()
        for number, case in enumerate(cases, start=1):
            start = time.time()
            try:
                answers = decide(case["state"], case["questions"])
                chances = {name: distribution(answer) for name, answer in answers.items()}
                rows += decision_rows(case, chances, time.time() - start)
            except Exception as error:
                failed += 1
                rows += decision_rows(case, None, time.time() - start, f"{type(error).__name__}: {str(error)[:200]}")
            if number % 100 == 0 or number == len(cases):
                elapsed = time.time() - started
                print(f"    {number:,} of {len(cases):,} cases, {elapsed / number:.2f} seconds per case", flush=True)
        if failed:
            print(f"    {failed} cases got no answer, see the column problem", flush=True)
        save(rows, way, split, args)

    summary = {"way": way, "model": model_id, "load_seconds": round(load_seconds)}
    if torch.cuda.is_available():
        summary["gpu"] = torch.cuda.get_device_name(0)
        summary["gpu_memory_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    print(f"\nsummary: {json.dumps(summary)}", flush=True)


def way_pipeline(args) -> None:
    """Way 2: a plain chat model, read through the Transformers decision pipeline."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"loading {args.plain_model} on {device}, the first time includes the download", flush=True)
    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.plain_model)
    model = AutoModelForCausalLM.from_pretrained(args.plain_model, dtype=dtype)
    pipe = pipeline("decision", model=model, tokenizer=tokenizer, device=device)
    load_seconds = time.time() - start

    def decide(state: str, questions: dict) -> dict:
        return pipe({"state": state, "questions": questions})

    run_way("pipeline", args.plain_model, decide, load_seconds, args)


def way_strands(args) -> None:
    """Way 3: a decision model, through its own package."""
    import torch
    from strands_decider.core import Request
    from strands_decider.decision import load_decision_engine

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {args.decision_model} on {device}, the first time includes the download", flush=True)
    start = time.time()
    engine = load_decision_engine(args.decision_model, device=device)
    load_seconds = time.time() - start

    def decide(state: str, questions: dict) -> dict:
        request = Request.model_validate({"state": state, "questions": questions})
        return engine.evaluate(request).model_dump(exclude_none=True)["answers"]

    run_way("strands", args.decision_model, decide, load_seconds, args)


WAYS = {"pipeline": way_pipeline, "strands": way_strands}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", required=True, help="your dataset from chapter 2, YOUR_NAME/swiss-german-decisions")
    parser.add_argument("--answers", help="dataset repo for the answers, YOUR_NAME/swiss-german-decisions-answers")
    parser.add_argument("--out", help="local folder for the answers, as well as or instead of --answers")
    parser.add_argument("--private", action="store_true", help="create the answers repo as private")
    parser.add_argument("--limit", type=int, help="only the first cases of each split, for a trial run")
    parser.add_argument("--way", choices=WAYS, help="run only this way, the default is both, one after the other")
    parser.add_argument("--plain-model", default=PLAIN_MODEL, help="chat model for way 2")
    parser.add_argument("--decision-model", default=DECISION_MODEL, help="decision model for way 3")
    args = parser.parse_args()
    if not args.answers and not args.out:
        parser.error("give --answers, --out or both, otherwise the answers are lost")

    if args.way:
        WAYS[args.way](args)
        return

    if args.answers:
        # Create the repo for the answers now. A token that may not write
        # fails here, and not after half an hour on a GPU.
        from huggingface_hub import create_repo

        url = create_repo(args.answers, repo_type="dataset", private=args.private, exist_ok=True)
        print(f"answers go to {url}", flush=True)

    # Each way runs in its own process. Either model takes about 16 GB of GPU
    # memory, so the first has to be gone before the second loads.
    environment = {**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    failed = []
    for way in WAYS:
        print(f"\n===== way: {way} =====", flush=True)
        command = [sys.executable, __file__, "--way", way] + sys.argv[1:]
        if subprocess.run(command, env=environment).returncode != 0:
            failed.append(way)
            print(f"way {way} ended with an error, see the lines above", flush=True)
    print("\ndone" if not failed else f"\ndone, with errors in: {', '.join(failed)}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
