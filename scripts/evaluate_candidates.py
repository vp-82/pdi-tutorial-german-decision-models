# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "datasets>=4",
#     "huggingface_hub>=1.0",
# ]
# ///
"""Chapter 4, section 6: answer the court cases with other, smaller decision models.

Strands Decider is one decision model of many. This script runs a list of
smaller ones over the same court cases, with the same cut and the same
row format as scripts/evaluate_gpu.py, so that scripts/compare_models.py
can put them next to the three ways of chapter 4.

Run it as a Job, from the repository root. First a trial with five cases:

    hf jobs uv run --flavor a10g-large --timeout 30m \
        scripts/evaluate_candidates.py --repo YOUR_NAME/swiss-german-decisions --limit 5

Then the full run, with a token that may write to the answers repo:

    hf jobs uv run --flavor a10g-large --timeout 90m --secrets HF_TOKEN \
        scripts/evaluate_candidates.py --repo YOUR_NAME/swiss-german-decisions \
        --answers YOUR_NAME/swiss-german-decisions-answers

Every model runs in its own process and its own environment, because the
models pin different versions of the same libraries. Most of them bring
their own code from their repo. That code never sees your token: this
script loads the cases and pushes the answers itself, and starts each
model without the token.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CONFIG = "swiss_de"
SPLITS = ["calibration", "test"]
MAX_STATE_CHARS = 25_000  # the same cut as in scripts/evaluate_gpu.py

# What each family asks for on its model card, on 25 November 2026.
VELA = ["torch", "transformers==5.17.0", "safetensors", "tokenizers", "numpy", "huggingface_hub"]
LIQUID = ["torch", "torchvision", "transformers>=5.15", "pillow", "soundfile", "accelerate"]
D3 = ["torch", "torchvision", "transformers==5.17.0", "pillow", "opencv-python-headless", "safetensors", "accelerate"]
PPLX = [
    "torch==2.14.0",
    "torchvision==0.29.0",
    "transformers==5.17.0",
    "safetensors==0.8.0",
    "pillow==12.3.0",
    "huggingface-hub==1.31.0",
]
PLAIN = ["torch", "transformers>=5.23", "accelerate"]

# name: the repo, how it is loaded, the number type on a GPU, and what to install.
CANDIDATES = {
    "vela-pico-150m": {"repo": "vllm-sr/vela3.1-pico-150m", "loader": "vela", "requires": VELA},
    "vela-pico-380m": {"repo": "vllm-sr/vela3.1-pico-380m", "loader": "vela", "requires": VELA},
    "d1-omni-600m": {"repo": "LiquidAI/d1-omni-600M", "loader": "automodel", "dtype": "float16", "requires": LIQUID},
    "d3-lite": {"repo": "vllm-sr/d3-lite", "loader": "automodel-named", "requires": D3},
    "d1-2b": {"repo": "LiquidAI/d1-2B", "loader": "automodel", "dtype": "bfloat16", "requires": LIQUID},
    "pplx-flash": {"repo": "perplexity-ai/pplx-decider-flash-v1.2", "loader": "pplx", "requires": PPLX},
}
REQUIRES = {"vela": VELA, "automodel": LIQUID, "automodel-named": D3, "pplx": PPLX, "pipeline": PLAIN}


def label(value) -> str:
    """Answers as text. Yes and no are written as ja and nein."""
    if isinstance(value, bool):
        return "ja" if value else "nein"
    return str(value)


def load_cases(repo: str, split: str, limit: int | None) -> list[dict]:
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


def distribution(answer, question: dict) -> dict[str, float]:
    """The probability of every possible answer. Raises if the model gave none."""
    if question["type"] == "noul":
        yes = float(answer["noul"])
        return {"ja": yes, "nein": 1 - yes}
    chances = answer["probabilities"]
    if isinstance(chances, list):
        chances = dict(zip(question["criteria"], chances))
    return {str(option): float(p) for option, p in chances.items()}


def decision_rows(case: dict, chances: dict | None, seconds: float, hardware: str, problem: str = "") -> list[dict]:
    """One row per question of a case, in the format of scripts/evaluate_gpu.py."""
    rows = []
    for name, question in case["questions"].items():
        options = (chances or {}).get(name) or {}
        answer = max(options, key=options.get) if options else ""
        rows.append(
            {
                "id": case["id"],
                "question": name,
                "type": question["type"],
                "gold": case["gold"][name],
                "answer": answer,
                "confidence": options[answer] if options else None,
                "probabilities": json.dumps(options, ensure_ascii=False),
                "problem": problem if not options else "",
                "seconds": round(seconds, 3),
                "state_chars": case["state_chars"],
                "cut": case["cut"],
                "hardware": hardware,
            }
        )
    return rows


# ----- the part that runs once per model, in its own environment and without the token -----


def load_vela(repo: str, dtype: str | None):
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo)
    sys.path.insert(0, path)
    from vela3_encoder import Vela3Encoder

    model = Vela3Encoder.load(path)
    return lambda state, questions: model.system_one(state, questions)["answers"]


def load_automodel(repo: str, dtype: str | None, named: bool = False):
    import torch
    from transformers import AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    options = {"trust_remote_code": True}
    if dtype and device == "cuda":
        options["dtype"] = getattr(torch, dtype)
    model = AutoModel.from_pretrained(repo, **options).to(device)

    def decide(state: str, questions: dict) -> dict:
        # Some models take the state and the questions only by name.
        result = model.system_one(state=state, questions=questions) if named else model.system_one(state, questions)
        return result.get("answers", result)

    return decide


def load_automodel_named(repo: str, dtype: str | None):
    return load_automodel(repo, dtype, named=True)


def load_pplx(repo: str, dtype: str | None):
    import torch
    from huggingface_hub import snapshot_download

    checkpoint = Path(snapshot_download(repo))
    sys.path.insert(0, str(checkpoint / "source" / "src"))
    from pplx_decider import Decider

    decider = Decider.from_pretrained(checkpoint, device="cuda" if torch.cuda.is_available() else "cpu")
    return lambda state, questions: decider.decide({"state": state, "questions": questions})["answers"]


def load_pipeline(repo: str, dtype: str | None):
    """A plain chat model through the Transformers decision pipeline, as way 2 of chapter 4."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    pipe = pipeline("decision", model=model, tokenizer=tokenizer, device=device)
    return lambda state, questions: pipe({"state": state, "questions": questions})


LOADERS = {
    "vela": load_vela,
    "automodel": load_automodel,
    "automodel-named": load_automodel_named,
    "pplx": load_pplx,
    "pipeline": load_pipeline,
}


def run_candidate(name: str, repo: str, loader: str, dtype: str | None, work: Path) -> None:
    """Load one model, answer the cases that the main process prepared, and write the rows to a file."""
    import torch

    hardware = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"loading {repo} on {hardware}, the first time includes the download", flush=True)
    start = time.time()
    decide = LOADERS[loader](repo, dtype)
    load_seconds = time.time() - start

    warm = False
    for split in SPLITS:
        cases = json.loads((work / f"cases_{split}.json").read_text(encoding="utf-8"))
        if not warm:
            # One decision that is not counted. The first call is slower than the rest.
            decide(cases[0]["state"], cases[0]["questions"])
            warm = True
        print(f"\n{name}, {split}: {len(cases):,} court cases", flush=True)
        rows, failed, started = [], 0, time.time()
        for number, case in enumerate(cases, start=1):
            begin = time.time()
            try:
                answers = decide(case["state"], case["questions"])
                if number == 1:
                    # Shown once per split, to check the form of the answers.
                    print(f"    first answer: {json.dumps(answers, ensure_ascii=False, default=str)[:700]}", flush=True)
                chances = {q: distribution(answers[q], question) for q, question in case["questions"].items()}
                rows += decision_rows(case, chances, time.time() - begin, hardware)
            except Exception as error:
                failed += 1
                problem = f"{type(error).__name__}: {str(error)[:200]}"
                rows += decision_rows(case, None, time.time() - begin, hardware, problem)
                if failed == 1:
                    print(f"    first problem: {problem}", flush=True)
            if number % 100 == 0 or number == len(cases):
                print(f"    {number:,} of {len(cases):,} cases, {(time.time() - started) / number:.2f} seconds per case", flush=True)
        if failed:
            print(f"    {failed} cases got no answer, see the column problem", flush=True)
        target = work / name / f"{split}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")

    summary = {"repo": repo, "hardware": hardware, "load_seconds": round(load_seconds)}
    if torch.cuda.is_available():
        summary["gpu_memory_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    (work / name / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


# ----- the main process: it holds the token, loads the cases and pushes the answers -----


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def outcome(name: str, work: Path) -> dict:
    """What one model achieved on the test split, for the report at the end."""
    rows = read_rows(work / name / "test.jsonl")
    summary_file = work / name / "summary.json"
    result = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}
    if not rows:
        return result
    cases = {row["id"]: row["seconds"] for row in rows}
    result["cases"] = len(cases)
    result["seconds_per_case"] = round(sum(cases.values()) / len(cases), 3)
    result["without_answer"] = sum(1 for row in rows if not row["answer"])
    for question in dict.fromkeys(row["question"] for row in rows):
        selected = [row for row in rows if row["question"] == question]
        result[f"{question}_right"] = round(sum(row["answer"] == row["gold"] for row in selected) / len(selected), 3)
    problems = [row["problem"] for row in rows if row["problem"]]
    if problems:
        result["first_problem"] = problems[0]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", help="your dataset from chapter 2, YOUR_NAME/swiss-german-decisions")
    parser.add_argument("--answers", help="dataset repo for the answers, YOUR_NAME/swiss-german-decisions-answers")
    parser.add_argument("--out", help="local folder for the answers, as well as or instead of --answers")
    parser.add_argument("--private", action="store_true", help="create the answers repo as private")
    parser.add_argument("--limit", type=int, help="only the first cases of each split, for a trial run")
    parser.add_argument("--only", help="run only these models, names separated by commas")
    parser.add_argument("--add", action="append", default=[], help="one more model as NAME=LOADER=REPO, can be repeated")
    parser.add_argument("--minutes", type=int, default=40, help="time limit per model")
    parser.add_argument("--candidate", help="internal: run this one model")
    parser.add_argument("--loader", help="internal")
    parser.add_argument("--model", help="internal")
    parser.add_argument("--dtype", help="internal")
    parser.add_argument("--work", help="internal: the folder shared with the main process")
    args = parser.parse_args()

    if args.candidate:
        run_candidate(args.candidate, args.model, args.loader, args.dtype, Path(args.work))
        return
    if not args.repo:
        parser.error("--repo is required")

    candidates = dict(CANDIDATES)
    for entry in args.add:
        name, loader, repo = entry.split("=", 2)
        candidates[name] = {"repo": repo, "loader": loader, "requires": REQUIRES[loader]}
    if args.only:
        candidates = {name: candidates[name] for name in args.only.split(",")}

    if args.answers:
        from huggingface_hub import create_repo

        url = create_repo(args.answers, repo_type="dataset", private=args.private, exist_ok=True)
        print(f"answers go to {url}", flush=True)

    work = Path(tempfile.mkdtemp(prefix="candidates-"))
    for split in SPLITS:
        cases = load_cases(args.repo, split, args.limit)
        (work / f"cases_{split}.json").write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    print(f"{len(candidates)} models, {' and '.join(SPLITS)} split", flush=True)

    # The models run without the token. Several of them execute code from their own repo.
    environment = {key: value for key, value in os.environ.items() if "TOKEN" not in key.upper()}
    environment["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    report = {}
    for name, candidate in candidates.items():
        print(f"\n===== {name}: {candidate['repo']} =====", flush=True)
        command = ["uv", "run", "--no-project"]
        for requirement in candidate["requires"]:
            command += ["--with", requirement]
        command += ["python", __file__, "--candidate", name, "--model", candidate["repo"]]
        command += ["--loader", candidate["loader"], "--work", str(work)]
        command += ["--dtype", candidate["dtype"]] if candidate.get("dtype") else []
        started = time.time()
        try:
            code = subprocess.run(command, env=environment, timeout=args.minutes * 60).returncode
            status = "done" if code == 0 else f"ended with an error (exit code {code}), see the lines above"
        except subprocess.TimeoutExpired:
            status = f"stopped after {args.minutes} minutes"
        print(f"{name}: {status}", flush=True)
        report[name] = {"status": status, "minutes": round((time.time() - started) / 60, 1), **outcome(name, work)}

        if status == "done":
            from datasets import Dataset

            for split in SPLITS:
                rows = read_rows(work / name / f"{split}.jsonl")
                if not rows:
                    continue
                data = Dataset.from_list(rows)
                if args.out:
                    path = Path(args.out) / name / f"{split}.parquet"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    data.to_parquet(str(path))
                if args.answers:
                    data.push_to_hub(args.answers, config_name=name, split=split, private=args.private)
                    print(f"    pushed {len(rows):,} rows to {args.answers}, config {name}, split {split}", flush=True)

    print("\n===== CANDIDATE REPORT START =====")
    for name, result in report.items():
        print(f"{name}: {json.dumps(result, ensure_ascii=False)}")
    print("===== CANDIDATE REPORT END =====")
    shutil.rmtree(work, ignore_errors=True)
    sys.exit(0 if all(result["status"] == "done" for result in report.values()) else 1)


if __name__ == "__main__":
    main()
