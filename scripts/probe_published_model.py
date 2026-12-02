# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "unsloth",
#     "datasets>=4",
# ]
# ///
"""Before chapter 6, not on the tutorial path: does the model of chapter 5 load from the Hub?

Chapter 5 publishes a trained decision model: an adapter and a decision head on a
base model. This probe loads it from its model repo in a fresh process, through
Unsloth, as the model card says. It decides the first court cases of the split
test and compares every answer with the one that the training Job pushed to the
answers repo.

Run it once as a Job. It needs no access token when the three repos are public:

    hf jobs uv run --flavor a10g-small --timeout 20m scripts/probe_published_model.py \\
        --model-repo YOUR_NAME/swiss-german-decisions-qwen3.5-0.8b \\
        --repo YOUR_NAME/swiss-german-decisions \\
        --answers YOUR_NAME/swiss-german-decisions-answers

The same command with --flavor cpu-upgrade shows whether the model also runs
without a GPU. A step that fails is a finding, so the script ends without an
error either way. At the end it prints a report between two PROBE REPORT lines.
That report is all that is needed from the run.
"""

import argparse
import json
import time

CONFIG = "swiss_de"
WAY = "trained"  # the config that scripts/train_and_publish.py writes
MAX_STATE_CHARS = 25_000  # the cut of chapters 4 and 5


def short(error: Exception) -> str:
    lines = [line for line in str(error).strip().splitlines() if line.strip()]
    return f"{type(error).__name__}: {lines[-1][:400] if lines else ''}"


def readable(answer: dict) -> dict[str, float]:
    """The probability of every allowed answer, as scripts/train_and_publish.py stores it."""
    if answer["type"] == "noul":
        return {"ja": answer["noul"], "nein": 1 - answer["noul"]}
    return dict(answer["probabilities"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model-repo", required=True, help="the published model, YOUR_NAME/swiss-german-decisions-qwen3.5-0.8b, or a local folder")
    parser.add_argument("--repo", required=True, help="your dataset from chapter 2, YOUR_NAME/swiss-german-decisions")
    parser.add_argument("--answers", help="your answers repo, to compare with the answers of the training Job")
    parser.add_argument("--folder", help="a local folder with the answers, instead of --answers")
    parser.add_argument("--limit", type=int, default=50, help="court cases of the split test to decide")
    args = parser.parse_args()
    report = {"model_repo": args.model_repo}

    def note(**values) -> None:
        report.update(values)
        for key, value in values.items():
            print(f"    {key}: {json.dumps(value, ensure_ascii=False, default=str)[:600]}", flush=True)

    # 1. What the repo holds.
    print("\n===== step 1: the files of the model repo =====", flush=True)
    try:
        from pathlib import Path

        if Path(args.model_repo).is_dir():
            note(files=sorted(path.name for path in Path(args.model_repo).iterdir()))
        else:
            from huggingface_hub import list_repo_files

            note(files=sorted(list_repo_files(args.model_repo)))
    except Exception as error:
        note(files_problem=short(error))

    # 2. Load it as the model card says.
    print("\n===== step 2: load the model through Unsloth =====", flush=True)
    model = tokenizer = None
    try:
        import unsloth  # noqa: F401  Unsloth asks to be imported before Transformers.

        try:
            from unsloth import FastDecisionModel

            note(import_from="unsloth")
        except ImportError:  # on a machine without a GPU the class is only found here
            from unsloth.models.decision import FastDecisionModel

            note(import_from="unsloth.models.decision")
        import torch

        gpu = torch.cuda.is_available()
        note(unsloth=getattr(unsloth, "__version__", "unknown"), hardware=torch.cuda.get_device_name(0) if gpu else "a CPU")
        start = time.time()
        model, tokenizer = FastDecisionModel.from_pretrained(args.model_repo)
        FastDecisionModel.for_inference(model)
        note(loads=True, load_seconds=round(time.time() - start), parameters=sum(p.numel() for p in model.parameters()))
    except Exception as error:
        note(loads=False, load_problem=short(error))

    # 3. Decide court cases and compare with the answers of the training Job.
    if model is not None:
        print("\n===== step 3: decide court cases of the split test =====", flush=True)
        try:
            from datasets import load_dataset

            data = load_dataset(args.repo, CONFIG, split="test")
            data = data.select(range(min(args.limit, len(data))))
            pushed = {}
            try:
                if args.folder:
                    rows = load_dataset("parquet", data_files=f"{args.folder}/{WAY}/test.parquet", split="train")
                elif args.answers:
                    rows = load_dataset(args.answers, WAY, split="test")
                else:
                    rows = []
                pushed = {(row["id"], row["question"]): row for row in rows}
                note(pushed_rows=len(pushed))
            except Exception as error:
                note(pushed_problem=short(error))

            right, compared, differ, largest, seconds = {}, 0, [], 0.0, []
            first = None
            for row in data:
                questions, gold = json.loads(row["questions"]), json.loads(row["gold"])
                start = time.time()
                answers = FastDecisionModel.predict(model, tokenizer, row["state"][:MAX_STATE_CHARS], questions)
                seconds.append(time.time() - start)
                first = first or answers
                for name in questions:
                    chances = readable(answers[name])
                    answer = max(chances, key=chances.get)
                    truth = ("ja" if gold[name] else "nein") if isinstance(gold[name], bool) else str(gold[name])
                    right[name] = right.get(name, 0) + int(answer == truth)
                    before = pushed.get((row["id"], name))
                    if before:
                        compared += 1
                        theirs = json.loads(before["probabilities"])
                        largest = max([largest] + [abs(chance - theirs.get(option, 0.0)) for option, chance in chances.items()])
                        if answer != before["answer"]:
                            differ.append({"id": row["id"], "question": name, "now": answer, "pushed": before["answer"]})
            note(
                decided=len(data),
                right=right,
                seconds_per_case_first=round(seconds[0], 3),
                seconds_per_case_rest=round(sum(seconds[1:]) / max(len(seconds) - 1, 1), 3),
                compared_decisions=compared,
                answers_that_differ=len(differ),
                differ=differ[:10],
                largest_difference_of_a_probability=round(largest, 4),
                first_answer=first,
            )
            if gpu:
                note(gpu_memory_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        except Exception as error:
            note(decide_problem=short(error))

    print("\n===== PROBE REPORT START =====")
    print(json.dumps(report, ensure_ascii=False, default=str, indent=1))
    print("===== PROBE REPORT END =====", flush=True)


if __name__ == "__main__":
    main()
