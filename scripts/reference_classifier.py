# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "transformers",
#     "torch",
#     "accelerate",
#     "datasets>=4",
# ]
# ///
"""Not used by the tutorial: a plain classifier on the court cases of chapter 5.

Chapter 5 trains a small decision model on the 4,000 training court cases. This
script trains a plain classifier on the same court cases: mmBERT base with 0.31
billion parameters, one model per question, each with a fixed set of answers. It
was run once, on 2 December 2026. Chapter 5 leaves the comparison out, because a
classifier against a decision model is a topic of its own. The script and its
answers are kept for that topic.

    hf jobs uv run --detach --flavor a10g-small --timeout 90m --secrets HF_TOKEN \\
        scripts/reference_classifier.py --repo YOUR_NAME/swiss-german-decisions \\
        --answers YOUR_NAME/swiss-german-decisions-answers

The settings are those of scripts/explore_chapter5.py: two passes, 8 court cases
per training step, a constant learning rate of 3e-5. The classifier decides the
split calibration after each pass and the split test once, at the end. Its
answers go to the answers repo as the config "classifier", in the format of
scripts/evaluate_gpu.py, so that scripts/score.py can read them.

A Job receives only this one file. That is why some helpers are copies of the
ones in scripts/evaluate_gpu.py.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

CONFIG = "swiss_de"
MODEL = "jhu-clsp/mmBERT-base"
WAY = "classifier"  # the name of the config in the answers repo
MAX_STATE_CHARS = 25_000  # longer court cases are cut here, as everywhere in the tutorial
MAX_TOKENS = 4096  # per court case
CASES_PER_STEP = 8
LEARNING_RATE = 3e-5
SEED = 3407
PLAIN = {"law_area": "area of law", "approved": "appeal approved"}


def label(value) -> str:
    """Answers as text. Yes and no are written as ja and nein, as in chapters 3 and 4."""
    if isinstance(value, bool):
        return "ja" if value else "nein"
    return str(value)


def say(value: str) -> str:
    return {"ja": "yes", "nein": "no"}.get(value, value)


def load_cases(repo: str, split: str, limit: int | None = None, shuffled: bool = False) -> list[dict]:
    """The court cases of one split, with the state cut to the common length."""
    from datasets import load_dataset

    data = load_dataset(repo, CONFIG, split=split)
    if shuffled:
        data = data.shuffle(seed=7)  # the order of the exploration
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


def decision_rows(cases: list[dict], chances: dict[str, list[dict]], seconds: float, hardware: str) -> list[dict]:
    """One row per question of a case. `chances` maps each question to one distribution per case."""
    rows = []
    for position, case in enumerate(cases):
        for name, question in case["questions"].items():
            distribution = chances[name][position]
            answer = max(distribution, key=distribution.get)
            rows.append(
                {
                    "id": case["id"],
                    "question": name,
                    "type": question["type"],
                    "gold": case["gold"][name],
                    "answer": answer,
                    "confidence": distribution[answer],
                    "probabilities": json.dumps(distribution, ensure_ascii=False),
                    "problem": "",
                    "seconds": round(seconds, 3),
                    "state_chars": case["state_chars"],
                    "cut": case["cut"],
                    "hardware": hardware,
                }
            )
    return rows


def right(cases: list[dict], chances: list[dict], name: str) -> int:
    return sum(max(distribution, key=distribution.get) == case["gold"][name] for case, distribution in zip(cases, chances))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", required=True, help="your dataset from chapter 2, YOUR_NAME/swiss-german-decisions")
    parser.add_argument("--answers", help="dataset repo for the answers, YOUR_NAME/swiss-german-decisions-answers")
    parser.add_argument("--out", help="local folder for the answers, as well as or instead of --answers")
    parser.add_argument("--private", action="store_true", help="create the answers repo as private")
    parser.add_argument("--model", default=MODEL, help="an encoder model that Transformers can load as a classifier")
    parser.add_argument("--cases", type=int, default=4000, help="training court cases")
    parser.add_argument("--passes", type=int, default=2, help="passes over the training court cases")
    parser.add_argument("--limit", type=int, help="only the first court cases of each split, for a trial run")
    parser.add_argument("--max-length", type=int, default=MAX_TOKENS, help="tokens per court case")
    args = parser.parse_args()
    if not args.answers and not args.out:
        parser.error("give --answers, --out or both, otherwise the answers are lost")
    if args.cases % CASES_PER_STEP or args.cases < CASES_PER_STEP or args.passes < 1:
        parser.error(f"--cases has to be a multiple of {CASES_PER_STEP}, and --passes at least 1")

    if args.answers:
        # Create the repo for the answers now. An access token that may not write fails here, and not after the training.
        from huggingface_hub import create_repo

        url = create_repo(args.answers, repo_type="dataset", private=args.private, exist_ok=True)
        print(f"answers go to {url}", flush=True)

    import torch
    import transformers
    from datasets import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    gpu = torch.cuda.is_available()
    device = "cuda" if gpu else "cpu"
    hardware = torch.cuda.get_device_name(0) if gpu else "a CPU"
    training = load_cases(args.repo, "train", args.cases, shuffled=True)
    splits = {split: load_cases(args.repo, split, args.limit) for split in ("calibration", "test")}
    if len(training) < args.cases:
        sys.exit(f"The split train of {args.repo} has only {len(training):,} court cases, --cases asks for {args.cases:,}.")
    per_pass = len(training) // CASES_PER_STEP
    steps = per_pass * args.passes
    print(f"Model: {args.model}, on {hardware}, Transformers {transformers.__version__}")
    print(
        f"{len(training):,} training court cases, {len(splits['calibration']):,} of the split calibration "
        f"and {len(splits['test']):,} of the split test, from {args.repo}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    collator = DataCollatorWithPadding(tokenizer)

    def encode(cases: list[dict]) -> list[dict]:
        encoded = tokenizer([case["state"] for case in cases], truncation=True, max_length=args.max_length)
        return [{"input_ids": ids, "attention_mask": mask} for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"])]

    inputs = {"train": encode(training), **{split: encode(cases) for split, cases in splits.items()}}
    questions = training[0]["questions"]
    # chances[split][question] holds one distribution per case, counts[question][pass] the right answers on calibration.
    chances = {split: {} for split in splits}
    counts = {name: {} for name in questions}
    timing = {"training": 0.0, "deciding": 0.0, "decided": 0, "parameters": 0, "peak": 0.0}

    for name, question in questions.items():
        # A classifier has a fixed set of answers: the options of a choice, or ja and nein.
        labels = list(question["criteria"]) if question["type"] == "choice" else ["nein", "ja"]
        print(f"\n===== {PLAIN.get(name, name)}: a classifier with {len(labels)} answers =====", flush=True)
        set_seed(SEED)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(labels))
        timing["parameters"] = sum(parameter.numel() for parameter in model.parameters())
        train_set = Dataset.from_list(
            [{**entry, "label": labels.index(case["gold"][name])} for entry, case in zip(inputs["train"], training)]
        )

        def decide(split: str, model=model, labels=labels) -> list[dict]:
            """One distribution per case of a split. The longest cases come together, so that a batch wastes little."""
            entries = inputs[split]
            start = time.time()
            was_training = model.training
            model.eval()
            order = sorted(range(len(entries)), key=lambda position: len(entries[position]["input_ids"]))
            decided = [None] * len(entries)
            with torch.no_grad():
                for begin in range(0, len(order), 16):
                    picked = order[begin : begin + 16]
                    batch = collator([entries[position] for position in picked]).to(device)
                    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=gpu):
                        logits = model(**batch).logits
                    for position, row in zip(picked, torch.softmax(logits.float(), dim=-1).cpu().tolist()):
                        decided[position] = dict(zip(labels, row))
            model.train(was_training)
            timing["deciding"] += time.time() - start
            timing["decided"] += len(entries)
            return decided

        def after_pass(number: int, name=name) -> None:
            decided = decide("calibration")
            counts[name][number] = right(splits["calibration"], decided, name)
            chances["calibration"][name] = decided
            print(f"    after pass {number} of {args.passes}: {counts[name][number]:,} of {len(decided):,} right on the split calibration", flush=True)

        class Progress(TrainerCallback):
            def __init__(self):
                self.measured = 0

            def on_log(self, arguments, state, control, logs=None, **kwargs):
                if logs and "loss" in logs:
                    minutes = (time.time() - start - (timing["deciding"] - before)) / 60
                    print(f"    training step {state.global_step:>5,} of {steps:,}, {minutes:.1f} minutes", flush=True)

            def on_step_begin(self, arguments, state, control, **kwargs):
                # A pass is complete when the next training step begins.
                done = state.global_step // per_pass
                if done > self.measured and state.global_step % per_pass == 0:
                    self.measured = done
                    after_pass(done)

        arguments = TrainingArguments(
            per_device_train_batch_size=4,
            gradient_accumulation_steps=CASES_PER_STEP // 4,
            warmup_steps=min(10, steps // 10),
            max_steps=steps,
            learning_rate=LEARNING_RATE,
            lr_scheduler_type="constant_with_warmup",
            weight_decay=0.01,
            bf16=gpu,
            logging_steps=max(1, min(50, steps // 4)),
            disable_tqdm=True,
            save_strategy="no",
            output_dir=str(Path(args.out or ".") / "outputs" / name),
            report_to="none",
            seed=SEED,
        )
        trainer = Trainer(model=model, args=arguments, train_dataset=train_set, data_collator=collator)
        from transformers import PrinterCallback

        trainer.remove_callback(PrinterCallback)  # the lines of Progress replace its output
        trainer.add_callback(Progress())
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        before, start = timing["deciding"], time.time()
        trainer.train()
        timing["training"] += time.time() - start - (timing["deciding"] - before)
        after_pass(args.passes)
        chances["test"][name] = decide("test")
        print(f"    the split test: {right(splits['test'], chances['test'][name], name):,} of {len(splits['test']):,} right", flush=True)
        if gpu:
            timing["peak"] = max(timing["peak"], torch.cuda.max_memory_allocated() / 1e9)
        del trainer, model
        if gpu:
            torch.cuda.empty_cache()

    seconds = timing["deciding"] / max(timing["decided"], 1) * len(questions)
    problems = []
    print("\n===== the uploads =====", flush=True)
    for split, cases in splits.items():
        rows = decision_rows(cases, chances[split], seconds, hardware)
        data = Dataset.from_list(rows)
        if args.out:
            path = Path(args.out) / "answers" / WAY / f"{split}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            data.to_parquet(str(path))
            print(f"    saved {len(rows):,} rows to {path}", flush=True)
        if args.answers:
            try:
                data.push_to_hub(args.answers, config_name=WAY, split=split, private=args.private)
                print(f"    pushed {len(rows):,} rows to {args.answers}, config {WAY}, split {split}", flush=True)
            except Exception as error:
                problems.append(f"the answers of the split {split} were not pushed ({type(error).__name__})")

    print("\n===== CLASSIFIER RESULT =====")
    print(
        f"{args.model}, one model per question, after {steps:,} training steps each: {args.passes} passes over "
        f"{len(training):,} court cases, on {hardware}"
    )
    cases = splits["calibration"]
    print(f"\nThe split calibration, {len(cases):,} court cases")
    print(f"    {'':<18}" + "".join(f"{'after pass ' + str(number):<16}" for number in range(1, args.passes + 1)) + "always the same answer")
    for name in questions:
        most, count = Counter(case["gold"][name] for case in cases).most_common(1)[0]
        cells = "".join(f"{counts[name][number]:,} of {len(cases):,}".ljust(16) for number in range(1, args.passes + 1))
        print(f"    {PLAIN.get(name, name):<18}{cells}{count:,} of {len(cases):,} ({say(most)})")
    cases = splits["test"]
    print(f"\nThe split test, {len(cases):,} court cases")
    print(f"    {'':<18}{'right':<16}always the same answer")
    for name in questions:
        most, count = Counter(case["gold"][name] for case in cases).most_common(1)[0]
        cell = f"{right(cases, chances['test'][name], name):,} of {len(cases):,}"
        print(f"    {PLAIN.get(name, name):<18}{cell:<16}{count:,} of {len(cases):,} ({say(most)})")
    print()
    print(f"    {len(questions)} models of {timing['parameters'] / 1e9:.2f} billion parameters each")
    print(f"    the training took {timing['training'] / 60:.1f} minutes for all of them")
    print(f"    {seconds:.3f} seconds per court case when the models decide")
    if gpu:
        print(f"    {timing['peak']:.1f} GB of GPU memory at the peak")
    print("===== END =====", flush=True)
    print("\ndone" if not problems else f"\ndone, with errors: {', '.join(problems)}", flush=True)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
