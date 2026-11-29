# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "unsloth",
#     "datasets",
# ]
# ///
"""Teaser, Job 2: train the small model for a few minutes, then decide the same 100 court cases.

The model is the one of Job 1, Qwen3.5 with 0.8 billion parameters. Unsloth
turns it into a decision model and trains it on 800 court cases with their
correct answers: 100 steps of 8 cases. That is fine-tuning: the model keeps
what it knows, and a small set of added parameters learns the task.

Run it as a Job, from the repository root:

    hf jobs uv run --flavor a10g-small --timeout 30m scripts/teaser_train.py

The Job needs no access token. The dataset and the model are public, and
nothing is uploaded. The trained model is gone when the Job ends. The result
is at the end of the log.

A Job receives only this one file. That is why the helpers at the top are
copies of the ones in scripts/teaser_before.py.
"""

import argparse
import json
import re
import sys
import tempfile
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

STEPS = 100
CASES_PER_STEP = 8
MAX_TOKENS = 4096  # per court case in training
SEED = 3407


# ----- the same helpers as in scripts/teaser_before.py -----


def load_rows(repo: str, split: str, count: int) -> list[dict]:
    """Rows of the dataset, the same ones in the same order in every run."""
    from datasets import load_dataset

    data = load_dataset(repo, CONFIG, split=split).shuffle(seed=7)
    return [dict(row) for row in data.select(range(min(count, len(data))))]


def load_cases(repo: str, split: str, count: int) -> list[dict]:
    """The same court cases in the same order, in all three scripts of the teaser."""
    cases = []
    for row in load_rows(repo, split, count):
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


# ----- training and deciding with Unsloth -----


def read(decision: dict, questions: dict) -> tuple[dict, dict]:
    """The answer to every question, and its probabilities as text."""
    answers, shown = {}, {}
    for name in questions:
        entry = decision[name]
        answers[name] = entry["answer"]
        chances = {{"true": "yes", "false": "no"}.get(option, option): chance for option, chance in entry["probabilities"].items()}
        shown[name] = f"{spread(chances)}  ->  {say(answers[name])}"
    return answers, shown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=DATASET, help="the dataset with the court cases")
    parser.add_argument("--model", default=MODEL, help="a plain chat model that Unsloth can load")
    parser.add_argument("--steps", type=int, default=STEPS, help="training steps of 8 court cases each")
    parser.add_argument("--limit", type=int, default=CASES, help="court cases to decide after the training")
    parser.add_argument("--max-length", type=int, default=MAX_TOKENS, help="tokens per court case in training")
    args = parser.parse_args()

    import unsloth  # noqa: F401  Unsloth asks to be imported before Transformers.

    try:
        from unsloth import DecisionTrainer, FastDecisionModel
    except ImportError:  # on a machine without a GPU the two classes are only found here
        from unsloth.models.decision import DecisionTrainer, FastDecisionModel
    import torch
    from transformers import PrinterCallback, TrainerCallback, TrainingArguments, set_seed

    gpu = torch.cuda.is_available()
    hardware = torch.cuda.get_device_name(0) if gpu else "a CPU"
    print(f"Model: {args.model}, on {hardware}", flush=True)
    if not gpu:
        print("No GPU was found, so this will be slow.", flush=True)

    # 1. Load the plain model as a decision model, and add the small set of parameters that is trained.
    set_seed(SEED)
    model, tokenizer = FastDecisionModel.from_pretrained(
        model_name=args.model, max_seq_length=args.max_length, load_in_4bit=False
    )
    model = FastDecisionModel.get_peft_model(model, r=16, lora_alpha=16, random_state=SEED)
    total = sum(parameter.numel() for parameter in model.parameters())
    trained = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    # 2. The training data: court cases with their questions and the correct answers.
    rows = load_rows(args.repo, "train", args.steps * CASES_PER_STEP)
    items, built = FastDecisionModel.build_dataset(rows, tokenizer, model)
    if not items:
        sys.exit(f"Unsloth built no training items: {built}")
    print(f"\nTraining: {args.steps} steps of {CASES_PER_STEP} court cases, {len(rows)} cases from the split train")
    print(f"    {trained / 1e6:.0f} million of {total / 1e6:.0f} million parameters are trained", flush=True)

    # 3. Train.
    class Progress(TrainerCallback):
        def on_log(self, arguments, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                minutes = (time.time() - start) / 60
                print(f"    step {state.global_step:>3} of {args.steps}, loss {logs['loss']:.3f}, {minutes:.1f} minutes", flush=True)

    arguments = TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=CASES_PER_STEP // 2,
        warmup_steps=min(10, args.steps // 10),
        max_steps=args.steps,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        bf16=gpu and torch.cuda.is_bf16_supported(),
        fp16=gpu and not torch.cuda.is_bf16_supported(),
        logging_steps=max(1, min(25, args.steps // 4)),
        disable_tqdm=True,
        save_strategy="no",
        output_dir=tempfile.mkdtemp(prefix="teaser-"),
        report_to="none",
        seed=SEED,
    )
    trainer = DecisionTrainer(model=model, processing_class=tokenizer, train_dataset=items, args=arguments)
    trainer.remove_callback(PrinterCallback)  # the lines of Progress replace its output
    trainer.add_callback(Progress())
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    train_minutes = (time.time() - start) / 60
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]

    # 4. Decide the same court cases as Job 1 and the LLM.
    FastDecisionModel.for_inference(model)
    cases = load_cases(args.repo, SPLIT, args.limit)
    print(f"\n{len(cases)} court cases from {args.repo}, split {SPLIT}", flush=True)
    answers = {name: [] for name in cases[0]["questions"]}
    failed = 0
    example, example_shown = example_of(cases), {}
    start = time.time()
    for number, case in enumerate(cases, start=1):
        try:
            decision = FastDecisionModel.predict(model, tokenizer, case["state"], case["questions"])
            given, shown = read(decision, case["questions"])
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

    notes = [f"training took {train_minutes:.1f} minutes, {train_minutes * 60 / args.steps:.2f} seconds per step"]
    if losses:
        notes.append(f"loss {losses[0]:.3f} at the first report, {losses[-1]:.3f} at the last")
    notes.append(f"{seconds / len(cases):.2f} seconds per court case")
    if gpu:
        notes.append(f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB of GPU memory at the peak")
    if failed:
        notes.append(f"{failed} court cases got no answer, they count as wrong")
    title = f"{args.model} after {args.steps} steps of training on {len(rows)} court cases, on {hardware}"
    report(title, cases, answers, notes)


if __name__ == "__main__":
    main()
