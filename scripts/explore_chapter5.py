# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub"]
# ///
"""Before chapter 5: choose the model and the settings of the chapter by measuring.

This script is not part of the tutorial path. It was run once, and chapter 5
uses what it found. Each run is one Hugging Face Job on an L4 GPU:

    hf jobs uv run --detach --flavor l4x1 --timeout 2h --secrets HF_TOKEN \\
        scripts/explore_chapter5.py --run small \\
        --results YOUR_NAME/swiss-german-decisions-exploration

The runs:

    small            Qwen3.5 with 0.8 billion parameters, the settings of the probe
    small-seed-2     the same with another seed
    small-seed-3     the same with a third seed
    small-low-rate   the same with a learning rate of 2e-5 instead of 2e-4
    large            Qwen3.5 with 2 billion parameters
    classifier       a plain classifier on mmBERT, one model per question

Every run trains on the 4,000 training cases for two passes and measures at
five points on the way: after 800, 2,000, 4,000, 6,000 and 8,000 cases. The
learning rate stays constant, so that each point stands for a run that stops
there. All points are measured on the calibration split. The test split is not
touched here, so that it can give the final number of chapter 5 once.

A run with a decision model also answers the five messages of chapter 1 at the
end. They ask other questions than the court cases.

A second group of runs tests a teaser for the start of the tutorial: a short
training that a reader can watch in a few minutes.

    teaser-a, teaser-b, teaser-c   three identical runs: 100 steps on 800 cases
    teaser-50, teaser-200          the same with 50 and with 200 steps
    small-untrained                the same model without training, read through
                                   the decision pipeline of Transformers

The result of a run is one JSON file in the results repo: runs/NAME.json.
The training runs in a process of its own, without the access token.
"""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

DATASET = "vaclavpechtor/swiss-german-decisions"
CONFIG = "swiss_de"
MAX_STATE_CHARS = 25_000  # the cut of chapter 4
CASES_PER_STEP = 8
CHECKPOINTS = "100,250,500,750,1000"

SMALL = "unsloth/Qwen3.5-0.8B"
RUNS = {
    "small": {"kind": "decider", "model": SMALL, "rate": 2e-4, "seed": 3407},
    "small-seed-2": {"kind": "decider", "model": SMALL, "rate": 2e-4, "seed": 2},
    "small-seed-3": {"kind": "decider", "model": SMALL, "rate": 2e-4, "seed": 3},
    "small-low-rate": {"kind": "decider", "model": SMALL, "rate": 2e-5, "seed": 3407},
    "large": {"kind": "decider", "model": "unsloth/Qwen3.5-2B", "rate": 2e-4, "seed": 3407},
    "classifier": {"kind": "classifier", "model": "jhu-clsp/mmBERT-base", "rate": 3e-5, "seed": 3407},
    "small-untrained": {"kind": "readout", "model": SMALL, "seed": 3407},
}
# The teaser: one short pass with a learning rate that falls to zero, as a reader would run it.
TEASER = {"kind": "decider", "model": SMALL, "rate": 2e-4, "seed": 3407, "schedule": "cosine"}
for _name, _steps in {"teaser-a": 100, "teaser-b": 100, "teaser-c": 100, "teaser-50": 50, "teaser-200": 200}.items():
    RUNS[_name] = {**TEASER, "measure_at": str(_steps), "train_rows": _steps * CASES_PER_STEP}
REQUIREMENTS = {
    "decider": ["unsloth", "datasets"],
    "classifier": ["transformers", "torch", "datasets", "accelerate"],
    "readout": ["transformers>=5.23", "torch", "datasets", "accelerate"],
}

# The questions and the five messages of chapter 1, as in scripts/three_ways_gpu.py.
OTHER_QUESTIONS = {
    "stelle": {
        "type": "choice",
        "instructions": "Welche Stelle ist zuständig?",
        "criteria": {
            "einwohnerdienste": "An- und Abmeldung, Ausweise, Wohnsitz",
            "steueramt": "Steuererklärung, Veranlagung, Steuerrechnungen",
            "tiefbauamt": "Strassen, Beleuchtung, öffentlicher Raum",
            "bewilligungen": "Veranstaltungen und Nutzung des öffentlichen Grunds",
        },
    },
    "dringlichkeit": {
        "type": "score",
        "instructions": "Wie dringend ist das Anliegen?",
        "criteria": ["niedrig", "mittel", "hoch"],
    },
    "beschwerde": {
        "type": "noul",
        "instructions": "Ist die Nachricht eine Beschwerde?",
    },
}
MESSAGES = [
    {
        "state": (
            "Seit drei Tagen ist die Strassenlaterne vor unserem Haus defekt. "
            "Abends ist es stockdunkel, und gestern ist eine ältere Nachbarin gestürzt."
        ),
        "correct": {"stelle": "tiefbauamt", "dringlichkeit": "hoch", "beschwerde": "nein"},
    },
    {
        "state": (
            "Ich ziehe per 1. Februar in Ihre Gemeinde und möchte wissen, "
            "welche Unterlagen ich für die Anmeldung mitbringen muss."
        ),
        "correct": {"stelle": "einwohnerdienste", "dringlichkeit": "niedrig", "beschwerde": "nein"},
    },
    {
        "state": (
            "Das ist jetzt die dritte Mahnung für die Steuerrechnung 2025, die ich längst "
            "bezahlt habe! Ich erwarte umgehend eine Korrektur und eine Entschuldigung."
        ),
        "correct": {"stelle": "steueramt", "dringlichkeit": "hoch", "beschwerde": "ja"},
    },
    {
        "state": (
            "Unser Verein möchte am 14. Juni ein Quartierfest auf dem Schulhausplatz "
            "durchführen. Wo beantragen wir die Bewilligung?"
        ),
        "correct": {"stelle": "bewilligungen", "dringlichkeit": "niedrig", "beschwerde": "nein"},
    },
    {
        "state": (
            "Ich habe meine Steuererklärung am 28. März eingereicht und noch keine "
            "Bestätigung erhalten. Können Sie mir den Eingang bitte bestätigen?"
        ),
        "correct": {"stelle": "steueramt", "dringlichkeit": "mittel", "beschwerde": "nein"},
    },
]


# ----- helpers that both kinds of run share -----


def save(work: Path, result: dict) -> None:
    """Write everything known so far, so that a crash later keeps it."""
    text = json.dumps(result, ensure_ascii=False, default=str, indent=1)
    (work / "result.json").write_text(text, encoding="utf-8")


def short(error: Exception) -> str:
    lines = [line for line in str(error).strip().splitlines() if line.strip()]
    return f"{type(error).__name__}: {lines[-1][:400] if lines else ''}"


def parsed(value):
    return json.loads(value) if isinstance(value, str) else value


def cases(repo: str, split: str, count: int) -> list[dict]:
    """The same cases in the same order in every run."""
    from datasets import load_dataset

    data = load_dataset(repo, CONFIG, split=split).shuffle(seed=7)
    return [dict(row) for row in data.select(range(min(count, len(data))))]


def ranks_first(probabilities: list[float], truths: list[bool]) -> float | None:
    """How often a case that is true gets a higher probability than one that is not. 0.5 is chance."""
    yes = [p for p, truth in zip(probabilities, truths) if truth]
    no = [p for p, truth in zip(probabilities, truths) if not truth]
    if not yes or not no:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in yes for b in no)
    return round(wins / (len(yes) * len(no)), 3)


def score(kind: str, golds: list, answers: list, confidences: list[float], p_true: list[float] | None) -> dict:
    """The numbers of one question at one point of the training."""
    result = {
        "right": round(sum(answer == gold for answer, gold in zip(answers, golds)) / len(golds), 4),
        "mean_confidence": round(statistics.mean(confidences), 4),
        "answers": dict(Counter(str(answer) for answer in answers).most_common()),
    }
    if kind == "noul" and p_true is not None:
        truths = [bool(gold) for gold in golds]
        share = sum(truths) / len(truths)
        result["says_true"] = sum(1 for answer in answers if answer is True)
        result["true_in_fact"] = sum(truths)
        result["brier"] = round(statistics.mean((p - truth) ** 2 for p, truth in zip(p_true, truths)), 4)
        result["brier_of_a_constant"] = round(share * (1 - share), 4)
        result["ranks_true_first"] = ranks_first(p_true, truths)
    return result


def first_right(collected: dict, count: int = 100) -> dict:
    """The share right among the first cases only, which is what a reader of the teaser would see."""
    return {
        name: round(sum(a == g for a, g in zip(e["answer"][:count], e["gold"][:count])) / min(count, len(e["gold"])), 3)
        for name, e in collected.items()
    }


def show(point: dict) -> None:
    parts = [f"step {point['step']:>5}, {point['cases_seen']:>5} cases"]
    for name, numbers in point["questions"].items():
        parts.append(f"{name} {numbers['right']:.1%}")
        if "says_true" in numbers:
            parts.append(f"says yes {numbers['says_true']} of {point['validation_cases']}")
            parts.append(f"ranks {numbers['ranks_true_first']}")
    print("    " + " | ".join(parts), flush=True)


# ----- a decision model with Unsloth -----


def unsloth_classes():
    """The two classes of Unsloth for decision models. Unsloth asks to be imported before Transformers."""
    import unsloth  # noqa: F401

    try:
        from unsloth import DecisionTrainer, FastDecisionModel
    except ImportError:
        from unsloth.models.decision import DecisionTrainer, FastDecisionModel
    return FastDecisionModel, DecisionTrainer


def run_decider(args, work: Path, run: dict, result: dict) -> None:
    FastDecisionModel, DecisionTrainer = unsloth_classes()
    import torch
    import unsloth
    from transformers import TrainerCallback, TrainingArguments, set_seed

    gpu = torch.cuda.is_available()
    checkpoints = sorted(int(step) for step in args.checkpoints.split(","))
    result.update(
        unsloth=getattr(unsloth, "__version__", "unknown"),
        hardware=torch.cuda.get_device_name(0) if gpu else "no GPU",
    )

    set_seed(run["seed"])
    start = time.time()
    model, tokenizer = FastDecisionModel.from_pretrained(
        model_name=run["model"], max_seq_length=args.max_length, load_in_4bit=False
    )
    result["load_seconds"] = round(time.time() - start)
    result["parameters_billion"] = round(sum(p.numel() for p in model.parameters()) / 1e9, 2)
    model = FastDecisionModel.get_peft_model(model, r=16, lora_alpha=16, random_state=run["seed"])

    train_rows = cases(args.repo, "train", args.rows)
    items, report = FastDecisionModel.build_dataset(train_rows, tokenizer, model)
    result.update(train_rows=len(train_rows), train_items=len(items), build_report=report)
    save(work, result)
    if not items:
        result["stopped"] = "Unsloth built no training items, see build_report"
        return
    validation = cases(args.repo, "calibration", args.validation)
    spent = {"measuring": 0.0}

    def measure(step: int) -> dict:
        start = time.time()
        collected = {}
        for row in validation:
            questions, gold = parsed(row["questions"]), parsed(row["gold"])
            answers = FastDecisionModel.predict(model, tokenizer, row["state"][:MAX_STATE_CHARS], questions)
            for name, question in questions.items():
                answer = answers[name]
                entry = collected.setdefault(name, {"kind": question["type"], "gold": [], "answer": [], "top": [], "true": []})
                probabilities = answer.get("probabilities") or {}
                entry["gold"].append(gold[name])
                entry["answer"].append(answer["answer"])
                entry["top"].append(max(probabilities.values()) if probabilities else 0.0)
                entry["true"].append(float(probabilities.get("true", 0.0)))
        seconds = time.time() - start
        spent["measuring"] += seconds
        return {
            "step": step,
            "cases_seen": step * CASES_PER_STEP,
            "validation_cases": len(validation),
            "seconds_per_case": round(seconds / len(validation), 3),
            "questions": {
                name: score(e["kind"], e["gold"], e["answer"], e["top"], e["true"]) for name, e in collected.items()
            },
            "first_100_right": first_right(collected),
        }

    class Measure(TrainerCallback):
        def on_step_end(self, arguments, state, control, **kwargs):
            if state.global_step in checkpoints:
                point = measure(state.global_step)
                result["checkpoints"].append(point)
                save(work, result)
                show(point)

    arguments = TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=CASES_PER_STEP // 2,
        warmup_steps=min(10, max(checkpoints) // 10),
        max_steps=max(checkpoints),
        learning_rate=run["rate"],
        lr_scheduler_type=run.get("schedule", "constant_with_warmup"),
        weight_decay=0.01,
        bf16=gpu and torch.cuda.is_bf16_supported(),
        fp16=gpu and not torch.cuda.is_bf16_supported(),
        logging_steps=max(1, min(25, max(checkpoints) // 4)),
        save_strategy="no",
        output_dir=str(work / "outputs"),
        report_to="none",
        seed=run["seed"],
    )
    trainer = DecisionTrainer(model=model, processing_class=tokenizer, train_dataset=items, args=arguments)
    trainer.add_callback(Measure())
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    seconds = time.time() - start - spent["measuring"]
    result.update(
        train_seconds=round(seconds),
        seconds_per_step=round(seconds / max(checkpoints), 2),
        gpu_memory_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1) if gpu else None,
        loss=[[entry["step"], round(float(entry["loss"]), 4)] for entry in trainer.state.log_history if "loss" in entry],
    )
    save(work, result)

    # Other questions than the ones it was trained on: the five messages of chapter 1.
    FastDecisionModel.for_inference(model)
    right, other = Counter(), []
    for message in MESSAGES:
        try:
            answers = FastDecisionModel.predict(model, tokenizer, message["state"], OTHER_QUESTIONS)
        except Exception as error:
            other.append({"error": short(error)})
            continue
        correct = message["correct"]
        right["stelle"] += int(answers["stelle"].get("answer") == correct["stelle"])
        right["beschwerde"] += int(answers["beschwerde"].get("answer") is (correct["beschwerde"] == "ja"))
        other.append({"correct": correct, "answers": answers})
    result["other_questions"] = {"messages": len(MESSAGES), "right": dict(right), "details": other}


# ----- a plain classifier with Transformers, one model per question -----


def run_classifier(args, work: Path, run: dict, result: dict) -> None:
    import torch
    import transformers
    from datasets import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    gpu = torch.cuda.is_available()
    device = "cuda" if gpu else "cpu"
    checkpoints = sorted(int(step) for step in args.checkpoints.split(","))
    result.update(transformers=transformers.__version__, hardware=torch.cuda.get_device_name(0) if gpu else "no GPU")

    train_rows = cases(args.repo, "train", args.rows)
    validation = cases(args.repo, "calibration", args.validation)
    questions = parsed(train_rows[0]["questions"])
    tokenizer = AutoTokenizer.from_pretrained(run["model"])

    def encode(rows: list[dict]) -> list[dict]:
        texts = [row["state"][:MAX_STATE_CHARS] for row in rows]
        encoded = tokenizer(texts, truncation=True, max_length=args.max_length)
        return [{"input_ids": ids, "attention_mask": mask} for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"])]

    train_inputs, validation_inputs = encode(train_rows), encode(validation)
    result.update(
        train_rows=len(train_rows),
        cut_at_max_length=sum(len(entry["input_ids"]) >= args.max_length for entry in train_inputs),
    )
    points = {step: {"step": step, "cases_seen": step * CASES_PER_STEP, "validation_cases": len(validation), "questions": {}} for step in checkpoints}
    result["checkpoints"] = [points[step] for step in checkpoints]
    collator = DataCollatorWithPadding(tokenizer)
    timing = {"train": 0.0, "measuring": 0.0, "peak": 0.0, "parameters": 0}

    for name, question in questions.items():
        kind = question["type"]
        labels = list(question["criteria"]) if kind == "choice" else [False, True]
        golds = [parsed(row["gold"])[name] for row in validation]
        set_seed(run["seed"])
        model = AutoModelForSequenceClassification.from_pretrained(run["model"], num_labels=len(labels))
        timing["parameters"] = sum(p.numel() for p in model.parameters())
        train_set = Dataset.from_list(
            [{**entry, "label": labels.index(parsed(row["gold"])[name])} for entry, row in zip(train_inputs, train_rows)]
        )

        def measure(step: int, name=name, kind=kind, labels=labels, golds=golds, model=model) -> None:
            start = time.time()
            was_training = model.training
            model.eval()
            order = sorted(range(len(validation_inputs)), key=lambda index: len(validation_inputs[index]["input_ids"]))
            probabilities = [None] * len(validation_inputs)
            with torch.no_grad():
                for begin in range(0, len(order), 16):
                    chosen = order[begin : begin + 16]
                    batch = collator([validation_inputs[index] for index in chosen]).to(device)
                    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=gpu):
                        logits = model(**batch).logits
                    rows = torch.softmax(logits.float(), dim=-1).cpu().tolist()
                    for index, row in zip(chosen, rows):
                        probabilities[index] = row
            if was_training:
                model.train()
            answers = [labels[row.index(max(row))] for row in probabilities]
            top = [max(row) for row in probabilities]
            p_true = [row[1] for row in probabilities] if kind == "noul" else None
            points[step]["questions"][name] = score(kind, golds, answers, top, p_true)
            seconds = time.time() - start
            points[step]["seconds_per_case"] = round(seconds / len(validation), 3)
            timing["measuring"] += seconds
            save(work, result)
            print(f"    {name}, step {step}: right {points[step]['questions'][name]['right']:.1%}", flush=True)

        class Measure(TrainerCallback):
            def on_step_end(self, arguments, state, control, **kwargs):
                if state.global_step in checkpoints:
                    measure(state.global_step)

        arguments = TrainingArguments(
            per_device_train_batch_size=4,
            gradient_accumulation_steps=CASES_PER_STEP // 4,
            warmup_steps=min(10, max(checkpoints) // 10),
            max_steps=max(checkpoints),
            learning_rate=run["rate"],
            lr_scheduler_type="constant_with_warmup",
            weight_decay=0.01,
            bf16=gpu,
            logging_steps=max(1, min(25, max(checkpoints) // 4)),
            save_strategy="no",
            output_dir=str(work / "outputs" / name),
            report_to="none",
            seed=run["seed"],
        )
        trainer = Trainer(model=model, args=arguments, train_dataset=train_set, data_collator=collator)
        trainer.add_callback(Measure())
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        before = timing["measuring"]
        start = time.time()
        trainer.train()
        timing["train"] += time.time() - start - (timing["measuring"] - before)
        if gpu:
            timing["peak"] = max(timing["peak"], torch.cuda.max_memory_allocated() / 1e9)
        del trainer, model
        if gpu:
            torch.cuda.empty_cache()

    for step in checkpoints:
        show(points[step])
    result.update(
        parameters_billion=round(timing["parameters"] / 1e9, 2),
        models_trained=len(questions),
        train_seconds=round(timing["train"]),
        seconds_per_step=round(timing["train"] / (max(checkpoints) * len(questions)), 2),
        gpu_memory_peak_gb=round(timing["peak"], 1) if gpu else None,
    )


# ----- the plain model without training, read through the decision pipeline of Transformers -----


def run_readout(args, work: Path, run: dict, result: dict) -> None:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    gpu = torch.cuda.is_available()
    result.update(transformers=transformers.__version__, hardware=torch.cuda.get_device_name(0) if gpu else "no GPU")
    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(run["model"])
    model = AutoModelForCausalLM.from_pretrained(run["model"], dtype=torch.bfloat16 if gpu else torch.float32)
    pipe = pipeline("decision", model=model, tokenizer=tokenizer, device="cuda" if gpu else "cpu")
    result.update(
        load_seconds=round(time.time() - start),
        parameters_billion=round(sum(p.numel() for p in model.parameters()) / 1e9, 2),
    )
    save(work, result)

    validation = cases(args.repo, "calibration", args.validation)
    collected, problems = {}, 0
    start = time.time()
    for row in validation:
        questions, gold = parsed(row["questions"]), parsed(row["gold"])
        try:
            answers = pipe({"state": row["state"][:MAX_STATE_CHARS], "questions": questions})
        except Exception as error:
            problems += 1
            result.setdefault("first_problem", short(error))
            answers = {}
        for name, question in questions.items():
            answer = answers.get(name) or {}
            entry = collected.setdefault(name, {"kind": question["type"], "gold": [], "answer": [], "top": [], "true": []})
            entry["gold"].append(gold[name])
            if question["type"] == "noul":
                yes = float(answer.get("noul", 0.0))
                entry["answer"].append(yes > 0.5 if answer else None)
                entry["top"].append(max(yes, 1 - yes))
                entry["true"].append(yes)
            else:
                probabilities = answer.get("probabilities") or {}
                entry["answer"].append(answer.get("choice"))
                entry["top"].append(max(probabilities.values()) if probabilities else 0.0)
                entry["true"].append(0.0)
    seconds = time.time() - start
    point = {
        "step": 0,
        "cases_seen": 0,
        "validation_cases": len(validation),
        "seconds_per_case": round(seconds / len(validation), 3),
        "without_answer": problems,
        "questions": {name: score(e["kind"], e["gold"], e["answer"], e["top"], e["true"]) for name, e in collected.items()},
        "first_100_right": first_right(collected),
    }
    result["checkpoints"].append(point)
    result["gpu_memory_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1) if gpu else None
    show(point)


RUNNERS = {"decider": run_decider, "classifier": run_classifier, "readout": run_readout}

CARD = """---
viewer: false
---

# Exploration before chapter 5

Results of `scripts/explore_chapter5.py` from the tutorial
[pdi-tutorial-german-decision-models](https://github.com/vp-82/pdi-tutorial-german-decision-models).

Each file in `runs/` is one training run on the 4,000 training cases of
`swiss_de`, measured at five points on the calibration split. The test split
was not used. Chapter 5 of the tutorial chose its model and its settings from
these files.
"""


# ----- the main process: it starts the run in its own environment and pushes the result -----


def push(api, results: str, name: str, text: str) -> str:
    for attempt in range(4):
        try:
            api.upload_file(
                path_or_fileobj=text.encode("utf-8"),
                path_in_repo=f"runs/{name}.json",
                repo_id=results,
                repo_type="dataset",
                commit_message=f"Add the result of run {name}",
            )
            return f"pushed to {results} as runs/{name}.json"
        except Exception as error:
            problem = short(error)
            time.sleep(20 * (attempt + 1))
    return f"NOT pushed ({problem}), the result is printed below"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, choices=sorted(RUNS), help="which run")
    parser.add_argument("--results", help="dataset repo for the result, for example YOUR_NAME/swiss-german-decisions-exploration")
    parser.add_argument("--private", action="store_true", help="create the results repo as private")
    parser.add_argument("--repo", default=DATASET, help="the dataset of chapter 2")
    parser.add_argument("--model", help="another model than the run names, for a trial")
    parser.add_argument("--rows", type=int, help="training cases, 4,000 unless the run says otherwise")
    parser.add_argument("--validation", type=int, default=500, help="cases of the calibration split to measure on")
    parser.add_argument("--checkpoints", help="steps of 8 cases at which to measure, the last one ends the run")
    parser.add_argument("--max-length", type=int, default=4096, help="tokens per case")
    parser.add_argument("--minutes", type=int, default=105, help="time limit for the training process")
    parser.add_argument("--work", help="folder for the result, kept when given")
    parser.add_argument("--inside", action="store_true", help="internal: this is the training process")
    args = parser.parse_args()

    run = dict(RUNS[args.run])
    if args.model:
        run["model"] = args.model
    args.rows = args.rows or run.get("train_rows", 4000)
    args.checkpoints = args.checkpoints or run.get("measure_at", CHECKPOINTS)
    run.update(train_rows=args.rows, measure_at=args.checkpoints)

    if args.inside:
        work = Path(args.work)
        result = {"run": args.run, **run, "rows": args.rows, "max_length": args.max_length, "checkpoints": []}
        save(work, result)
        RUNNERS[run["kind"]](args, work, run, result)
        save(work, result)
        return

    api = None
    if args.results:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.results, repo_type="dataset", private=args.private, exist_ok=True)
        if not api.file_exists(args.results, "README.md", repo_type="dataset"):
            api.upload_file(
                path_or_fileobj=CARD.encode("utf-8"),
                path_in_repo="README.md",
                repo_id=args.results,
                repo_type="dataset",
                commit_message="Add a card",
            )
        print(f"Results go to https://huggingface.co/datasets/{args.results}", flush=True)

    work = Path(args.work or tempfile.mkdtemp(prefix="explore5-"))
    work.mkdir(parents=True, exist_ok=True)
    # The training process gets no access token. It only reads public data and models.
    environment = {key: value for key, value in os.environ.items() if "TOKEN" not in key}
    environment["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    command = ["uv", "run", "--no-project"]
    for requirement in REQUIREMENTS[run["kind"]]:
        command += ["--with", requirement]
    command += ["python", __file__, "--inside", "--run", args.run, "--work", str(work), "--repo", args.repo]
    command += ["--rows", str(args.rows), "--validation", str(args.validation), "--checkpoints", args.checkpoints]
    command += ["--max-length", str(args.max_length)]
    if args.model:
        command += ["--model", args.model]
    print(f"\n===== run {args.run}: {run['model']} =====", flush=True)
    started = time.time()
    try:
        code = subprocess.run(command, env=environment, timeout=args.minutes * 60).returncode
        status = "done" if code == 0 else f"ended with an error (exit code {code}), see the lines above"
    except subprocess.TimeoutExpired:
        status = f"stopped after {args.minutes} minutes"

    result_file = work / "result.json"
    result = json.loads(result_file.read_text(encoding="utf-8")) if result_file.exists() else {"run": args.run, **run}
    result.update(status=status, minutes=round((time.time() - started) / 60, 1))
    text = json.dumps(result, ensure_ascii=False, default=str, indent=1)
    where = push(api, args.results, args.run, text) if api else "kept on this machine, no results repo was given"

    print("\n===== EXPLORE REPORT START =====")
    print(f"run {args.run}: {status}, {result['minutes']} minutes, {where}")
    for point in result.get("checkpoints", []):
        if point.get("questions"):
            show(point)
    if "other_questions" in result:
        other = result["other_questions"]
        print(f"    other questions, right of {other['messages']} messages: {other['right']}")
    if where.startswith("NOT") or not api:
        print(text)
    print("===== EXPLORE REPORT END =====")
    if not args.work:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
