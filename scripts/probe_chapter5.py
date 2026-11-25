# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Chapter 5 probe: find out on a GPU whether training with Unsloth can carry the chapter.

Run it once on a Hugging Face Job with an L4 GPU. It needs no token and pushes nothing:

    hf jobs uv run --flavor l4x1 --timeout 45m scripts/probe_chapter5.py

It answers these open questions:

    1. Does Unsloth install in a Job, and does it turn a small plain model into a decision model?
    2. Does it take the rows of the dataset as they are?
    3. How long does a training step take on an L4, and how much GPU memory does it need?
    4. What do 100 steps of training change on 100 court cases?
    5. Does the saved model load again in a fresh process, with Unsloth?
    6. Does it load through the Transformers decision pipeline?

Every step runs in its own process and its own environment, so one failure
does not stop the others. A step that fails is a finding, so the Job ends as
completed either way. At the end the script prints a report between two
PROBE REPORT lines. That report is all that is needed from the run.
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
MODEL = "unsloth/Qwen3.5-0.8B"
MAX_STATE_CHARS = 25_000  # the cut of chapter 4

# What each step installs. The first two use Unsloth, the third only Transformers.
UNSLOTH = ["unsloth", "datasets"]
TRANSFORMERS = ["transformers>=5.23", "torch", "torchvision", "accelerate", "pillow"]
STEPS = {"train": UNSLOTH, "reload": UNSLOTH, "transformers": TRANSFORMERS}


# ----- helpers that the steps share -----


def note(work: Path, step: str, result: dict, **values) -> None:
    """Add to the result of a step and write all of it, so a later crash keeps what is known."""
    result.update(values)
    text = json.dumps(result, ensure_ascii=False, default=str)
    (work / f"result_{step}.json").write_text(text, encoding="utf-8")
    for key, value in values.items():
        print(f"    {key}: {json.dumps(value, ensure_ascii=False, default=str)[:600]}", flush=True)


def short(error: Exception) -> str:
    lines = [line for line in str(error).strip().splitlines() if line.strip()]
    return f"{type(error).__name__}: {lines[-1][:400] if lines else ''}"


def parsed(value):
    return json.loads(value) if isinstance(value, str) else value


def cases(repo: str, split: str, count: int) -> list[dict]:
    """The same random cases in every step and every run."""
    from datasets import load_dataset

    data = load_dataset(repo, CONFIG, split=split).shuffle(seed=7)
    return [dict(row) for row in data.select(range(min(count, len(data))))]


def unsloth_classes():
    """The two classes of Unsloth for decision models. Unsloth asks to be imported before Transformers."""
    import unsloth  # noqa: F401

    try:
        from unsloth import DecisionTrainer, FastDecisionModel
    except ImportError:
        from unsloth.models.decision import DecisionTrainer, FastDecisionModel
    return FastDecisionModel, DecisionTrainer


def folder_mb(folder: Path) -> int:
    return round(sum(file.stat().st_size for file in folder.rglob("*") if file.is_file()) / 1e6)


def measure(model, tokenizer, rows: list[dict]) -> dict:
    """Answer the cases one by one with predict, as the script of the chapter will."""
    FastDecisionModel, _ = unsloth_classes()
    right, said, seconds, first = Counter(), {}, [], None
    for row in rows:
        questions, gold = parsed(row["questions"]), parsed(row["gold"])
        start = time.time()
        answers = FastDecisionModel.predict(model, tokenizer, row["state"][:MAX_STATE_CHARS], questions)
        seconds.append(time.time() - start)
        first = first or answers
        for name in questions:
            answer = answers[name]["answer"]
            right[name] += int(answer == gold[name])
            said.setdefault(name, Counter())[str(answer)] += 1
    result = {"cases": len(rows), "seconds_per_case": round(statistics.mean(seconds), 3)}
    for name, counts in said.items():
        result[f"{name}_right"] = round(right[name] / len(rows), 3)
        result[f"{name}_answers"] = dict(counts.most_common())
    result["first_answer"] = first
    return result


def largest_difference(one: dict, other: dict) -> float:
    """The largest gap between two answers to the same questions, over all probabilities."""
    gaps = [0.0]
    for name, answer in one.items():
        theirs = (other.get(name) or {}).get("probabilities") or {}
        for option, probability in (answer.get("probabilities") or {}).items():
            gaps.append(abs(float(probability) - float(theirs.get(option, 0.0))))
    return round(max(gaps), 4)


# ----- step 1: load a plain model, train it for a few steps, calibrate and save -----


def step_train(args, work: Path) -> None:
    FastDecisionModel, DecisionTrainer = unsloth_classes()
    import torch
    import transformers
    import unsloth
    from transformers import TrainingArguments

    result = {}
    gpu = torch.cuda.is_available()
    note(
        work,
        "train",
        result,
        unsloth=getattr(unsloth, "__version__", "unknown"),
        transformers=transformers.__version__,
        torch=torch.__version__,
        hardware=torch.cuda.get_device_name(0) if gpu else "no GPU",
    )

    start = time.time()
    model, tokenizer = FastDecisionModel.from_pretrained(
        model_name=args.model, max_seq_length=args.max_length, load_in_4bit=False
    )
    parameters = sum(parameter.numel() for parameter in model.parameters())
    note(
        work,
        "train",
        result,
        loads=True,
        load_seconds=round(time.time() - start),
        parameters_billion=round(parameters / 1e9, 2),
        decision_config=dict(model.decision_config),
    )

    test_rows = cases(args.repo, "test", args.test)
    note(work, "train", result, before=measure(model, tokenizer, test_rows))

    model = FastDecisionModel.get_peft_model(model, r=16, lora_alpha=16)
    train_rows = cases(args.repo, "train", args.rows)
    items, report = FastDecisionModel.build_dataset(train_rows, tokenizer, model)
    note(work, "train", result, train_rows=len(train_rows), train_items=len(items), build_report=report)
    if not items:
        note(work, "train", result, stopped="Unsloth built no training items, see build_report")
        return

    arguments = TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        max_steps=args.steps,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        bf16=gpu and torch.cuda.is_bf16_supported(),
        fp16=gpu and not torch.cuda.is_bf16_supported(),
        logging_steps=10,
        save_strategy="no",
        output_dir=str(work / "outputs"),
        report_to="none",
        seed=3407,
    )
    trainer = DecisionTrainer(model=model, processing_class=tokenizer, train_dataset=items, args=arguments)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    stats = trainer.train()
    seconds = time.time() - start
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    note(
        work,
        "train",
        result,
        trains=True,
        steps=args.steps,
        train_seconds=round(seconds),
        seconds_per_step=round(seconds / max(args.steps, 1), 2),
        loss_mean=round(float(stats.training_loss), 4),
        loss_first_and_last=[round(float(losses[0]), 4), round(float(losses[-1]), 4)] if losses else None,
        gpu_memory_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1) if gpu else None,
    )

    calibration_rows = cases(args.repo, "calibration", args.calibration)
    calibration_items, _ = FastDecisionModel.build_dataset(calibration_rows, tokenizer, model)
    metrics = FastDecisionModel.calibrate(model, tokenizer, calibration_items)
    note(work, "train", result, calibrate=metrics, temperature=model.decision_config.get("temperature"))

    FastDecisionModel.for_inference(model)
    after = measure(model, tokenizer, test_rows)
    note(work, "train", result, after=after)

    # One case with the answer of the trained model, for the two steps that load it again.
    case = {
        "state": test_rows[0]["state"][:MAX_STATE_CHARS],
        "questions": parsed(test_rows[0]["questions"]),
        "gold": parsed(test_rows[0]["gold"]),
        "answers": after["first_answer"],
        "more": [
            {"state": row["state"][:MAX_STATE_CHARS], "questions": parsed(row["questions"])} for row in test_rows[1:10]
        ],
    }
    (work / "case.json").write_text(json.dumps(case, ensure_ascii=False, default=str), encoding="utf-8")

    adapter = work / "adapter"
    model.save_pretrained(str(adapter))
    files = sorted(file.name for file in adapter.iterdir())
    note(work, "train", result, adapter_mb=folder_mb(adapter), adapter_files=files)

    merged = work / "merged"
    model.save_pretrained_merged(str(merged))
    files = sorted(file.name for file in merged.iterdir())
    note(work, "train", result, merged_mb=folder_mb(merged), merged_files=files)


# ----- step 2: load what step 1 saved, in a fresh process, with Unsloth -----


def step_reload(args, work: Path) -> None:
    FastDecisionModel, _ = unsloth_classes()
    import torch

    result = {}
    case = json.loads((work / "case.json").read_text(encoding="utf-8"))
    for name in ("adapter", "merged"):
        folder = work / name
        if not folder.exists():
            note(work, "reload", result, **{name: "step 1 did not save it"})
            continue
        try:
            start = time.time()
            model, tokenizer = FastDecisionModel.from_pretrained(str(folder))
            FastDecisionModel.for_inference(model)
            load_seconds = round(time.time() - start)
            answers = FastDecisionModel.predict(model, tokenizer, case["state"], case["questions"])
            start = time.time()
            for more in case["more"]:
                FastDecisionModel.predict(model, tokenizer, more["state"], more["questions"])
            outcome = {
                "loads": True,
                "load_seconds": load_seconds,
                "largest_difference_to_step_1": largest_difference(answers, case["answers"]),
                "seconds_per_case": round((time.time() - start) / max(len(case["more"]), 1), 3),
                "answer": answers,
            }
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as error:
            outcome = {"loads": False, "error": short(error)}
        note(work, "reload", result, **{name: outcome})


# ----- step 3: load the merged model with Transformers alone -----


def step_transformers(args, work: Path) -> None:
    import torch
    import transformers
    from transformers import pipeline

    result = {}
    case = json.loads((work / "case.json").read_text(encoding="utf-8"))
    merged = str(work / "merged")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    note(work, "transformers", result, transformers=transformers.__version__, answer_of_step_1=case["answers"])

    def one_line():
        return pipeline("decision", model=merged, device=device)

    def decision_class():
        from transformers import AutoModelForDecision, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(merged)
        model = AutoModelForDecision.from_pretrained(merged, dtype=dtype)
        return pipeline("decision", model=model, tokenizer=tokenizer, device=device)

    for name, build in {"auto_model_for_decision": decision_class, "one_line_pipeline": one_line}.items():
        try:
            pipe = build()
            answer = pipe({"state": case["state"], "questions": case["questions"]})
            outcome = {"loads": True, "answer": answer}
            del pipe
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception as error:
            outcome = {"loads": False, "error": short(error)}
        note(work, "transformers", result, **{name: outcome})


RUN = {"train": step_train, "reload": step_reload, "transformers": step_transformers}


# ----- the main process: it starts the steps and prints the report -----


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=DATASET, help="the dataset of chapter 2")
    parser.add_argument("--model", default=MODEL, help="the plain model that gets a decision head")
    parser.add_argument("--rows", type=int, default=800, help="training cases")
    parser.add_argument("--steps", type=int, default=100, help="training steps of 8 cases each")
    parser.add_argument("--test", type=int, default=100, help="test cases, answered before and after training")
    parser.add_argument("--calibration", type=int, default=100, help="cases for the temperature")
    parser.add_argument("--max-length", type=int, default=4096, help="tokens per case in training")
    parser.add_argument("--minutes", type=int, default=25, help="time limit per step")
    parser.add_argument("--only", help="run only these steps, names separated by commas")
    parser.add_argument("--work", help="folder for the saved model, kept when given")
    parser.add_argument("--step", choices=sorted(RUN), help="internal: run this one step")
    args = parser.parse_args()

    if args.step:
        RUN[args.step](args, Path(args.work))
        return

    work = Path(args.work or tempfile.mkdtemp(prefix="probe5-"))
    work.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    steps = args.only.split(",") if args.only else list(STEPS)
    report = {}
    for step in steps:
        print(f"\n===== step {step} =====", flush=True)
        if step != "train" and not (work / "case.json").exists():
            report[step] = {"status": "skipped, step train saved nothing"}
            print(f"{step}: {report[step]['status']}", flush=True)
            continue
        command = ["uv", "run", "--no-project"]
        for requirement in STEPS[step]:
            command += ["--with", requirement]
        command += ["python", __file__, "--step", step, "--work", str(work), "--repo", args.repo]
        command += ["--model", args.model, "--rows", str(args.rows), "--steps", str(args.steps)]
        command += ["--test", str(args.test), "--calibration", str(args.calibration)]
        command += ["--max-length", str(args.max_length)]
        started = time.time()
        try:
            code = subprocess.run(command, env=environment, timeout=args.minutes * 60).returncode
            status = "done" if code == 0 else f"ended with an error (exit code {code}), see the lines above"
        except subprocess.TimeoutExpired:
            status = f"stopped after {args.minutes} minutes"
        result_file = work / f"result_{step}.json"
        result = json.loads(result_file.read_text(encoding="utf-8")) if result_file.exists() else {}
        report[step] = {"status": status, "minutes": round((time.time() - started) / 60, 1), **result}
        print(f"{step}: {status}", flush=True)

    print("\n===== PROBE REPORT START =====")
    print(f"model: {args.model}, dataset: {args.repo}, {args.steps} steps on {args.rows} cases")
    for step, result in report.items():
        print(f"{step}: {json.dumps(result, ensure_ascii=False, default=str)}")
    print("===== PROBE REPORT END =====")
    if not args.work:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
