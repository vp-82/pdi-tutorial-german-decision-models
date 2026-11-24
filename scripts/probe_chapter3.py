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
"""Chapter 3 probe: find out on a GPU what the chapter can rely on.

Run it once on a Hugging Face Job with an L4 GPU:

    hf jobs uv run --flavor l4x1 --timeout 90m scripts/probe_chapter3.py

It answers these open questions:

    1. Does plain Gemma 4 E4B run through the Transformers decision pipeline?
    2. Does the one-line pipeline call from the documentation work on a GPU?
    3. Does Strands Decider E4B answer through its own package, in version 1
       (an adapter) and in version 2 (a full model), and does each fit on 24 GB?
    4. Do the Strands models load through the Transformers pipeline?
    5. How long does one court case take, and what happens with the longest one?

Every step runs in its own process, so one failure does not stop the others.
At the end the script prints a report between two PROBE REPORT lines.
"""

import argparse
import json
import shutil
import statistics
import string
import subprocess
import sys
import time

GEMMA = "google/gemma-4-E4B-it"
STRANDS_V1 = "StrandsAgents/strands-decider-E4B-gemma4-v1-2610"
STRANDS_V2 = "StrandsAgents/strands-decider-E4B-gemma4-v2-2611"
DATASET = "vaclavpechtor/swiss-german-decisions"
MARKER = "RESULT_JSON:"

# One German message with the three question types, as in chapter 1.
CASE = {
    "state": (
        "Seit drei Tagen ist die Strassenlaterne vor unserem Haus defekt. "
        "Abends ist es stockdunkel, und gestern ist eine ältere Nachbarin gestürzt."
    ),
    "questions": {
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
        "beschwerde": {"type": "noul", "instructions": "Ist die Nachricht eine Beschwerde?"},
    },
}

# Loader classes for the plain model. The second is only tried when the first fails.
# For Gemma 4 the auto class resolves to the class that also holds the vision
# and audio parts. Gemma4ForCausalLM is the text-only class.
LOADERS = ["AutoModelForCausalLM", "Gemma4ForCausalLM"]


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def emit(result: dict) -> None:
    """Print the result so far. The parent process reads the last such line."""
    print(MARKER + json.dumps(result, ensure_ascii=False), flush=True)


def short(answer: dict) -> dict:
    """Reduce one answer to what the report needs."""
    if answer["type"] == "choice":
        choice = answer["choice"]
        return {"choice": choice, "p": round(answer["probabilities"][choice], 3)}
    if answer["type"] == "score":
        return {"score": round(answer["score"], 2)}
    return {"noul": round(answer["noul"], 3)}


def run_cases(result: dict, decide, decide_many_options, rows: int, long_cases: bool) -> None:
    """Run the German message and some dataset rows through one system.

    `decide(state, questions)` returns a dict of answers in the System One format.
    `decide_many_options` is the variant used for the question with 60 options.
    The result is printed after every part, so a crash keeps what was measured.
    """
    import torch
    from datasets import load_dataset

    def note_memory() -> None:
        if torch.cuda.is_available():
            result["gpu_memory_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        emit(result)

    start = time.time()
    answers = decide(CASE["state"], CASE["questions"])
    result["message"] = {name: short(answer) for name, answer in answers.items()}
    result["message_seconds"] = round(time.time() - start, 2)
    note_memory()

    swiss = load_dataset(DATASET, "swiss_de", split="test")
    seconds, area_hits, approved_hits = [], 0, 0
    for row in swiss.select(range(rows)):
        gold = json.loads(row["gold"])
        start = time.time()
        answers = decide(row["state"], json.loads(row["questions"]))
        seconds.append(time.time() - start)
        area_hits += answers["law_area"]["choice"] == gold["law_area"]
        approved_hits += (answers["approved"]["noul"] >= 0.5) == gold["approved"]
    result["swiss"] = {
        "rows": rows,
        "law_area_correct": area_hits,
        "approved_correct": approved_hits,
        "seconds_per_row_median": round(statistics.median(seconds), 2),
        "seconds_per_row_max": round(max(seconds), 2),
    }
    note_memory()

    massive = load_dataset(DATASET, "massive_de", split="test").select(range(rows))
    for name, system in [("scenario", decide), ("intent", decide_many_options)]:
        try:
            hits = 0
            for row in massive:
                question = {name: json.loads(row["questions"])[name]}
                hits += system(row["state"], question)[name]["choice"] == json.loads(row["gold"])[name]
            result[f"massive_{name}"] = {"rows": rows, "correct": hits}
        except Exception as error:
            result[f"massive_{name}"] = {"error": f"{type(error).__name__}: {str(error)[:300]}"}
        note_memory()

    if not long_cases:
        return
    # Long court cases, shortest first: the 95th and 99th percentile and the longest.
    lengths = list(swiss["state_chars"])
    ranked = sorted(range(len(lengths)), key=lengths.__getitem__)
    result["long_cases"] = []
    for share in [0.95, 0.99, 1.0]:
        row = swiss[ranked[min(int(len(ranked) * share), len(ranked) - 1)]]
        entry = {"chars": row["state_chars"]}
        result["long_cases"].append(entry)
        try:
            start = time.time()
            decide(row["state"], json.loads(row["questions"]))
            entry["seconds"] = round(time.time() - start, 2)
        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {str(error)[:300]}"
        note_memory()


def step_environment(args) -> None:
    import importlib.metadata

    import torch
    import transformers

    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "strands_decider": importlib.metadata.version("strands-decider"),
        "cuda": torch.cuda.is_available(),
        "disk_free_gb": round(shutil.disk_usage("/").free / 1e9),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9)
    emit(info)


def step_pipeline(args) -> None:
    """A plain chat model through the decision pipeline, loaded explicitly."""
    import torch
    import transformers
    from transformers import AutoTokenizer, DecisionConfig, pipeline

    dtype = torch.bfloat16 if device() == "cuda" else torch.float32
    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = getattr(transformers, args.loader).from_pretrained(args.model, dtype=dtype)
    decide = pipeline("decision", model=model, tokenizer=tokenizer, device=device())
    result = {"model_class": type(model).__name__, "load_seconds": round(time.time() - start)}
    emit(result)

    # A decision config with 62 one-character labels, to lift the limit of 26 options.
    labels = list(string.ascii_uppercase + string.ascii_lowercase + string.digits)
    result["labels_are_single_tokens"] = all(
        len(tokenizer.encode(label, add_special_tokens=False)) == 1 for label in labels
    )
    base = decide.decision_config
    wide = DecisionConfig(
        labels={**base.labels, "choice": labels},
        temperature=base.temperature,
        chat_template=base.chat_template,
        noul_options=base.noul_options,
    )
    decide_wide = pipeline("decision", model=model, tokenizer=tokenizer, device=device(), decision_config=wide)

    run_cases(
        result,
        lambda state, questions: decide({"state": state, "questions": questions}),
        lambda state, questions: decide_wide({"state": state, "questions": questions}),
        args.rows,
        not args.skip_long,
    )


def step_oneline(args) -> None:
    """The form shown in the Transformers documentation: a model id, nothing else."""
    import torch
    from transformers import pipeline

    dtype = torch.bfloat16 if device() == "cuda" else torch.float32
    decide = pipeline("decision", model=args.model, dtype=dtype, device=device())
    answers = decide(CASE)
    emit(
        {
            "model_class": type(decide.model).__name__,
            "message": {name: short(answer) for name, answer in answers.items()},
        }
    )


def step_strands(args) -> None:
    """A Strands Decider checkpoint through its own package."""
    from strands_decider.decision import is_model_checkpoint, load_decision_engine

    start = time.time()
    if is_model_checkpoint(args.model):
        # Version 2: one full model with a decision_config.json.
        from strands_decider.core import Request

        kind = "full model"
        engine = load_decision_engine(args.model, device=device())
    else:
        # Version 1: a LoRA adapter and a head next to the base model.
        from strands_decider.infer import load_engine
        from strands_decider.schema import SystemOneRequest as Request

        kind = "adapter"
        engine = load_engine(args.model, device=device())
    result = {"kind": kind, "load_seconds": round(time.time() - start)}
    emit(result)

    def decide(state: str, questions: dict) -> dict:
        request = Request.model_validate({"state": state, "questions": questions})
        return engine.evaluate(request).model_dump(exclude_none=True)["answers"]

    run_cases(result, decide, decide, args.rows, not args.skip_long)


STEPS = {
    "environment": step_environment,
    "pipeline": step_pipeline,
    "oneline": step_oneline,
    "strands": step_strands,
}


def run_step(label: str, step: str, limit: int, args, model: str | None = None, loader: str | None = None) -> dict:
    """Run one step in a fresh process. Return its result, or its failure and what it got done."""
    command = [sys.executable, __file__, "--step", step, "--rows", str(args.rows)]
    command += ["--model", model] if model else []
    command += ["--loader", loader] if loader else []
    command += ["--skip-long"] if args.skip_long else []
    print(f"\n--- {label} (limit {limit} s, no output until the step ends)", flush=True)
    start = time.time()
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=limit)
        stdout, stderr, code = done.stdout, done.stderr, done.returncode
    except subprocess.TimeoutExpired as expired:
        stdout, stderr, code = expired.stdout or "", "", None
        stdout = stdout.decode(errors="replace") if isinstance(stdout, bytes) else stdout
    results = [line for line in stdout.splitlines() if line.startswith(MARKER)]
    outcome = json.loads(results[-1][len(MARKER) :]) if results else {}
    if code != 0:
        outcome = {"partial_result": outcome} if outcome else {}
        if code is None:
            outcome["error"] = f"not finished after {limit} seconds"
        elif code == -9:
            outcome["error"] = "killed, probably out of memory"
        else:
            lines = [line.strip() for line in stderr.splitlines() if line.strip() and "%|" not in line]
            outcome["error"] = " | ".join(lines[-3:])[-500:]
    outcome = {"ok": code == 0, **outcome, "step_seconds": round(time.time() - start)}
    print(json.dumps(outcome, ensure_ascii=False), flush=True)
    return outcome


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--step", choices=STEPS, help="internal: run one step and print its result")
    parser.add_argument("--model", default=GEMMA, help="plain chat model for the pipeline steps")
    parser.add_argument("--loader", default=LOADERS[0], help="internal: loader class for the pipeline step")
    parser.add_argument("--rows", type=int, default=10, help="dataset rows per check")
    parser.add_argument("--skip-strands", action="store_true", help="leave out the Strands steps")
    parser.add_argument("--skip-long", action="store_true", help="leave out the three long court cases")
    args = parser.parse_args()

    if args.step:
        STEPS[args.step](args)
        return

    # The first step that loads a model also downloads it: 16 GB for Gemma 4 E4B.
    report = {"environment": run_step("environment", "environment", 120, args)}
    for loader, limit in zip(LOADERS, [900, 420]):
        label = f"pipeline {loader}"
        report[label] = run_step(label, "pipeline", limit, args, model=args.model, loader=loader)
        if report[label]["ok"]:
            break
    report["oneline plain"] = run_step("oneline plain", "oneline", 420, args, model=args.model)
    if not args.skip_strands:
        report["strands v1"] = run_step("strands v1", "strands", 720, args, model=STRANDS_V1)
        report["strands v2"] = run_step("strands v2", "strands", 900, args, model=STRANDS_V2)
        report["oneline strands v1"] = run_step("oneline strands v1", "oneline", 240, args, model=STRANDS_V1)
        report["oneline strands v2"] = run_step("oneline strands v2", "oneline", 420, args, model=STRANDS_V2)

    print("\n===== PROBE REPORT START =====")
    for label, outcome in report.items():
        print(f"{label}: {json.dumps(outcome, ensure_ascii=False)}")
    print("===== PROBE REPORT END =====")


if __name__ == "__main__":
    main()
