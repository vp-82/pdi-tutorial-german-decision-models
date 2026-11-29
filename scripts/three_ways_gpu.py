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
"""Chapter 3: ways 2 and 3 to get a decision, on a GPU.

Way 2 reads the answer off a plain chat model (Gemma 4 E4B) with the
Transformers decision pipeline. Way 3 asks a decision model (Strands
Decider v2), which was trained for this task and has its own readout.

Both get the same seven cases: the five messages from chapter 1 and two
court cases from the dataset of chapter 2.

Run it as a Job, from the repository root:

    hf jobs uv run --flavor a10g-large --timeout 30m --secrets HF_TOKEN \
        scripts/three_ways_gpu.py --repo YOUR_NAME/swiss-german-decisions

A Job receives only this one file. That is why the cases live here, and
why the scripts for way 1 and for the comparison import from here.
"""

import argparse
import json
import os
import subprocess
import sys
import time

PLAIN_MODEL = "google/gemma-4-E4B-it"
DECISION_MODEL = "StrandsAgents/strands-decider-E4B-gemma4-v2-2611"
MARKER = "RESULT_JSON:"

# The questions and messages of chapter 1.
QUESTIONS = {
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

# Two court cases from the test split, by id. The first appeal was approved,
# the second was dismissed.
COURT_CASES = [
    "0677e7dc-5be5-436b-965c-6954798ba073",
    "07fb8b69-a96b-46b4-994b-502335368d1c",
]


def load_cases(repo: str) -> list[dict]:
    """The seven cases: five messages from chapter 1, two court cases from your dataset."""
    from datasets import load_dataset

    cases = [
        {
            "name": f"message {number}",
            "state": message["state"],
            "questions": QUESTIONS,
            "correct": message["correct"],
        }
        for number, message in enumerate(MESSAGES, start=1)
    ]
    test = load_dataset(repo, "swiss_de", split="test")
    ids = list(test["id"])
    for number, case_id in enumerate(COURT_CASES, start=1):
        if case_id not in ids:
            sys.exit(
                f"Court case {case_id} is not in the test split of {repo}. "
                "The ids belong to a dataset built with the default seed of chapter 2."
            )
        row = test[ids.index(case_id)]
        gold = json.loads(row["gold"])
        cases.append(
            {
                "name": f"court case {number}",
                "state": row["state"],
                "questions": json.loads(row["questions"]),
                "correct": {
                    "law_area": gold["law_area"],
                    "approved": "ja" if gold["approved"] else "nein",
                },
            }
        )
    return cases


def short(text: str, length: int = 110) -> str:
    """The start of a text on one line."""
    text = " ".join(text.split())
    return text if len(text) <= length else text[:length] + " ..."


def headline(answer: dict) -> tuple[str, float]:
    """The answer a system settled on and the probability it gave to it."""
    if answer["type"] == "choice":
        return answer["choice"], answer["probabilities"][answer["choice"]]
    if answer["type"] == "score":
        index, probability = max(answer["probabilities"].items(), key=lambda item: item[1])
        return answer["legend"][index], probability
    yes = answer["noul"]
    return ("ja", yes) if yes >= 0.5 else ("nein", 1 - yes)


def emit(record: dict) -> None:
    """Print one result as a line of JSON. The comparison script reads these lines."""
    print(MARKER + json.dumps(record, ensure_ascii=False), flush=True)


def run_way(way: str, model_id: str, cases: list[dict], decide, load_seconds: float) -> None:
    """Send every case through one system, print the answers and emit them."""
    import torch

    # One decision that is not counted. The first call on a GPU is slower than the rest.
    decide(cases[0]["state"], cases[0]["questions"])

    for case in cases:
        start = time.time()
        answers = decide(case["state"], case["questions"])
        seconds = time.time() - start
        print(f"\n[{case['name']}] {short(case['state'])}", flush=True)
        for name, answer in answers.items():
            label, probability = headline(answer)
            extra = f", score {answer['score']:.2f}" if answer["type"] == "score" else ""
            print(f"    {name:<14} {label} {probability:.2f}{extra}   (correct: {case['correct'][name]})")
        print(f"    {seconds:.2f} seconds", flush=True)
        emit(
            {
                "way": way,
                "case": case["name"],
                "text": short(case["state"]),
                "correct": case["correct"],
                "answers": answers,
                "seconds": round(seconds, 3),
            }
        )

    summary = {"way": way, "summary": True, "model": model_id, "load_seconds": round(load_seconds)}
    if torch.cuda.is_available():
        summary["gpu"] = torch.cuda.get_device_name(0)
        summary["gpu_memory_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    emit(summary)


def way_pipeline(args) -> None:
    """Way 2: a plain chat model, read through the Transformers decision pipeline."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"loading {args.plain_model} on {device}, the first time includes the download", flush=True)
    start = time.time()
    # Load the model first and hand it to the pipeline. The one-line form
    # pipeline("decision", model="<id>") fails for plain chat models.
    tokenizer = AutoTokenizer.from_pretrained(args.plain_model)
    model = AutoModelForCausalLM.from_pretrained(args.plain_model, dtype=dtype)
    pipe = pipeline("decision", model=model, tokenizer=tokenizer, device=device)
    load_seconds = time.time() - start

    def decide(state: str, questions: dict) -> dict:
        return pipe({"state": state, "questions": questions})

    run_way("pipeline", args.plain_model, load_cases(args.repo), decide, load_seconds)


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

    run_way("strands", args.decision_model, load_cases(args.repo), decide, load_seconds)


WAYS = {"pipeline": way_pipeline, "strands": way_strands}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", required=True, help="your dataset from chapter 2, YOUR_NAME/swiss-german-decisions")
    parser.add_argument("--way", choices=WAYS, help="run only this way, the default is both, one after the other")
    parser.add_argument("--plain-model", default=PLAIN_MODEL, help="chat model for way 2")
    parser.add_argument("--decision-model", default=DECISION_MODEL, help="decision model for way 3")
    args = parser.parse_args()

    if args.way:
        WAYS[args.way](args)
        return

    # Each way runs in its own process. Either model takes about 16 GB of GPU
    # memory, so the first has to be gone before the second loads.
    environment = {**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    failed = []
    for way in WAYS:
        print(f"\n===== way: {way} =====", flush=True)
        command = [sys.executable, __file__, "--way", way, "--repo", args.repo]
        command += ["--plain-model", args.plain_model, "--decision-model", args.decision_model]
        if subprocess.run(command, env=environment).returncode != 0:
            failed.append(way)
            print(f"way {way} ended with an error, see the lines above", flush=True)
    print("\ndone" if not failed else f"\ndone, with errors in: {', '.join(failed)}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
