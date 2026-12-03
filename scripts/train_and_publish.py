# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "huggingface_hub",
#     "datasets>=4",
# ]
# ///
"""Chapter 5: train the small decision model for longer, measure it and publish it.

The model is the one of chapter 0, Qwen3.5 with 0.8 billion parameters. Chapter 0
trained it for 100 training steps on 800 court cases, and the model was gone when
its Job ended. This script trains it on all 4,000 training court cases, twice.
These are 1,000 training steps of 8 court cases. Then it keeps what the training
produced:

    1. It decides the 500 court cases of the split calibration after each pass.
    2. It decides the 1,000 court cases of the split test once, at the end.
    3. It asks the trained model the five messages of chapter 1, whose questions
       the training never saw.
    4. It pushes the answers to your answers repo of chapter 4, as the config
       "trained". scripts/score.py reads them from there.
    5. It pushes the model to a model repo, with a card that holds the measured
       numbers.

Run it as a Job, from the repository root:

    hf jobs uv run --detach --flavor a10g-small --timeout 90m --secrets HF_TOKEN \\
        scripts/train_and_publish.py --repo YOUR_NAME/swiss-german-decisions \\
        --answers YOUR_NAME/swiss-german-decisions-answers \\
        --model-repo YOUR_NAME/swiss-german-decisions-qwen3.5-0.8b

The settings were chosen by measuring, see scripts/explore_chapter5.py. For a
trial of a few minutes, add --cases 80 --limit 20. The full run then replaces
what the trial pushed.

The training runs in a process of its own, with Unsloth and without your access
token. This process loads the court cases, starts the training and uploads what
comes back.

A Job receives only this one file. That is why some helpers are copies of the
ones in scripts/evaluate_gpu.py and scripts/score.py.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

CONFIG = "swiss_de"
MODEL = "unsloth/Qwen3.5-0.8B"
WAY = "trained"  # the name of the config in the answers repo
MAX_STATE_CHARS = 25_000  # longer court cases are cut here, as everywhere in the tutorial
MAX_TOKENS = 4096  # per court case in training
CASES_PER_STEP = 8
LEARNING_RATE = 2e-4
LORA_RANK = 16
WARMUP_STEPS = 10
SEED = 3407  # the seed of chapter 0
PLAIN = {"law_area": "area of law", "approved": "appeal approved"}
TUTORIAL = "https://github.com/vp-82/pdi-tutorial-german-decision-models"
REQUIREMENTS = ["unsloth", "datasets"]  # what the training process installs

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


# ----- helpers that both processes share -----


def label(value) -> str:
    """Answers as text. Yes and no are written as ja and nein, as in chapters 3 and 4."""
    if isinstance(value, bool):
        return "ja" if value else "nein"
    return str(value)


def say(value: str) -> str:
    """ja and nein in the language of the report."""
    return {"ja": "yes", "nein": "no"}.get(value, value)


def chosen(chances: dict | None) -> str:
    """The answer of the model: the allowed answer with the highest probability."""
    return max(chances, key=chances.get) if chances else ""


def right_counts(cases: list[dict], decided: list[dict]) -> dict[str, int]:
    """Per question: in how many cases the answer of the model is the correct answer."""
    counts = Counter()
    for case, entry in zip(cases, decided):
        for name in case["gold"]:
            counts[name] += int(chosen((entry["probabilities"] or {}).get(name)) == case["gold"][name])
    return {name: counts[name] for name in cases[0]["gold"]}


def baseline(cases: list[dict], name: str) -> tuple[str, int]:
    """The most frequent correct answer and its count: what "always the same answer" gets right."""
    return Counter(case["gold"][name] for case in cases).most_common(1)[0]


def interval(right: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval, as in scripts/score.py."""
    share = right / total
    centre = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return centre - half, centre + half


# ----- the training process: Unsloth, a GPU, and no access token -----


def readable(answer: dict) -> dict[str, float]:
    """The probability of every allowed answer, from one answer of Unsloth."""
    if answer["type"] == "noul":
        return {"ja": answer["noul"], "nein": 1 - answer["noul"]}
    if answer["type"] == "score":
        legend = {str(level): name for level, name in answer["legend"].items()}
        return {legend[str(level)]: chance for level, chance in answer["probabilities"].items()}
    return dict(answer["probabilities"])


def train(args) -> None:
    import unsloth  # noqa: F401  Unsloth asks to be imported before Transformers.

    try:
        from unsloth import DecisionTrainer, FastDecisionModel
    except ImportError:  # on a machine without a GPU the two classes are only found here
        from unsloth.models.decision import DecisionTrainer, FastDecisionModel
    import torch
    from transformers import PrinterCallback, TrainerCallback, TrainingArguments, set_seed

    work = Path(args.work)
    data = json.loads((work / "cases.json").read_text(encoding="utf-8"))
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
    model = FastDecisionModel.get_peft_model(model, r=LORA_RANK, lora_alpha=LORA_RANK, random_state=SEED)
    total = sum(parameter.numel() for parameter in model.parameters())
    trained = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    # 2. The training data: court cases with their questions and the correct answers.
    items, built = FastDecisionModel.build_dataset(data["train"], tokenizer, model)
    if not items:
        sys.exit(f"Unsloth built no training items: {built}")
    per_pass = len(data["train"]) // CASES_PER_STEP
    steps = per_pass * args.passes
    print(f"\nTraining: {steps:,} training steps of {CASES_PER_STEP} court cases, {args.passes} passes over {len(data['train']):,} court cases")
    print(f"    {trained / 1e6:.0f} million of {total / 1e6:.0f} million parameters are trained", flush=True)

    result = {
        "model": args.model,
        "hardware": hardware,
        "unsloth": getattr(unsloth, "__version__", "unknown"),
        "parameters": total,
        "parameters_trained": trained,
        "training_cases": len(data["train"]),
        "passes": args.passes,
        "training_steps": steps,
        "built": built,
        "calibration": {},
    }
    spent = {"deciding": 0.0}

    def decide(cases: list[dict], unit: str = "court case") -> list[dict]:
        """One entry per case: the probabilities for every question, or the problem."""
        was_training = model.training
        model.eval()
        decided, start = [], time.time()
        for number, case in enumerate(cases, start=1):
            begin = time.time()
            try:
                answers = FastDecisionModel.predict(model, tokenizer, case["state"], case["questions"])
                entry = {"probabilities": {name: readable(answer) for name, answer in answers.items()}, "problem": ""}
            except Exception as error:
                # One court case that fails should not cost the answers of the others.
                entry = {"probabilities": None, "problem": f"{type(error).__name__}: {str(error)[:200]}"}
            entry["seconds"] = round(time.time() - begin, 3)
            decided.append(entry)
            if number % 100 == 0 or number == len(cases):
                print(f"    {number:,} of {len(cases):,} {unit}s, {(time.time() - start) / number:.2f} seconds per {unit}", flush=True)
        model.train(was_training)
        spent["deciding"] += time.time() - start
        return decided

    def after_pass(number: int) -> None:
        cases = data["calibration"]
        print(f"\nAfter pass {number} of {args.passes}: {len(cases):,} court cases of the split calibration", flush=True)
        decided = decide(cases)
        result["calibration"][str(number)] = decided
        for name, count in right_counts(cases, decided).items():
            print(f"    {PLAIN.get(name, name):<18}{count:,} of {len(cases):,} right", flush=True)

    # 3. Train. After every pass but the last one, the model decides the split calibration.
    class Progress(TrainerCallback):
        def __init__(self):
            self.measured = 0

        def on_log(self, arguments, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                minutes = (time.time() - start - spent["deciding"]) / 60
                print(f"    training step {state.global_step:>5,} of {steps:,}, loss {logs['loss']:.3f}, {minutes:.1f} minutes", flush=True)

        def on_step_begin(self, arguments, state, control, **kwargs):
            # A pass is complete when the next training step begins.
            done = state.global_step // per_pass
            if done > self.measured and state.global_step % per_pass == 0:
                self.measured = done
                after_pass(done)

    arguments = TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=CASES_PER_STEP // 2,
        warmup_steps=min(WARMUP_STEPS, steps // 10),
        max_steps=steps,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="constant_with_warmup",
        weight_decay=0.01,
        bf16=gpu and torch.cuda.is_bf16_supported(),
        fp16=gpu and not torch.cuda.is_bf16_supported(),
        logging_steps=max(1, min(50, steps // 4)),
        disable_tqdm=True,
        save_strategy="no",
        output_dir=str(work / "outputs"),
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
    seconds = time.time() - start - spent["deciding"]
    result.update(
        training_seconds=round(seconds),
        seconds_per_training_step=round(seconds / steps, 2),
        loss=[[entry["step"], round(float(entry["loss"]), 4)] for entry in trainer.state.log_history if "loss" in entry],
    )

    # 4. The trained model decides: the split calibration once more, then the split test, then the five messages.
    FastDecisionModel.for_inference(model)
    after_pass(args.passes)
    print(f"\nThe split test: {len(data['test']):,} court cases", flush=True)
    result["test"] = decide(data["test"])
    for name, count in right_counts(data["test"], result["test"]).items():
        print(f"    {PLAIN.get(name, name):<18}{count:,} of {len(data['test']):,} right", flush=True)
    print(f"\nThe five messages of chapter 1: {len(MESSAGES)} messages with {len(OTHER_QUESTIONS)} questions each", flush=True)
    messages = [{"state": message["state"], "questions": OTHER_QUESTIONS} for message in MESSAGES]
    result["messages"] = decide(messages, unit="message")
    if gpu:
        result["gpu_memory_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)

    # 5. Save what the training produced: the adapter, the decision head and the tokenizer.
    folder = work / "model"
    model.save_pretrained(str(folder))
    result["files"] = sorted(file.name for file in folder.iterdir())
    (work / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved the adapter and the decision head: {', '.join(result['files'])}", flush=True)


# ----- the main process: it loads the court cases, starts the training and uploads the result -----


def load_training_rows(repo: str, count: int) -> list[dict]:
    """Training court cases as the dataset stores them, in the order of the exploration."""
    from datasets import load_dataset

    data = load_dataset(repo, CONFIG, split="train").shuffle(seed=7)
    data = data.select(range(min(count, len(data))))
    return [{"state": row["state"], "questions": row["questions"], "gold": row["gold"]} for row in data]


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
                "year": row.get("year"),
                "questions": json.loads(row["questions"]),
                "gold": {name: label(value) for name, value in gold.items()},
            }
        )
    return cases


def decision_rows(cases: list[dict], decided: list[dict], hardware: str) -> list[dict]:
    """One row per question of a case, in the format of scripts/evaluate_gpu.py."""
    rows = []
    for case, entry in zip(cases, decided):
        for name, question in case["questions"].items():
            chances = (entry["probabilities"] or {}).get(name) or {}
            answer = chosen(chances)
            rows.append(
                {
                    "id": case["id"],
                    "question": name,
                    "type": question["type"],
                    "gold": case["gold"][name],
                    "answer": answer,
                    "confidence": chances[answer] if chances else None,
                    "probabilities": json.dumps(chances, ensure_ascii=False),
                    "problem": entry["problem"] if not chances else "",
                    "seconds": entry["seconds"],
                    "state_chars": case["state_chars"],
                    "cut": case["cut"],
                    "hardware": hardware,
                }
            )
    return rows


def attempt(action, what: str) -> str:
    """Try an upload up to four times. Returns an empty text, or the last problem."""
    problem = ""
    for round_number in range(4):
        try:
            action()
            return ""
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            problem = f"{type(error).__name__}: {lines[-1][:300] if lines else ''}"
            print(f"    {what} failed, attempt {round_number + 1} of 4: {problem}", flush=True)
            time.sleep(20 * (round_number + 1))
    return problem


def years(cases: list[dict]) -> str:
    found = sorted({case["year"] for case in cases if case.get("year")})
    if not found:
        return ""
    return f"{found[0]}" if found[0] == found[-1] else f"{found[0]} to {found[-1]}"


def score_split(cases: list[dict], decided: list[dict]) -> dict:
    """Per question: the count of right answers, the baseline and what the model answers."""
    scores = {}
    for name, right in right_counts(cases, decided).items():
        most, count = baseline(cases, name)
        answers = Counter(chosen((entry["probabilities"] or {}).get(name)) for entry in decided)
        scores[name] = {"right": right, "cases": len(cases), "baseline_answer": most, "baseline_right": count, "answers": dict(answers.most_common())}
    return scores


def score_messages(decided: list[dict]) -> dict:
    """Per question of the five messages: the answers of the model, and how many are correct."""
    scores = {}
    for name in OTHER_QUESTIONS:
        answers = [chosen((entry["probabilities"] or {}).get(name)) for entry in decided]
        correct = [message["correct"][name] for message in MESSAGES]
        scores[name] = {"answers": answers, "correct": correct, "right": sum(a == c for a, c in zip(answers, correct))}
    return scores


def summary(args, data: dict, result: dict) -> dict:
    """Everything that the report and the card show, without the single answers."""
    measured = {key: value for key, value in result.items() if key not in ("calibration", "test", "messages", "files")}
    measured.update(
        date=f"{time.gmtime().tm_mday} {time.strftime('%B %Y', time.gmtime())}",
        dataset=args.repo,
        learning_rate=LEARNING_RATE,
        lora_rank=LORA_RANK,
        seed=SEED,
        max_tokens=args.max_length,
        max_state_chars=MAX_STATE_CHARS,
        calibration_years=years(data["calibration"]),
        test_years=years(data["test"]),
        calibration={number: score_split(data["calibration"], decided) for number, decided in result["calibration"].items()},
        test=score_split(data["test"], result["test"]),
        messages=score_messages(result["messages"]),
        seconds_per_case=round(sum(entry["seconds"] for entry in result["test"]) / len(result["test"]), 3),
        without_answer=sum(1 for entry in result["test"] if not entry["probabilities"]),
    )
    return measured


def report(measured: dict, notes: list[str]) -> None:
    """The result of the Job, at the end of its log."""
    passes = sorted(measured["calibration"], key=int)
    last = measured["calibration"][passes[-1]]
    cases = next(iter(last.values()))["cases"]
    print("\n===== TRAINING RESULT =====")
    print(
        f"{measured['model']} after {measured['training_steps']:,} training steps: {measured['passes']} passes over "
        f"{measured['training_cases']:,} court cases, on {measured['hardware']}"
    )
    print(f"\nThe split calibration, {cases:,} court cases")
    print(f"    {'':<18}" + "".join(f"{'after pass ' + number:<16}" for number in passes) + "always the same answer")
    for name, score in last.items():
        cells = "".join(f"{measured['calibration'][number][name]['right']:,} of {cases:,}".ljust(16) for number in passes)
        print(f"    {PLAIN.get(name, name):<18}{cells}{score['baseline_right']:,} of {cases:,} ({say(score['baseline_answer'])})")
    cases = next(iter(measured["test"].values()))["cases"]
    print(f"\nThe split test, {cases:,} court cases")
    print(f"    {'':<18}{'right':<16}always the same answer")
    for name, score in measured["test"].items():
        right = f"{score['right']:,} of {cases:,}"
        print(f"    {PLAIN.get(name, name):<18}{right:<16}{score['baseline_right']:,} of {cases:,} ({say(score['baseline_answer'])})")
    print("\nThe five messages of chapter 1, with questions that the training never saw")
    for name, score in measured["messages"].items():
        same = f", the answer is always {score['answers'][0]}" if len(set(score["answers"])) == 1 else ""
        print(f"    {name:<18}{score['right']} of {len(score['answers'])} right{same}")
    print()
    for note in notes:
        print(f"    {note}")
    print("===== END =====", flush=True)


def card(args, measured: dict, questions: dict, licence: str) -> str:
    """The model card, filled with what this run measured."""
    name = args.model_repo.split("/")[-1] if args.model_repo else "swiss-german-decisions-qwen3.5-0.8b"
    repo = args.model_repo or "YOUR_NAME/" + name
    last = measured["calibration"][max(measured["calibration"], key=int)]
    test_cases = next(iter(measured["test"].values()))["cases"]
    calibration_cases = next(iter(last.values()))["cases"]

    lines = [
        "---",
        "license: apache-2.0",
        f"base_model: {measured['model']}",
        "base_model_relation: adapter",
        "library_name: peft",
        "language:",
        "- de",
        "datasets:",
        f"- {measured['dataset']}",
        "tags:",
        "- decision-model",
        "- unsloth",
        "- lora",
        "- legal",
        "- switzerland",
        "---",
        f"# {name}",
        "",
        "A small decision model for two questions about Swiss court cases in German. It is a specialist: "
        "it was trained for these two questions and for no others.",
        "",
        "| | |",
        "| --- | --- |",
        f"| Base model | [`{measured['model']}`](https://huggingface.co/{measured['model']}) |",
        "| This repo holds | A LoRA adapter and a decision head. The base model is loaded from its own repo |",
        f"| Training data | The split `train` of [`{measured['dataset']}`](https://huggingface.co/datasets/{measured['dataset']}), "
        f"config `{CONFIG}`: {measured['training_cases']:,} court cases |",
        f"| Made with | Chapter 5 of the tutorial [A Hugging Face tour with German decision models]({TUTORIAL}), "
        "by the script `scripts/train_and_publish.py` |",
        "",
        "## The two questions",
        "",
        "The model reads the facts of a court case and returns a probability for every allowed answer.",
        "",
        "| Question | Type | Instructions | Allowed answers |",
        "| --- | --- | --- | --- |",
    ]
    for question_name, question in questions.items():
        allowed = ", ".join(f"`{option}`" for option in question["criteria"]) if question["type"] == "choice" else "yes, no"
        lines.append(f"| `{question_name}` | {question['type']} | {question.get('instructions', '')} | {allowed} |")

    period = f", which are from the years {measured['test_years']}," if measured["test_years"] else ""
    lines += [
        "",
        "## Results",
        "",
        f"The training Job measured its own model on {measured['date']}. The {test_cases:,} court cases of the split `test`{period} "
        "took no part in the training. The baseline is the share that \"always the same answer\" gets right.",
        "",
        "| Question | Right | 95% interval | Baseline | Whole interval above the baseline |",
        "| --- | --- | --- | --- | --- |",
    ]
    for question_name, score in measured["test"].items():
        low, high = interval(score["right"], score["cases"])
        share = score["baseline_right"] / score["cases"]
        lines.append(
            f"| `{question_name}` | {score['right'] / score['cases']:.1%}, {score['right']:,} of {score['cases']:,} | {low:.1%} to {high:.1%} | "
            f"{share:.1%} (`{score['baseline_answer']}`) | {'yes' if low > share else 'no'} |"
        )
    period = f", which are from the years {measured['calibration_years']}" if measured["calibration_years"] else ""
    passes = sorted(measured["calibration"], key=int)
    lines += [
        "",
        "A \"no\" in the last column means that the model has not shown that it is better on this question than always giving "
        "the same answer.",
        "",
        f"During the training, on the {calibration_cases:,} court cases of the split `calibration`{period}:",
        "",
        "| Question | " + " | ".join(f"After pass {number}" for number in passes) + " | Baseline |",
        "| --- | " + " | ".join("---" for _ in passes) + " | --- |",
    ]
    for question_name, score in last.items():
        cells = " | ".join(f"{measured['calibration'][number][question_name]['right']:,} of {calibration_cases:,}" for number in passes)
        lines.append(f"| `{question_name}` | {cells} | {score['baseline_right']:,} of {calibration_cases:,} (`{score['baseline_answer']}`) |")

    lines += [
        "",
        "## Limits",
        "",
        "- **Two questions.** The training used only the two questions above. The Job also asked the trained model three other "
        "questions about five short messages to a municipal administration. The table shows what came back.",
        f"- **These texts.** The model was trained on the facts of Swiss court decisions in German. In training a court case is read "
        f"up to {measured['max_tokens']:,} tokens. The results above were measured with every court case cut at "
        f"{measured['max_state_chars']:,} characters.",
        "- **The confidence.** No temperature was fitted. Whether the probabilities can be believed is a separate measurement, "
        "and the tutorial does it in chapter 4 for other models.",
        "",
        "| Other question | Type | Right, of 5 messages | Answers of the model |",
        "| --- | --- | --- | --- |",
    ]
    for question_name, score in measured["messages"].items():
        lines.append(
            f"| `{question_name}` | {OTHER_QUESTIONS[question_name]['type']} | {score['right']} | {', '.join(f'`{answer}`' for answer in score['answers'])} |"
        )

    minutes = measured["training_seconds"] / 60
    lines += [
        "",
        "## How to use it",
        "",
        "The model loads through [Unsloth](https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth), "
        "which puts the adapter and the decision head back on the base model.",
        "",
        "```python",
        "import unsloth  # before transformers",
        "",
        "try:",
        "    from unsloth import FastDecisionModel",
        "except ImportError:  # on a machine without a GPU the class is found here",
        "    from unsloth.models.decision import FastDecisionModel",
        "",
        f'model, tokenizer = FastDecisionModel.from_pretrained("{repo}")',
        "FastDecisionModel.for_inference(model)",
        "",
        "questions = {",
    ]
    for question_name, question in questions.items():
        lines.append(f"    {json.dumps(question_name)}: {json.dumps(question, ensure_ascii=False)},")
    lines += [
        "}",
        'state = "..."  # the facts of a court case, in German',
        "answers = FastDecisionModel.predict(model, tokenizer, state, questions)",
        "```",
        "",
        "## Training",
        "",
        "| | |",
        "| --- | --- |",
        f"| Training steps | {measured['training_steps']:,} of {CASES_PER_STEP} court cases: {measured['passes']} passes over {measured['training_cases']:,} court cases |",
        f"| Learning rate | {measured['learning_rate']:g}, constant after {WARMUP_STEPS} warm-up steps |",
        f"| LoRA | rank {measured['lora_rank']}, alpha {measured['lora_rank']} |",
        f"| Parameters | {measured['parameters_trained'] / 1e6:.0f} million trained, of {measured['parameters'] / 1e6:.0f} million |",
        f"| Seed | {measured['seed']} |",
        f"| Hardware and time | {measured['hardware']}, {minutes:.0f} minutes of training, {measured['seconds_per_training_step']:.2f} seconds per training step |",
        f"| Unsloth | {measured['unsloth']} |",
        "",
        "The file `training_results.json` in this repo holds these numbers and the loss during the training.",
        "",
        "## Licence",
        "",
        f"The model is under Apache-2.0, like its base model. The training data has its own licence{licence}, stated on "
        f"[its card](https://huggingface.co/datasets/{measured['dataset']}).",
        "",
    ]
    return "\n".join(lines)


def dataset_licence(api, repo: str) -> str:
    """The licence that the card of the dataset names, as text for the model card. Empty if none is found."""
    try:
        licence = getattr(api.dataset_info(repo).card_data, "license", None)
    except Exception:
        return ""
    names = {"cc-by-sa-4.0": "CC BY-SA 4.0"}
    licence = licence[0] if isinstance(licence, list) and licence else licence
    return f", {names.get(licence, licence)}" if isinstance(licence, str) and licence else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", help="your dataset from chapter 2, YOUR_NAME/swiss-german-decisions")
    parser.add_argument("--answers", help="your answers repo from chapter 4, YOUR_NAME/swiss-german-decisions-answers")
    parser.add_argument("--model-repo", help="the repo for the trained model, YOUR_NAME/swiss-german-decisions-qwen3.5-0.8b")
    parser.add_argument("--out", help="local folder for the answers and the model, as well as or instead of the two repos")
    parser.add_argument("--private", action="store_true", help="create the repos as private")
    parser.add_argument("--model", default=MODEL, help="a plain chat model that Unsloth can load")
    parser.add_argument("--cases", type=int, default=4000, help="training court cases")
    parser.add_argument("--passes", type=int, default=2, help="passes over the training court cases")
    parser.add_argument("--limit", type=int, help="only the first court cases of each split, for a trial run")
    parser.add_argument("--max-length", type=int, default=MAX_TOKENS, help="tokens per court case in training")
    parser.add_argument("--minutes", type=int, default=80, help="time limit for the training process")
    parser.add_argument("--work", help="internal: the folder that the two processes share")
    parser.add_argument("--inside", action="store_true", help="internal: this is the training process")
    args = parser.parse_args()

    if args.inside:
        train(args)
        return
    if not args.repo:
        parser.error("give --repo, your dataset from chapter 2")
    if not args.out and not (args.answers and args.model_repo):
        parser.error("give --answers and --model-repo, or --out, otherwise the result is lost")
    if args.cases % CASES_PER_STEP or args.cases < CASES_PER_STEP or args.passes < 1:
        parser.error(f"--cases has to be a multiple of {CASES_PER_STEP}, and --passes at least 1")

    api = None
    if args.answers or args.model_repo:
        # Create the repos now. An access token that may not write fails here, and not after the training.
        from huggingface_hub import HfApi

        api = HfApi()
        if args.model_repo:
            print(f"the model goes to {api.create_repo(args.model_repo, private=args.private, exist_ok=True)}", flush=True)
        if args.answers:
            url = api.create_repo(args.answers, repo_type="dataset", private=args.private, exist_ok=True)
            print(f"answers go to {url}", flush=True)

    data = {
        "train": load_training_rows(args.repo, args.cases),
        "calibration": load_cases(args.repo, "calibration", args.limit),
        "test": load_cases(args.repo, "test", args.limit),
    }
    if len(data["train"]) < args.cases:
        sys.exit(f"The split train of {args.repo} has only {len(data['train']):,} court cases, --cases asks for {args.cases:,}.")
    print(
        f"{len(data['train']):,} training court cases, {len(data['calibration']):,} of the split calibration "
        f"and {len(data['test']):,} of the split test, from {args.repo}",
        flush=True,
    )
    work = Path(tempfile.mkdtemp(prefix="chapter5-"))
    (work / "cases.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    # The training process gets no access token. It reads the court cases from a file and the base model from its public repo.
    environment = {key: value for key, value in os.environ.items() if "TOKEN" not in key}
    environment["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    command = ["uv", "run", "--no-project"]
    for requirement in REQUIREMENTS:
        command += ["--with", requirement]
    command += ["python", __file__, "--inside", "--work", str(work), "--model", args.model]
    command += ["--passes", str(args.passes), "--max-length", str(args.max_length)]
    print("\n===== the training process =====", flush=True)
    started = time.time()
    try:
        code = subprocess.run(command, env=environment, timeout=args.minutes * 60).returncode
        problem = "" if code == 0 else f"the training process ended with an error (exit code {code}), see the lines above"
    except subprocess.TimeoutExpired:
        problem = f"the training process was stopped after {args.minutes} minutes"
    if not problem and not (work / "result.json").exists():
        problem = "the training process wrote no result"
    if problem:
        print(f"\ndone, with errors: {problem}", flush=True)
        sys.exit(1)

    result = json.loads((work / "result.json").read_text(encoding="utf-8"))
    measured = summary(args, data, result)
    measured["job_minutes"] = round((time.time() - started) / 60, 1)
    last_pass = max(result["calibration"], key=int)
    answers = {
        "calibration": decision_rows(data["calibration"], result["calibration"][last_pass], result["hardware"]),
        "test": decision_rows(data["test"], result["test"], result["hardware"]),
    }
    folder = work / "model"
    licence = dataset_licence(api, args.repo) if api else ""
    (folder / "README.md").write_text(card(args, measured, data["test"][0]["questions"], licence), encoding="utf-8")
    (folder / "training_results.json").write_text(json.dumps(measured, ensure_ascii=False, indent=1), encoding="utf-8")

    from datasets import Dataset

    problems, notes = [], []
    print("\n===== the uploads =====", flush=True)
    if args.out:
        out = Path(args.out)
        for split, rows in answers.items():
            path = out / "answers" / WAY / f"{split}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            Dataset.from_list(rows).to_parquet(str(path))
            print(f"    saved {len(rows):,} rows to {path}", flush=True)
        shutil.copytree(folder, out / "model", dirs_exist_ok=True)
        print(f"    saved the model to {out / 'model'}", flush=True)
        notes.append(f"the answers and the model are in {out}")
    if args.answers:
        for split, rows in answers.items():
            failed = attempt(
                lambda: Dataset.from_list(rows).push_to_hub(args.answers, config_name=WAY, split=split, private=args.private),
                f"the upload of the answers, split {split}",
            )
            if failed:
                problems.append(f"the answers of the split {split} were not pushed")
            else:
                print(f"    pushed {len(rows):,} rows to {args.answers}, config {WAY}, split {split}", flush=True)
        notes.append(f"the answers: https://huggingface.co/datasets/{args.answers}, config {WAY}")
    if args.model_repo:
        failed = attempt(
            lambda: api.upload_folder(folder_path=str(folder), repo_id=args.model_repo, commit_message="Add the trained model and its card"),
            "the upload of the model",
        )
        if failed:
            problems.append("the model was not pushed")
        else:
            print(f"    pushed {len(list(folder.iterdir()))} files to {args.model_repo}", flush=True)
        notes.append(f"the model: https://huggingface.co/{args.model_repo}")

    notes = [
        f"the training took {measured['training_seconds'] / 60:.1f} minutes, {measured['seconds_per_training_step']:.2f} seconds per training step",
        f"loss {measured['loss'][0][1]:.3f} at the first report, {measured['loss'][-1][1]:.3f} at the last" if measured["loss"] else "no loss was reported",
        f"{measured['seconds_per_case']:.2f} seconds per court case when the model decides",
    ] + ([f"{measured['gpu_memory_peak_gb']} GB of GPU memory at the peak"] if "gpu_memory_peak_gb" in measured else []) + (
        [f"{measured['without_answer']} court cases of the split test got no answer, they count as wrong"] if measured["without_answer"] else []
    ) + notes
    report(measured, notes)
    shutil.rmtree(work, ignore_errors=True)
    print("\ndone" if not problems else f"\ndone, with errors: {', '.join(problems)}", flush=True)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
