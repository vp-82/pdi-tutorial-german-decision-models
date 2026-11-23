# /// script
# requires-python = ">=3.10"
# dependencies = ["transformers>=5.23", "torch"]
# ///
"""Chapter 1: a first decision on your own machine.

Runs five German messages to a municipal administration through the
Transformers decision pipeline, on CPU, with a small general chat model.

The model has no decision head. The pipeline reads the answers off its
next-token logits. Expect the output format to be right and the quality
to be modest. That gap is the subject of the later chapters.

Usage:
    uv run scripts/first_decision.py
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# One set of typed questions, asked about every message.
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

# Five messages with the answers a clerk would give.
CASES = [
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


def main() -> None:
    # Load the model explicitly and hand the objects to the pipeline.
    # See chapter 1, Note 1, for why the one-line form is avoided here.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    decide = pipeline("decision", model=model, tokenizer=tokenizer, device="cpu")

    for number, case in enumerate(CASES, start=1):
        answers = decide({"state": case["state"], "questions": QUESTIONS})
        correct = case["correct"]
        print(f"\n[{number}] {case['state']}")

        choice = answers["stelle"]
        ranked = sorted(choice["probabilities"].items(), key=lambda item: -item[1])
        distribution = " | ".join(f"{name} {p:.2f}" for name, p in ranked)
        print(f"    stelle         {choice['choice']}  (correct: {correct['stelle']})")
        print(f"                   {distribution}")

        score = answers["dringlichkeit"]
        levels = " | ".join(
            f"{score['legend'][index]} {p:.2f}" for index, p in score["probabilities"].items()
        )
        print(f"    dringlichkeit  {score['score']:.2f} on a 0 to 2 scale  (correct: {correct['dringlichkeit']})")
        print(f"                   {levels}")

        noul = answers["beschwerde"]
        print(f"    beschwerde     {noul['noul']:.2f} probability of yes  (correct: {correct['beschwerde']})")


if __name__ == "__main__":
    main()
