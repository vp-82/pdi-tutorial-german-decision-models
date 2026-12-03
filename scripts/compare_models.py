# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "datasets>=4",
# ]
# ///
"""Chapter 4, step 10: all models that answered the court cases, in one table.

Reads the answers repo and shows the models of chapter 4: its three ways and the
smaller decision models from scripts/evaluate_candidates.py.

    uv run scripts/compare_models.py --answers YOUR_NAME/swiss-german-decisions-answers

An answers repo can hold more configs, for example the trained model of chapter 5.
The table leaves them out and names them in a line below it. For the details of
any config, pass its name to scripts/score.py with --ways.
"""

import argparse

import score

# config name: what the model is, and its parameters in billions (from the model cards).
MODELS = {
    "vela-pico-150m": ("Vela 3.1 pico 150m", 0.15),
    "vela-pico-380m": ("Vela 3.1 pico 380m", 0.38),
    "d1-omni-600m": ("Liquid d1-omni-600M", 0.59),
    "d3-lite": ("vLLM-SR d3-lite", 0.85),
    "d1-2b": ("Liquid d1-2B", 1.92),
    "pplx-flash": ("pplx-decider-flash v1.2", 4.54),
    "strands": ("Strands Decider v2 E4B", 8.0),
    "pipeline": ("Gemma 4 E4B, plain, through the pipeline", 8.0),
    "hosted": ("Gemma 4 31B, hosted, writes JSON", 30.7),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--answers", help="dataset repo with the answers, YOUR_NAME/swiss-german-decisions-answers")
    parser.add_argument("--folder", help="local folder with the answers, for example build/answers")
    args = parser.parse_args()
    if bool(args.answers) == bool(args.folder):
        parser.error("give either --answers or --folder")

    loaded = score.load_answers(args.answers, args.folder, [])
    found = [way for way, split in loaded if split == "test"]
    ways = [way for way in found if way in MODELS]
    others = sorted(way for way in found if way not in MODELS)
    if not ways:
        raise SystemExit("No answers of a model of chapter 4 found for the test split.")
    ways.sort(key=lambda way: (MODELS[way][1], way))
    fullest = max(ways, key=lambda way: len(loaded[(way, "test")]))
    questions = list(dict.fromkeys(row["question"] for row in loaded[(fullest, "test")]))
    baselines = {question: score.majority(score.of_question(loaded[(fullest, "test")], question)) for question in questions}

    print("\nAlways the same answer: " + ", ".join(f"{q} {share:.1%} ({answer})" for q, (answer, share) in baselines.items()))
    print("A star marks a score whose 95% interval lies above that baseline. The gap is the calibration error")
    print("of the confidence as delivered, in percentage points.\n")

    header = f"  {'model':<42}{'billion':<9}{'cases':<7}{'seconds':<9}{'hardware':<13}"
    for question in questions:
        header += f"{question + ' right':<17}{'gap':<7}"
    header += "says approved   no answer"
    print(header)
    for way in ways:
        rows = loaded[(way, "test")]
        name, size = MODELS[way]
        cases = {row["id"]: row["seconds"] for row in rows}
        seconds = sum(cases.values()) / len(cases)
        hardware = (rows[0].get("hardware") or "")[:12]
        line = f"  {name[:41]:<42}{(f'{size:g}' if size else ''):<9}{len(cases):<7,}{seconds:<9.2f}{hardware:<13}"
        for question in questions:
            selected = score.of_question(rows, question)
            right = sum(score.is_right(row) for row in selected)
            low, _ = score.interval(right, len(selected))
            star = " *" if low > baselines[question][1] else ""
            points = score.pairs(selected)
            gap = f"{score.calibration_error(points) * 100:.1f}" if points else ""
            line += f"{f'{right / len(selected):.1%}{star}':<17}{gap:<7}"
        approved = score.of_question(rows, "approved")
        says = sum(row["answer"] == "ja" for row in approved)
        line += f"{f'{says:,} of {len(approved):,}':<16}{sum(1 for row in rows if not row['answer'])}"
        print(line.rstrip())
    wanted = sum(row["gold"] == "ja" for row in score.of_question(loaded[(fullest, "test")], "approved"))
    print(f"\n  Appeals that were approved: {wanted:,} of {len(score.of_question(loaded[(fullest, 'test')], 'approved')):,}.")
    print("  Seconds are per court case, on the hardware named. For the hosted model per request.")
    if others:
        print(f"  Not in this table, because they are no models of chapter 4: {', '.join(others)}. scripts/score.py reads them with --ways.")


if __name__ == "__main__":
    main()
