# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "datasets>=4",
# ]
# ///
"""Chapter 4: how often each way is right, and how far its confidence can be trusted.

Reads the answers of the three ways, from the Hub or from a local folder:

    uv run scripts/score.py --answers YOUR_NAME/swiss-german-decisions-answers
    uv run scripts/score.py --folder build/answers

A way that has not run yet is left out.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

WAYS = {"hosted": "way 1, hosted LLM", "pipeline": "way 2, plain model", "strands": "way 3, decision model"}
SPLITS = ["calibration", "test"]
THRESHOLDS = [0.5, 0.8, 0.9, 0.95, 0.99]
TEMPERATURES = [round(0.25 * 1.05**step, 3) for step in range(132)]  # 0.25 to about 150, in steps of 5%
WIDTH = 30


def title(way: str) -> str:
    """The name of a way in the tables. A config that is not one of the three ways keeps its own name."""
    return WAYS.get(way, way)


def load_answers(answers: str | None, folder: str | None, ways: list[str] | None = None) -> dict:
    """Answers as {(way, split): rows}, with the probabilities parsed.

    By default the three ways of chapter 4. Pass a list of config names for others,
    or an empty list for every config that exists.
    """
    from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset

    loaded = {}
    configs = None if folder else get_dataset_config_names(answers)
    if ways is None:
        ways = list(WAYS)
    elif not ways:
        ways = sorted(path.name for path in Path(folder).iterdir() if path.is_dir()) if folder else configs
    for way in ways:
        for split in SPLITS:
            if folder:
                path = Path(folder) / way / f"{split}.parquet"
                if not path.exists():
                    continue
                data = load_dataset("parquet", data_files=str(path), split="train")
            else:
                if way not in configs or split not in get_dataset_split_names(answers, way):
                    continue
                data = load_dataset(answers, way, split=split)
            loaded[(way, split)] = [dict(row, probabilities=json.loads(row["probabilities"])) for row in data]
    return loaded


def of_question(rows: list[dict], question: str) -> list[dict]:
    return [row for row in rows if row["question"] == question]


def is_right(row: dict) -> bool:
    """A decision without a usable answer counts as wrong."""
    return row["answer"] == row["gold"]


def interval(right: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson interval: where the true share lies with 95% certainty, given this sample."""
    share = right / total
    centre = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return centre - half, centre + half


def majority(rows: list[dict]) -> tuple[str, float]:
    """The most frequent correct answer and its share: what "always the same answer" scores."""
    answer, count = Counter(row["gold"] for row in rows).most_common(1)[0]
    return answer, count / len(rows)


def pairs(rows: list[dict]) -> list[tuple[float, bool]]:
    """For every decision with a confidence: the confidence, and whether the answer was right."""
    return [(row["confidence"], is_right(row)) for row in rows if row["confidence"] is not None]


def reliability(points: list[tuple[float, bool]], bins: int = 10) -> list[dict]:
    """Sort the decisions into ten bins by confidence. Per bin: how many, mean confidence, share right."""
    table = []
    for number in range(bins):
        low, high = number / bins, (number + 1) / bins
        inside = [(c, r) for c, r in points if low < c <= high or (number == 0 and c == 0)]
        if inside:
            table.append(
                {
                    "bin": f"{low:.1f} to {high:.1f}",
                    "count": len(inside),
                    "confidence": sum(c for c, _ in inside) / len(inside),
                    "right": sum(r for _, r in inside) / len(inside),
                }
            )
    return table


def calibration_error(points: list[tuple[float, bool]], bins: int = 10) -> float:
    """Expected calibration error: the average gap between confidence and accuracy, over ten bins."""
    table = reliability(points, bins)
    return sum(entry["count"] / len(points) * abs(entry["confidence"] - entry["right"]) for entry in table)


def brier(points: list[tuple[float, bool]]) -> float:
    """Brier score of the confidence: the mean squared distance to 1 (right) or 0 (wrong)."""
    return sum((confidence - right) ** 2 for confidence, right in points) / len(points)


def rescale(chances: dict[str, float], temperature: float) -> dict[str, float]:
    """Temperature scaling. Above 1 it flattens a distribution, below 1 it sharpens it."""
    powered = {answer: p ** (1 / temperature) for answer, p in chances.items()}
    total = sum(powered.values())
    return {answer: value / total for answer, value in powered.items()} if total else chances


def with_temperature(rows: list[dict], temperature: float) -> list[dict]:
    """The same answers with rescaled confidence. The answer itself never changes."""
    scaled = []
    for row in rows:
        if len(row["probabilities"]) > 1:
            chances = rescale(row["probabilities"], temperature)
            row = {**row, "probabilities": chances, "confidence": chances[row["answer"]]}
        scaled.append(row)
    return scaled


def log_loss(rows: list[dict]) -> float:
    """Mean negative log probability of the correct answer. Lower is better."""
    losses = [-math.log(max(row["probabilities"].get(row["gold"], 0.0), 1e-12)) for row in rows]
    return sum(losses) / len(losses)


def fit_temperature(rows: list[dict]) -> float | None:
    """The temperature with the lowest log loss on these rows. None if there is nothing to scale."""
    rows = [row for row in rows if len(row["probabilities"]) > 1]
    if not rows:
        return None
    return min(TEMPERATURES, key=lambda temperature: log_loss(with_temperature(rows, temperature)))


def decided_above(points: list[tuple[float, bool]], threshold: float) -> tuple[float, float | None]:
    """The share of decisions with at least this confidence, and how many of them are right."""
    decided = [right for confidence, right in points if confidence >= threshold]
    return len(decided) / len(points), (sum(decided) / len(decided) if decided else None)


def sign_test(only_first: int, only_second: int) -> float:
    """How likely a split at least this uneven is, if both ways are equally good."""
    total = only_first + only_second
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2**total)


def line(name: str, values: list[str], first: int = 20) -> str:
    return (f"  {name:<{first}}" + "".join(f"{value:<{WIDTH}}" for value in values)).rstrip()


def report(loaded: dict) -> None:
    ways = [way for way, split in loaded if split == "test"]
    if not ways:
        raise SystemExit("No answers for the test split found.")
    # The way that answered the most cases stands for the test split as a whole.
    fullest = max(ways, key=lambda way: len(loaded[(way, "test")]))
    questions = list(dict.fromkeys(row["question"] for row in loaded[(fullest, "test")]))
    cases = len({row["id"] for row in loaded[(fullest, "test")]})

    print(f"\nAccuracy on the test split, {cases:,} court cases. In brackets the 95% interval.\n")
    print(line("", ["always the same answer"] + [title(way) for way in ways]))
    answered = [len({row["id"] for row in loaded[(way, "test")]}) for way in ways]
    print(line("court cases answered", [""] + [f"{count:,}" for count in answered]))
    for question in questions:
        answer, share = majority(of_question(loaded[(fullest, "test")], question))
        cells = [f"{share:.1%} ({answer})"]
        for way in ways:
            rows = of_question(loaded[(way, "test")], question)
            right = sum(is_right(row) for row in rows)
            low, high = interval(right, len(rows))
            cells.append(f"{right / len(rows):.1%} ({low:.1%} to {high:.1%})")
        print(line(question, cells))
    unusable = [sum(1 for row in loaded[(way, "test")] if not row["answer"]) for way in ways]
    print(line("no usable answer", [""] + [f"{count} of {len(loaded[(way, 'test')]):,}" for count, way in zip(unusable, ways)]))

    print("\nWhat the ways answer on the test split, next to the correct answers.")
    for question in questions:
        print()
        print(line(question, ["correct"] + [title(way) for way in ways]))
        correct = Counter(row["gold"] for row in of_question(loaded[(fullest, "test")], question))
        given = [Counter(row["answer"] for row in of_question(loaded[(way, "test")], question)) for way in ways]
        for answer, count in correct.most_common():
            print(line(answer, [f"{count:,}"] + [f"{counter[answer]:,}" for counter in given]))

    if len(ways) > 1:
        print("\nCase by case: is one way right where the other is wrong?")
        print("The last number says how likely such a split is if both ways are equally good.")
        for question in questions:
            print(f"\n  {question}")
            for position, first in enumerate(ways):
                for second in ways[position + 1 :]:
                    one = {row["id"]: is_right(row) for row in of_question(loaded[(first, "test")], question)}
                    two = {row["id"]: is_right(row) for row in of_question(loaded[(second, "test")], question)}
                    shared = [case for case in one if case in two]
                    both = sum(one[case] and two[case] for case in shared)
                    only_one = sum(one[case] and not two[case] for case in shared)
                    only_two = sum(two[case] and not one[case] for case in shared)
                    neither = len(shared) - both - only_one - only_two
                    print(
                        f"  {title(first)} and {title(second)}: both right {both:,}, only the first {only_one}, "
                        f"only the second {only_two}, neither {neither}, likelihood {sign_test(only_one, only_two):.2f}"
                    )

    # One temperature per way and question, fitted on the calibration split.
    temperatures = {}
    for way in ways:
        for question in questions:
            calibration = of_question(loaded.get((way, "calibration"), []), question)
            temperatures[(way, question)] = fit_temperature(calibration) if calibration else None
            if temperatures[(way, question)] in (TEMPERATURES[0], TEMPERATURES[-1]):
                print(f"\nNote: the temperature of {title(way)} for {question} lies at the edge of the range tried.")

    print("\nCalibration on the test split. The gap is the expected calibration error, in percentage points.")
    for question in questions:
        print(f"\n  {question:<46}{'confidence':<14}{'right':<10}{'gap':<8}Brier")
        # For comparison: always the most frequent answer, with its share as the confidence.
        _, share = majority(of_question(loaded[(fullest, "test")], question))
        constant = share * (1 - share) ** 2 + (1 - share) * share**2
        print(f"  {'always the same answer':<46}{share:<14.1%}{share:<10.1%}{0.0:<8.1f}{constant:.3f}")
        for way in ways:
            rows = of_question(loaded[(way, "test")], question)
            versions = [("as stated" if way == "hosted" else "as it is", rows)]
            temperature = temperatures[(way, question)]
            if temperature is not None:
                versions.append((f"with temperature {temperature:.2f}", with_temperature(rows, temperature)))
            for name, version in versions:
                points = pairs(version)
                if not points:
                    continue
                confidence = sum(c for c, _ in points) / len(points)
                right = sum(r for _, r in points) / len(points)
                gap = calibration_error(points) * 100
                print(f"  {title(way) + ', ' + name:<46}{confidence:<14.1%}{right:<10.1%}{gap:<8.1f}{brier(points):.3f}")

    print("\nDecide automatically above a confidence: the share of cases decided, and how many of those are right.")
    print("Ways 2 and 3 with their temperature, where a calibration split was answered.")
    for question in questions:
        print()
        print(line(question, [title(way) for way in ways]))
        for threshold in THRESHOLDS:
            cells = []
            for way in ways:
                rows = of_question(loaded[(way, "test")], question)
                temperature = temperatures[(way, question)]
                points = pairs(with_temperature(rows, temperature) if temperature is not None else rows)
                share, right = decided_above(points, threshold) if points else (0.0, None)
                cells.append(f"{share:.0%} decided, {right:.0%} right" if right is not None else "none decided")
            print(line(f"above {threshold:.2f}", cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--answers", help="dataset repo with the answers, YOUR_NAME/swiss-german-decisions-answers")
    parser.add_argument("--folder", help="local folder with the answers, for example build/answers")
    parser.add_argument("--ways", help="config names separated by commas, the default is the three ways of chapter 4")
    args = parser.parse_args()
    if bool(args.answers) == bool(args.folder):
        parser.error("give either --answers or --folder")
    report(load_answers(args.answers, args.folder, args.ways.split(",") if args.ways else None))


if __name__ == "__main__":
    main()
