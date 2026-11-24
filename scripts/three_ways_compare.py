# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Chapter 3: the three ways side by side.

Reads the results of way 1 from the file that three_ways_hosted.py saved,
and the results of ways 2 and 3 from the log of the Job:

    hf jobs logs JOB_ID > build/three_ways/job.log
    uv run scripts/three_ways_compare.py

A way that has not run yet shows up as an empty column.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

from three_ways_gpu import MARKER, headline

COLUMNS = {"hosted": "way 1, hosted LLM", "pipeline": "way 2, plain model", "strands": "way 3, decision model"}
WIDTH = 30


def read_hosted(path: Path) -> tuple[dict, dict]:
    """The cases and the summary of way 1."""
    if not path.exists():
        return {}, {}
    result = json.loads(path.read_text(encoding="utf-8"))
    return {record["case"]: record for record in result["cases"]}, {"model": result["model"]}


def read_log(path: Path) -> tuple[dict, dict]:
    """The cases and the summaries of ways 2 and 3, from the result lines in the Job log."""
    cases, summaries = {"pipeline": {}, "strands": {}}, {"pipeline": {}, "strands": {}}
    if not path.exists():
        return cases, summaries
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if MARKER not in line:
            continue
        record = json.loads(line[line.index(MARKER) + len(MARKER) :])
        if record.get("summary"):
            summaries[record["way"]] = record
        else:
            cases[record["way"]][record["case"]] = record
    return cases, summaries


def cell(way: str, record: dict | None, question: str, correct: str) -> str:
    """What one way answered to one question, marked when it differs from the correct answer."""
    if record is None:
        return ""
    answer = record["answers"].get(question)
    if answer is None:
        return "no usable answer *"
    if way == "hosted":
        label = answer["answer"]
        detail = f"(says {answer['confidence']:.2f})" if answer["confidence"] is not None else ""
    else:
        label, probability = headline(answer)
        detail = f"{probability:.2f}"
    return f"{label} {detail}".strip() + ("" if label == correct else " *")


def average(records: dict, prefix: str, field: str, digits: int = 2) -> str:
    """The mean of one field over the messages or over the court cases."""
    values = [record[field] for name, record in records.items() if name.startswith(prefix) and field in record]
    return f"{mean(values):.{digits}f}" if values else ""


def row(label: str, values: list[str], correct: str | None = None) -> str:
    """One line of a table. The tables of the cases have a column for the correct answer."""
    middle = "" if correct is None else f"{correct:<18}"
    return (f"  {label:<24}{middle}" + "".join(f"{value:<{WIDTH}}" for value in values)).rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--hosted", default="build/three_ways/hosted.json", help="results of way 1")
    parser.add_argument("--log", default="build/three_ways/job.log", help="log of the Job with ways 2 and 3")
    args = parser.parse_args()

    hosted, hosted_summary = read_hosted(Path(args.hosted))
    from_log, summaries = read_log(Path(args.log))
    cases = {"hosted": hosted, **from_log}
    summaries = {"hosted": hosted_summary, **summaries}
    if not any(cases.values()):
        raise SystemExit(
            f"No results found. Expected {args.hosted} from three_ways_hosted.py "
            f"and {args.log} from `hf jobs logs JOB_ID`."
        )

    names = list(dict.fromkeys(name for records in cases.values() for name in records))
    for name in names:
        present = [records[name] for records in cases.values() if name in records]
        print(f"\n{name}: {present[0]['text']}")
        print(row("", list(COLUMNS.values()), correct="correct"))
        for question, correct in present[0]["correct"].items():
            cells = [cell(way, cases[way].get(name), question, correct) for way in COLUMNS]
            print(row(question, cells, correct=correct))
    print("\n  * differs from the correct answer")

    print("\nModels")
    for way, title in COLUMNS.items():
        print(row(title, [summaries[way].get("model", "not run yet")]))

    print("\nWhat one decision takes")
    print(row("", list(COLUMNS.values())))
    print(row("seconds per message", [average(cases[way], "message", "seconds") for way in COLUMNS]))
    print(row("seconds per court case", [average(cases[way], "court case", "seconds") for way in COLUMNS]))
    tokens = [
        f"{average(hosted, prefix, 'prompt_tokens', 0)} in, {average(hosted, prefix, 'completion_tokens', 0)} out"
        if hosted
        else ""
        for prefix in ("message", "court case")
    ]
    print(row("tokens per message", [tokens[0], "", ""]))
    print(row("tokens per court case", [tokens[1], "", ""]))
    problems = sum(bool(record["problems"]) for record in hosted.values())
    print(row("replies with problems", [f"{problems} of {len(hosted)}" if hosted else "", "", ""]))


if __name__ == "__main__":
    main()
