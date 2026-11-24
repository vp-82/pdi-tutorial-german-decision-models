# /// script
# requires-python = ">=3.10"
# dependencies = ["datasets>=4"]
# ///
"""Chapter 2: check the dataset before anything is built on it.

Checks every row of every config and split:

    - `questions` and `gold` parse as JSON
    - `gold` answers exactly the questions that are asked
    - a choice answer is one of the offered options
    - a noul answer is true or false
    - no row id appears in more than one split of a config
    - massive_de and massive_en hold the same ids with the same answers

Usage:
    uv run scripts/check_dataset.py                       # checks the local build/ folder
    uv run scripts/check_dataset.py --repo USER/REPO_NAME # checks the published dataset
"""

import argparse
import json
from pathlib import Path

from datasets import DatasetDict, load_dataset

CONFIGS = ["swiss_de", "massive_de", "massive_en"]
SPLITS = ["train", "calibration", "test"]


def load(config: str, repo: str | None, folder: Path) -> DatasetDict | None:
    if repo:
        return load_dataset(repo, config)
    files = {split: str(folder / config / f"{split}.parquet") for split in SPLITS}
    if not all(Path(path).exists() for path in files.values()):
        return None
    return load_dataset("parquet", data_files=files)


def check_row(row: dict) -> str | None:
    """Return a description of the first problem in a row, or None."""
    try:
        questions = json.loads(row["questions"])
        gold = json.loads(row["gold"])
    except json.JSONDecodeError as error:
        return f"JSON does not parse: {error}"
    if not row["state"].strip():
        return "empty state"
    if set(questions) != set(gold):
        return f"questions {sorted(questions)} but gold {sorted(gold)}"
    for name, question in questions.items():
        answer = gold[name]
        if question["type"] == "choice" and answer not in question["criteria"]:
            return f"{name}: gold {answer!r} is not an option"
        if question["type"] == "noul" and not isinstance(answer, bool):
            return f"{name}: gold {answer!r} is not true or false"
        if question["type"] == "score" and answer not in range(len(question["criteria"])):
            return f"{name}: gold {answer!r} is not a level index"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", help="check this published dataset instead of build/")
    parser.add_argument("--folder", type=Path, default=Path("build"))
    args = parser.parse_args()

    problems = 0
    loaded: dict[str, DatasetDict] = {}
    for config in CONFIGS:
        data = load(config, args.repo, args.folder)
        if data is None:
            print(f"{config:<12} not found, skipped")
            continue
        loaded[config] = data
        seen: dict[str, str] = {}
        for split in SPLITS:
            for row in data[split]:
                problem = check_row(row)
                if problem:
                    problems += 1
                    print(f"{config}/{split} id {row['id']}: {problem}")
                if row["id"] in seen and seen[row["id"]] != split:
                    problems += 1
                    print(f"{config}: id {row['id']} is in {seen[row['id']]} and {split}")
                seen[row["id"]] = split
        sizes = ", ".join(f"{split} {len(data[split]):,}" for split in SPLITS)
        print(f"{config:<12} checked: {sizes}")

    if "massive_de" in loaded and "massive_en" in loaded:
        aligned = True
        for split in SPLITS:
            german = loaded["massive_de"][split]
            english = loaded["massive_en"][split]
            same_ids = list(german["id"]) == list(english["id"])
            same_gold = list(german["gold"]) == list(english["gold"])
            if not (same_ids and same_gold):
                aligned = False
                problems += 1
                print(f"massive {split}: German and English rows are not aligned")
        if aligned:
            print("massive      German and English are aligned row for row")
    else:
        print("massive      alignment not checked, a MASSIVE config is missing")

    if "swiss_de" in loaded:
        row = loaded["swiss_de"]["test"][0]
        print("\nOne Swiss test row:")
        print("  state     ", row["state"][:150].replace("\n", " "), "...")
        print("  questions ", row["questions"][:150], "...")
        print("  gold      ", row["gold"])

    if problems:
        raise SystemExit(f"\n{problems} problem(s) found")
    print("\nAll checks passed.")
    if not args.repo:
        print("next step: edit dataset_card.md, then")
        print("           uv run scripts/publish_dataset.py YOUR_NAME/swiss-german-decisions")


if __name__ == "__main__":
    main()
