# /// script
# requires-python = ">=3.10"
# dependencies = ["datasets>=4", "huggingface_hub>=1.0"]
# ///
"""Chapter 2: build the evaluation dataset in a local folder.

Three configs come out, each with train, calibration and test splits:

    swiss_de     Swiss court decisions in German. One state, two questions:
                 the area of law (choice) and whether the appeal is approved (noul).
    massive_de   MASSIVE utterances in German. One state, two questions:
                 the scenario (choice, 18 options) and the intent (choice, 60 options).
    massive_en   The same utterances in English, row for row.

Every row is a complete decision request:

    state      the text to decide about
    questions  JSON string, typed questions in the System One format
    gold       JSON string, the correct answer per question

Usage:
    uv run scripts/build_dataset.py                # all three configs, into build/
    uv run scripts/build_dataset.py --skip-swiss   # only the MASSIVE configs, fast
"""

import argparse
import collections
import json
import lzma
import random
import statistics
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import hf_hub_download

SWISS_SOURCE = "rcds/swiss_judgment_prediction_xl"
MASSIVE_SOURCE = "mteb/amazon_massive_intent"

# Source split -> our split. The Swiss source is split by time, which we keep.
SPLITS = {"train": "train", "validation": "calibration", "test": "test"}

LAW_AREAS = {
    "public_law": "Öffentliches Recht",
    "civil_law": "Zivilrecht",
    "penal_law": "Strafrecht",
    "social_law": "Sozialversicherungsrecht",
}

SWISS_QUESTIONS = {
    "law_area": {
        "type": "choice",
        "instructions": "Zu welchem Rechtsgebiet gehört dieser Fall?",
        "criteria": LAW_AREAS,
    },
    "approved": {
        "type": "noul",
        "instructions": "Heisst das Gericht die Beschwerde gut?",
    },
}

MASSIVE_INSTRUCTIONS = {
    "de": {
        "scenario": "Zu welchem Themenbereich gehört die Äusserung?",
        "intent": "Welche Absicht drückt die Äusserung aus?",
    },
    "en": {
        "scenario": "Which domain does the utterance belong to?",
        "intent": "Which intent does the utterance express?",
    },
}

MIN_FACTS_CHARS = 200


def read_cases(source_split: str):
    """Yield the court cases of one source file, in file order."""
    path = hf_hub_download(
        SWISS_SOURCE, f"data/huggingface/{source_split}.jsonl.xz", repo_type="dataset"
    )
    with lzma.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            yield json.loads(line)


def filter_checks(case: dict) -> dict[str, bool]:
    """The four conditions a court case has to meet."""
    return {
        "German": case.get("language") == "de",
        "one of the four law areas": case.get("law_area") in LAW_AREAS,
        "clear outcome": case.get("label") in ("approval", "dismissal"),
        "facts long enough": len(case.get("facts") or "") >= MIN_FACTS_CHARS,
    }


def is_usable(case: dict) -> bool:
    return all(filter_checks(case).values())


def to_row(case: dict) -> dict:
    """Turn one court case into one row: a state, two questions, the correct answers."""
    facts = case["facts"]
    return {
        "id": case["decision_id"],
        "state": facts,
        "questions": json.dumps(SWISS_QUESTIONS, ensure_ascii=False),
        "gold": json.dumps(
            {"law_area": case["law_area"], "approved": case["label"] == "approval"}
        ),
        "state_chars": len(facts),
        "year": int(case["year"]),
        "court": case["court"],
    }


def reservoir_sample(items, size: int, seed: int) -> list:
    """Keep a uniform random sample of `size` items from a stream of unknown length.

    The first `size` items fill the reservoir. Item number n after that replaces
    a random slot with probability size / n. In the end every item of the stream
    had the same chance to be in the sample.
    """
    rng = random.Random(seed)
    reservoir = []
    for seen, item in enumerate(items, start=1):
        if len(reservoir) < size:
            reservoir.append(item)
        else:
            slot = rng.randrange(seen)
            if slot < size:
                reservoir[slot] = item
    return reservoir


def sample_swiss(source_split: str, size: int, seed: int) -> list[dict]:
    """Read one source file completely and keep a uniform random sample.

    The file is not in random order, so taking the first rows would bias the
    sample. Reservoir sampling reads every row once and keeps `size` of them.
    """
    counts = {"read": 0, "usable": 0}

    def usable_rows():
        for case in read_cases(source_split):
            counts["read"] += 1
            if counts["read"] % 50_000 == 0:
                print(f"    {source_split}: {counts['read']:,} rows read, {counts['usable']:,} usable")
            if is_usable(case):
                counts["usable"] += 1
                yield to_row(case)

    reservoir = reservoir_sample(usable_rows(), size, seed)
    print(
        f"    {source_split}: {counts['read']:,} rows read, {counts['usable']:,} usable, "
        f"{len(reservoir):,} sampled"
    )
    reservoir.sort(key=lambda r: r["id"])
    return reservoir


def build_swiss(sizes: dict[str, int], seed: int) -> DatasetDict:
    print("swiss_de: reading the source files (about 1.5 GB on first run, cached afterwards)")
    splits = {}
    for source_split, ours in SPLITS.items():
        splits[ours] = Dataset.from_list(sample_swiss(source_split, sizes[ours], seed))
    return DatasetDict(splits)


def build_massive(sizes: dict[str, int], seed: int) -> dict[str, DatasetDict]:
    """Sample the same utterance ids in German and English."""
    print("massive_de, massive_en: loading")
    sources = {lang: load_dataset(MASSIVE_SOURCE, lang) for lang in ("de", "en")}
    intents = sorted(set(sources["en"]["train"]["label_text"]))
    # An intent such as "alarm_set" starts with its scenario, here "alarm".
    scenarios = sorted({intent.split("_")[0] for intent in intents})
    out = {lang: {} for lang in sources}
    for source_split, ours in SPLITS.items():
        ids = sources["de"][source_split]["id"]
        if ids != sources["en"][source_split]["id"]:
            raise SystemExit(f"MASSIVE {source_split}: German and English ids differ")
        rng = random.Random(seed)
        picked = sorted(rng.sample(range(len(ids)), min(sizes[ours], len(ids))))
        for lang, source in sources.items():
            questions = {
                "scenario": {
                    "type": "choice",
                    "instructions": MASSIVE_INSTRUCTIONS[lang]["scenario"],
                    "criteria": {scenario: None for scenario in scenarios},
                },
                "intent": {
                    "type": "choice",
                    "instructions": MASSIVE_INSTRUCTIONS[lang]["intent"],
                    "criteria": {intent: None for intent in intents},
                },
            }
            questions_json = json.dumps(questions, ensure_ascii=False)
            rows = []
            for row in source[source_split].select(picked):
                rows.append(
                    {
                        "id": row["id"],
                        "state": row["text"],
                        "questions": questions_json,
                        "gold": json.dumps(
                            {
                                "scenario": row["label_text"].split("_")[0],
                                "intent": row["label_text"],
                            }
                        ),
                        "state_chars": len(row["text"]),
                    }
                )
            out[lang][ours] = Dataset.from_list(rows)
    return {f"massive_{lang}": DatasetDict(splits) for lang, splits in out.items()}


def describe(name: str, config: DatasetDict) -> None:
    """Print what a reader should check before trusting the dataset."""
    print(f"\n{name}")
    for split, data in config.items():
        chars = sorted(data["state_chars"])
        median = int(statistics.median(chars))
        p90 = chars[int(0.9 * (len(chars) - 1))]
        line = f"  {split:<12}{len(data):>6,} rows   state chars median {median:,}, 90th percentile {p90:,}"
        if "year" in data.column_names:
            line += f"   years {min(data['year'])} to {max(data['year'])}"
        print(line)
        if "court" in data.column_names:
            courts = collections.Counter(data["court"]).most_common(3)
            print("      courts     " + ", ".join(f"{court} {n:,}" for court, n in courts))
        golds = [json.loads(g) for g in data["gold"]]
        for question in golds[0]:
            counts = collections.Counter(str(g[question]) for g in golds)
            top, top_n = counts.most_common(1)[0]
            share = top_n / len(golds)
            print(
                f"      {question:<10} {len(counts):>2} distinct answers,"
                f" most frequent: {top} ({share:.1%}, the majority baseline)"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--train", type=int, default=4000, help="training rows per config")
    parser.add_argument("--calibration", type=int, default=500, help="calibration rows per config")
    parser.add_argument("--test", type=int, default=1000, help="test rows per config")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path, default=Path("build"), help="local output folder")
    parser.add_argument(
        "--skip-swiss", action="store_true", help="build only the MASSIVE configs (fast)"
    )
    args = parser.parse_args()
    sizes = {"train": args.train, "calibration": args.calibration, "test": args.test}

    configs: dict[str, DatasetDict] = {}
    if not args.skip_swiss:
        configs["swiss_de"] = build_swiss(sizes, args.seed)
    configs.update(build_massive(sizes, args.seed))

    for name, config in configs.items():
        describe(name, config)
        for split, data in config.items():
            target = args.out / name / f"{split}.parquet"
            target.parent.mkdir(parents=True, exist_ok=True)
            data.to_parquet(target)
    print(f"\nwritten to {args.out}/")
    print("next step: uv run scripts/check_dataset.py")


if __name__ == "__main__":
    main()
