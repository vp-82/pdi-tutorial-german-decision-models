# /// script
# requires-python = ">=3.10"
# dependencies = ["datasets>=4", "huggingface_hub>=1.0"]
# ///
"""Chapter 2: publish the local build/ folder as a dataset repo on the Hub.

Pushes one config at a time, then writes the dataset card from dataset_card.md.
The placeholder repo name in the card is replaced with the name you publish to.
Run `hf auth login` first. The token needs write access to your repositories.

Usage:
    uv run scripts/publish_dataset.py YOUR_NAME/swiss-german-decisions
    uv run scripts/publish_dataset.py YOUR_NAME/swiss-german-decisions --card-only
"""

import argparse
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import DatasetCard

CONFIGS = ["swiss_de", "massive_de", "massive_en"]
SPLITS = ["train", "calibration", "test"]
SOURCES = ["rcds/swiss_judgment_prediction_xl", "mteb/amazon_massive_intent"]
PLACEHOLDER = "YOUR_NAME/swiss-german-decisions"


def fill_card(card: DatasetCard, text: str, repo_id: str) -> DatasetCard:
    """Keep the config metadata that push_to_hub wrote and add our own fields."""
    card.text = text.replace(PLACEHOLDER, repo_id)
    card.data.pretty_name = "Swiss German Decisions"
    card.data.license = "cc-by-sa-4.0"
    card.data.language = ["de", "en"]
    card.data.task_categories = ["text-classification"]
    card.data.tags = ["decision-model", "typed-decisions", "legal", "switzerland"]
    card.data.source_datasets = SOURCES
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("repo_id", help="target dataset repo, for example YOUR_NAME/swiss-german-decisions")
    parser.add_argument("--folder", type=Path, default=Path("build"))
    parser.add_argument("--card", type=Path, default=Path("dataset_card.md"))
    parser.add_argument("--private", action="store_true", help="create the repo as private")
    parser.add_argument(
        "--card-only", action="store_true", help="update the card and leave the data as it is"
    )
    args = parser.parse_args()

    if not args.card_only:
        for config in CONFIGS:
            files = {split: str(args.folder / config / f"{split}.parquet") for split in SPLITS}
            data = load_dataset("parquet", data_files=files)
            print(f"pushing {config}")
            data.push_to_hub(args.repo_id, config_name=config, private=args.private)

    card = fill_card(
        DatasetCard.load(args.repo_id), args.card.read_text(encoding="utf-8"), args.repo_id
    )
    card.push_to_hub(args.repo_id)
    print(f"done: https://huggingface.co/datasets/{args.repo_id}")
    print("The viewer on that page needs a few minutes to process a new dataset.")
    print(f"next step: uv run scripts/check_dataset.py --repo {args.repo_id}")


if __name__ == "__main__":
    main()
