# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=1.0"]
# ///
"""Chapter 1: list the most downloaded decision models and the languages their cards state.

Usage:
    uv run scripts/list_decision_models.py
"""

from huggingface_hub import HfApi


def main() -> None:
    models = HfApi().list_models(
        filter="decision-model", sort="downloads", limit=10, cardData=True
    )
    print(f"{'model':<50} {'downloads':>10}  languages stated on the card")
    for model in models:
        languages = (model.card_data or {}).get("language") or "not stated"
        if isinstance(languages, list):
            languages = ", ".join(languages)
        print(f"{model.id:<50} {model.downloads:>10,}  {languages}")


if __name__ == "__main__":
    main()
