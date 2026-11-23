# Swiss German Decisions

Training and evaluation data for decision models on German text. Every row is a complete decision request: a text, typed questions about it, and the correct answers.

Built in chapter 2 of the walkthrough "A Hugging Face tour with German decision models".

## Configs

| Config | Text | Questions | Train | Calibration | Test |
| --- | --- | --- | --- | --- | --- |
| `swiss_de` | Facts of Swiss court decisions, in German | `law_area` (choice, 4 options), `approved` (noul) | 4,000 | 500 | 1,000 |
| `massive_de` | Voice assistant utterances, in German | `scenario` (choice, 18 options), `intent` (choice, 60 options) | 4,000 | 500 | 1,000 |
| `massive_en` | The same utterances in English, row for row | as `massive_de` | 4,000 | 500 | 1,000 |

## Row format

| Column | Content |
| --- | --- |
| `id` | Identifier from the source dataset |
| `state` | The text to decide about |
| `questions` | JSON string. Typed questions in the System One format: `type`, `instructions` and, for a choice, `criteria` |
| `gold` | JSON string. The correct answer for every question |
| `state_chars` | Length of `state` in characters |
| `year`, `court` | Only in `swiss_de` |

```python
import json
from datasets import load_dataset

data = load_dataset("YOUR_NAME/swiss-german-decisions", "swiss_de", split="test")
row = data[0]
request = {"state": row["state"], "questions": json.loads(row["questions"])}
gold = json.loads(row["gold"])
```

## How it was built

- **`swiss_de`** is a uniform random sample from `rcds/swiss_judgment_prediction_xl`. Kept rows are in German, name one of four areas of law, carry the label approval or dismissal, and have at least 200 characters of facts.
- The input is the `facts` section only. The `considerations` section holds the court's reasoning and would reveal the outcome.
- The splits follow the source, which is split by time: train up to 2015, calibration 2016 to 2017, test 2018 to 2022.
- **`massive_de`** and **`massive_en`** are a random sample of utterance ids from `mteb/amazon_massive_intent`. Both languages hold the same ids in the same order. The scenario is the first part of the intent name.
- The build script and its checks are in the walkthrough repository.

## Limits

- The source labels each case approval or dismissal. Its card does not say how partial outcomes were assigned.
- About 70 to 73 percent of the cases are dismissals and about 45 percent of the test cases are social law. Compare every result with these majority baselines.
- The cases come from several courts, mainly the Federal Supreme Court and Zurich courts. This is not a representative sample of Swiss case law.
- Court facts are long. The median state has about 2,700 characters and one in ten exceeds 5,400.
- Some published decision models used MASSIVE for calibration or evaluation. Scores on the MASSIVE configs are then not independent. The difference between German and English remains informative.
- This dataset is for studying models. It is not a tool for predicting the outcome of real cases.

## Licence and attribution

This dataset is released under CC BY-SA 4.0.

- `swiss_de` derives from [Swiss Judgment Prediction XL](https://huggingface.co/datasets/rcds/swiss_judgment_prediction_xl), CC BY-SA 4.0. See Rasiah et al., "SCALE: Scaling up the Complexity for Advanced Language Model Evaluation", [arXiv:2306.09237](https://arxiv.org/abs/2306.09237).
- `massive_de` and `massive_en` derive from [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive), CC BY 4.0, through the copy at [mteb/amazon_massive_intent](https://huggingface.co/datasets/mteb/amazon_massive_intent). See FitzGerald et al., "MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages", [arXiv:2204.08582](https://arxiv.org/abs/2204.08582).
