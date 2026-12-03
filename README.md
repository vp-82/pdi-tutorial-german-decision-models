# A Hugging Face tour with German decision models

A hands-on walkthrough of the Hugging Face platform. One idea runs through all chapters:

> Decision models work, and in certain scenarios they make more sense than a full LLM.

Each chapter adds to the answer of one question: where does a small decision model do the work
of an LLM, and where does it not?

A decision model answers typed questions about a text and returns a probability for every
allowed answer. It does not generate text. Typical uses are routing, triage and checks inside an
automated workflow. The texts of this tutorial are German: court cases from Switzerland, and a
few messages to a municipal administration.

## How it is built

Chapter 0 shows the idea in one result. A decision model with 0.8 billion parameters is trained
for four minutes and then decides Swiss court cases as well as an LLM that is about 35 times
larger. That holds for one question and 100 court cases.

Each later chapter answers one question that this result leaves open. Each introduces one
Hugging Face service and one essential of decision models, and each ends with a table "What the
result depends on".

| Chapter | The question it answers |
| --- | --- |
| 0 | Can a small decision model, trained for four minutes, decide as well as an LLM? |
| 1 | What is a decision model, and where do I find one? |
| 2 | Where do the cases and their correct answers come from? |
| 3 | How does each system get to its answer? |
| 4 | How often is it right, what is its confidence worth, and what does it cost? |
| 5 | What does longer training change, and how do I keep the model? |
| 6, planned | How do others use the model, and what does it cost to run? |

The map shows what the chapters create and what each of them reads:

```mermaid
flowchart LR
    H[("the Hub<br/>model cards, tags, viewer")] -->|"chapter 1"| F["first decision<br/>on your local CPU"]
    S[("public sources<br/>court decisions, MASSIVE")] -->|"chapter 2"| D[("swiss-german-decisions<br/>dataset on the Hub")]
    D -->|"100 court cases, chapter 0"| T["the small decision model<br/>untrained and trained"]
    D -->|"two court cases, chapter 3"| W["three ways<br/>to get a decision"]
    D -->|"1,000 court cases, chapter 4"| A[("swiss-german-decisions-answers<br/>answers repo on the Hub")]
    A -->|"chapter 4"| R["scores<br/>accuracy, calibration, cost"]
    D -->|"4,000 court cases, chapter 5"| M[("a trained decision model<br/>model repo on the Hub")]
    M -->|"chapter 6, planned"| P["a demo and<br/>a permanent service"]
```

## Who this is for

Readers who know Python and git and have not yet used Hugging Face Jobs, Spaces or rented GPUs.

If the platform is new to you, [Hugging Face in brief](hugging-face-in-brief.md) is one page on
what Hugging Face is and which of its services the chapters use.

## What you need

- A Hugging Face account. A PRO subscription is optional.
- [uv](https://docs.astral.sh/uv/) to run the scripts and notebooks. Every file declares its own
  dependencies, so `uv run` and `uvx marimo` need no further setup.
- About 8 GB of free disk space and 4 GB of free memory for chapters 1 and 2.
- Credits of about 3 US dollars on your Hugging Face account for chapters 0 to 5. Chapters 1 and
  2 cost nothing.

> [!WARNING]
> **Prices and plans change**
>
> Hugging Face changes its prices, its plans and what a free account includes often, as other AI
> services do. The amounts in this tutorial held on the dates in the tables "Tested". Before you
> pay for anything, look at the [pricing page](https://huggingface.co/pricing) and at your own
> [billing page](https://huggingface.co/settings/billing).

## Chapters

| # | Chapter | Hugging Face service | Decision-model essential | The result depends on | Cost | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | [A decision model, trained in four minutes](00-teaser.md) | Jobs, Inference Providers | A probability for every allowed answer, and what training changes | What one question and 100 court cases do not show | about $0.20 | Run three times |
| 1 | [Explore the Hub](01-explore-the-hub.md) | Hub, model cards, tags, CLI | State, questions, the three answer types | Whether the answer is one of a fixed set | $0 | Walked through |
| 2 | [Publish the evaluation dataset](02-publish-the-dataset.md) | Dataset repos, cards, viewer, cache | One state, several typed questions | Whether you have cases with correct answers | $0 | Walked through |
| 3 | [Three ways to get a decision](03-three-ways-to-decide.md) | Inference Providers, Jobs | Generated text, a readout from a chat model, a trained readout | What you need back: text, an answer from a list, or a probability | about $0.10 | Run on two GPUs |
| 4 | [Accuracy and calibration](04-accuracy-and-calibration.md) | Jobs, Inference Providers, a dataset repo for results | Accuracy against a baseline, calibration, temperature, size against accuracy | How often it is right, what its confidence is worth, and how many cases you have | about $2 | Run on two GPUs |
| 5 | [Train it for longer and publish it](05-train-and-publish.md) | Jobs, model repos | Decision head and adapter, specialist and generalist | Whether you have cases with correct answers, how much training the task needs, and what else the model has to do | about $0.55 | Run once |
| 6 | Run it: a demo and a permanent service | Spaces, Inference Endpoints | Reading a whole distribution | Who uses it, and for how long it has to run | open | Planned, to be explored |

The costs of chapters 0, 3, 4 and 5 are computed from recorded run times and listed prices.
Chapter 4 costs about 1 dollar more if you also run its optional part.

Chapters 0 to 4 were rebuilt on one template on 29 November 2026. Their commands and outputs are
those of the tested versions. Chapter 5 was written on that template on 3 December 2026. Nobody
has walked through a chapter in this form yet.

## How a chapter is built

Every chapter has the same sections, and every step has the same blocks. A reader who looks only
at the boxes, the tables and the code blocks gets through a chapter.

| In every step | What it is for |
| --- | --- |
| Box **In this step** | The goal, what you do, and how long you wait |
| **Commands** | What to type |
| **In the output** | Lines of a run of ours. **Must appear** names what proves that the step worked, **May differ** what changes from run to run, **Stop if** when to stop |
| Box **Check yourself** | What you see with your own eyes, on the Hub or on your computer |
| **What it means** | The one insight of the step. More depth is collapsed below it |

The rules for authors are in [.github/STYLE.md](.github/STYLE.md).

## Conventions

- Run every command from the root of this repository.
- `YOUR_NAME` stands for your Hugging Face user name, `JOB_ID` for the id that a Job prints when
  it starts.
- Output blocks were copied from runs on the dates named in the table "Tested" of each chapter.
  Probabilities in your run can differ in the last digits, and download counts change daily. On
  another GPU a few answers in a thousand can differ too. Chapter 4 has the numbers.
- Every chapter ends with a table "Tested" that says which steps were run and how. A step marked
  "not yet run" has not been executed by anyone. Treat it with care and write down what happens.

## Three layers

| Layer | What it does |
| --- | --- |
| Chapters, in markdown | The route: what to do, in which order, what it costs |
| Scripts | What actually runs, on your computer and on Hugging Face Jobs |
| Notebooks, in [marimo](https://marimo.io) | The explanation and the playground. They import from the scripts, so nothing is written twice |

## Files

```
README.md                      this file
LICENSE                        Apache License 2.0, for the code
.github/STYLE.md               how a chapter is written
.github/check_style.py         checks a chapter against the countable rules of the style guide
hugging-face-in-brief.md       what Hugging Face is and which services the chapters use
00-teaser.md                   chapter 0, the teaser: three commands before any explanation
01-explore-the-hub.md          chapter 1
02-publish-the-dataset.md      chapter 2
03-three-ways-to-decide.md     chapter 3
04-accuracy-and-calibration.md chapter 4
05-train-and-publish.md       chapter 5
dataset_card.md                text of the dataset card published in chapter 2
scripts/
  list_decision_models.py      chapter 1
  first_decision.py            chapter 1
  build_dataset.py             chapter 2
  check_dataset.py             chapter 2
  publish_dataset.py           chapter 2
  probe_chapter3.py            preparation for chapter 3, runs once on a GPU Job
  three_ways_hosted.py         chapter 3, way 1, a hosted LLM writes JSON
  three_ways_gpu.py            chapter 3, ways 2 and 3, runs as a GPU Job
  three_ways_compare.py        chapter 3, the three ways side by side
  evaluate_gpu.py              chapter 4, ways 2 and 3 on every court case, runs as a GPU Job
  evaluate_hosted.py           chapter 4, way 1 on the test split
  score.py                     chapter 4, accuracy and calibration
  evaluate_candidates.py       chapter 4, optional: six smaller decision models on the same court cases, runs as a GPU Job
  compare_models.py            chapter 4, all models in one table
  probe_chapter5.py            preparation for chapter 5, ran once on a GPU Job
  explore_chapter5.py          preparation for chapter 5, six runs that chose its model and settings
  train_and_publish.py         chapter 5: trains the small decision model, measures it and publishes it, runs as a GPU Job
  reference_classifier.py      not used by the tutorial, kept for a later topic: a plain classifier on the court cases of chapter 5, ran once as a GPU Job
  probe_published_model.py     preparation for chapter 6: loads the model of chapter 5 from the Hub, ran once with a GPU and once without
  teaser_llm.py                teaser, a hosted LLM decides 100 court cases
  teaser_before.py             teaser, Job 1: a small decision model decides the same court cases before any training
  teaser_train.py              teaser, Job 2: the small decision model after a few minutes of training
notebooks/
  01_first_decision.py         chapter 1, opens with uvx marimo edit --sandbox
  02_build_the_dataset.py      chapter 2, opens the same way
  04_accuracy_and_calibration.py chapter 4, reads the answers from the Hub
```

## Licence

- **Code**, the files in `scripts/` and `notebooks/` and `.github/check_style.py`: Apache
  License 2.0, see `LICENSE`.
- **Text**, this README and the chapters: Creative Commons Attribution 4.0 International, [CC BY
  4.0](https://creativecommons.org/licenses/by/4.0/).
- **The dataset** built in chapter 2 has its own licence, CC BY-SA 4.0, stated on its dataset
  card.

## Versions

Tested on 19 November 2026 with Python 3.13, transformers 5.23.0, datasets 5.2.0,
huggingface_hub 2.4.0 and torch 2.15.0, on Linux with 2 CPU cores and 8 GB of memory, without a
GPU.

The decision API in Transformers is marked experimental. Expect details to change.
