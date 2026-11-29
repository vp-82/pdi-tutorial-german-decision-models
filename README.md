# A Hugging Face tour with German decision models

A hands-on walkthrough of the Hugging Face platform. One idea runs through all chapters:

> Decision models work, and in certain scenarios they make more sense than a full LLM.

Each chapter adds to the answer of one question: where does a small decision model do the work of a large LLM, and where does it not?

A decision model answers typed questions about a text and returns a probability for every allowed answer. It does not generate text. Typical uses are routing, triage and checks inside an automated workflow. The texts of this tutorial are German: court cases from Switzerland, and a few messages to a municipal office.

## How it is built

Chapter 0 shows the idea in one result. A model with 0.8 billion parameters is trained for four minutes and then decides Swiss court cases as well as an LLM that is about 35 times larger. That holds for one question and 100 cases.

The chapters after it take the result apart, one aspect at a time. Each introduces one Hugging Face service and one essential of decision models. Each ends with a short section "It depends", which says what the answer to the question above depends on.

```mermaid
flowchart LR
    T["Chapter 0<br/>A small model, trained in four minutes, is level with a large LLM"]
    T --> Q1["What is a decision model, and where do I find one?"] --> C1["Chapter 1<br/>Explore the Hub"]
    T --> Q2["Where do the cases and their answers come from?"] --> C2["Chapter 2<br/>Publish the dataset"]
    T --> Q3["How does each system get to its answer?"] --> C3["Chapter 3<br/>Three ways to decide"]
    T --> Q4["How often is it right, what is its confidence worth, and what does it cost?"] --> C4["Chapter 4<br/>Accuracy and calibration"]
    T --> Q5["What does proper training change, and how do I keep the model?"] --> C5["Chapter 5, planned<br/>Train and publish"]
    T --> Q6["How do others use it, and what does it cost to run?"] --> C6["Chapter 6, planned<br/>Run it"]
```

## Who this is for

Readers who know Python and git and have not yet used Hugging Face Jobs, Spaces or rented GPUs.

## What you need

- A Hugging Face account. A PRO subscription is optional.
- [uv](https://docs.astral.sh/uv/) to run the scripts and notebooks. Every file declares its own dependencies, so `uv run` and `uvx marimo` need no further setup.
- About 8 GB of free disk space and 4 GB of free memory for chapters 1 and 2.
- Credits of about 3 US dollars on your Hugging Face account for chapters 0 to 4. Chapters 1 and 2 cost nothing.

## Chapters

| # | Chapter | Hugging Face service | Decision-model essential | It depends on | Cost | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | [A decision model, trained in four minutes](00-teaser.md) | Jobs, Inference Providers | A probability for every allowed answer, and what training changes | What one question and 100 cases do not show | about $0.20 | Run three times |
| 1 | [Explore the Hub](01-explore-the-hub.md) | Hub, model cards, tags, CLI | State, questions, the three answer types | Whether the answer is one of a fixed set | $0 | Walked through |
| 2 | [Publish the evaluation dataset](02-publish-the-dataset.md) | Dataset repos, cards, viewer, cache | One state, several typed questions | Whether you have cases with correct answers | $0 | Walked through |
| 3 | [Three ways to get a decision](03-three-ways-to-decide.md) | Inference Providers, Jobs | Generated text, a readout from a chat model, a trained readout | What you need back: text, an answer from a list, or a probability | about $0.10 | Run on two GPUs, text not walked through |
| 4 | [Accuracy and calibration](04-accuracy-and-calibration.md) | Jobs, Inference Providers, a dataset repo for results | Accuracy against a baseline, calibration, temperature, size against accuracy | How often it is right, what its confidence is worth, and how many cases you have | about $2 | Run on two GPUs, text not walked through |
| 5 | Train it properly and publish it | Jobs, model repos | Decision head and adapter | How much training a task needs, and what the model can still do afterwards | open | Explored, not written |
| 6 | Run it: a demo and a permanent service | Spaces, Inference Endpoints | Reading a whole distribution | Who uses it, and for how long it has to run | open | Planned, to be explored |

The costs of chapters 0, 3 and 4 are computed from recorded run times and listed prices. Chapter 4 costs about 1 dollar more if you also run its optional part.

## Conventions

- Run every command from the root of this repository.
- `YOUR_NAME` stands for your Hugging Face user name.
- Blocks marked "Expected output" were captured on the date and with the versions below. Probabilities in your run can differ in the last digits, and download counts change daily. On another kind of GPU a few answers in a thousand can differ too. Chapter 4 has the numbers.
- Every chapter ends with a table that says which steps were tested and how. A step marked "not yet run" has not been executed by anyone. Treat it with care and write down what happens.

## Three layers

| Layer | Job |
| --- | --- |
| Chapters, in markdown | The route: what to do, in which order, what it costs |
| Scripts | What actually runs, on your machine and later on Hugging Face Jobs |
| Notebooks, in [marimo](https://marimo.io) | The explanation and the playground. They import from the scripts, so nothing is written twice |

## Files

```
README.md                      this file
LICENSE                        Apache License 2.0, for the code
00-teaser.md                   chapter 0, the teaser: three commands before any explanation
01-explore-the-hub.md          chapter 1
02-publish-the-dataset.md      chapter 2
03-three-ways-to-decide.md     chapter 3
04-accuracy-and-calibration.md chapter 4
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
  teaser_llm.py                teaser, a hosted LLM decides 100 court cases
  teaser_before.py             teaser, Job 1: a small model decides the same court cases before any training
  teaser_train.py              teaser, Job 2: the small model after a few minutes of training
notebooks/
  01_first_decision.py         chapter 1, opens with uvx marimo edit --sandbox
  02_build_the_dataset.py      chapter 2, opens the same way
  04_accuracy_and_calibration.py chapter 4, reads the answers from the Hub
```

## Licence

- **Code**, the files in `scripts/` and `notebooks/`: Apache License 2.0, see `LICENSE`.
- **Text**, this README and the chapters: Creative Commons Attribution 4.0 International, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **The dataset** built in chapter 2 has its own licence, CC BY-SA 4.0, stated on its dataset card.

## Versions

Tested on 19 November 2026 with Python 3.13, transformers 5.23.0, datasets 5.2.0, huggingface_hub 2.4.0 and torch 2.15.0, on Linux with 2 CPU cores and 8 GB of memory, without a GPU.

The decision API in Transformers is marked experimental. Expect details to change.
