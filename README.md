# A Hugging Face tour with German decision models

A hands-on walkthrough of the Hugging Face platform. One question runs through all chapters:

> Do decision models that were trained on English hold up on German text, and what does a small German fine-tune buy?

A decision model answers typed questions about a text and returns a probability for every allowed answer. It does not generate text. Typical uses are routing, triage and checks inside an automated workflow.

Each chapter introduces one Hugging Face service and one essential of decision models.

## Who this is for

Readers who know Python and git and have not yet used Hugging Face Jobs, Spaces or rented GPUs.

## What you need

- A Hugging Face account. A PRO subscription is optional.
- [uv](https://docs.astral.sh/uv/) to run the scripts and notebooks. Every file declares its own dependencies, so `uv run` and `uvx marimo` need no further setup.
- About 8 GB of free disk space and 4 GB of free memory for chapters 1 and 2.
- From chapter 3 on, credits of about 20 to 35 US dollars on your Hugging Face account. Chapters 1 and 2 cost nothing.
- Chapter 0 needs about 20 cents of credits.

## Chapters

| # | Chapter | Hugging Face service | Decision-model essential | Cost | Status |
| --- | --- | --- | --- | --- | --- |
| 0 | [A decision model, trained in four minutes](00-teaser.md) | Jobs, Inference Providers | A probability for every allowed answer, and what training changes | about $0.20 | Scripts run three times, text new |
| 1 | [Explore the Hub](01-explore-the-hub.md) | Hub, model cards, tags, CLI | State, questions, the three answer types | $0 | Walked through |
| 2 | [Publish the evaluation dataset](02-publish-the-dataset.md) | Dataset repos, cards, viewer, cache | One state, several typed questions | $0 | Walked through |
| 3 | [Three ways to get a decision](03-three-ways-to-decide.md) | Inference Providers, Jobs | Generated text, a readout from a chat model, a trained readout | about $0.10 | Scripts run once, text new |
| 4 | [Accuracy and calibration](04-accuracy-and-calibration.md) | Jobs, Inference Providers, a dataset repo for results | Accuracy against a baseline, calibration, temperature, size against accuracy | about $1 | Scripts run once, text new |
| 5 | Fine-tune and publish a German model | Jobs, model repos | Decision head, LoRA | about $6.50 | Planned |
| 6 | Demo Space | Spaces, ZeroGPU | Reading a whole distribution | $0 to $4 | Planned |

The costs of chapters 3 and 4 are measured. The costs for chapters 5 and 6 are estimates from the plan and will be replaced by measured values.

## Conventions

- Run every command from the root of this repository.
- `YOUR_NAME` stands for your Hugging Face user name.
- Blocks marked "Expected output" were captured on the date and with the versions below. Probabilities in your run can differ in the last digits, and download counts change daily.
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
