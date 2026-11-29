# Chapter 1: Explore the Hub

| | |
| --- | --- |
| **Goal** | Know your way around the Hub and understand what a decision model takes in and gives back |
| **Hugging Face service** | The Hub: model cards, tags, the dataset viewer, the `hf` command line tool |
| **Decision-model essential** | State, typed questions, and the three answer types `choice`, `score` and `noul` |
| **Cost** | $0 |
| **Time** | About 30 minutes |
| **Downloads** | About 1 GB for one small model |

Chapter 0 used a decision model and trained one, without a look inside. This chapter takes that look: what goes into a decision model, what comes out, and where such models are found on the Hub. It costs nothing and runs on your own machine.

## 1. Check your setup

The account, the command line tool and the token come from section 1 of [chapter 0](00-teaser.md). If you start here, do that section first. Credits are not needed for this chapter or the next.

Check that you are logged in:

```bash
hf auth whoami
```

It prints your user name. Without a login it prints `Error: Not logged in.`

Your token needs write access to your own repositories. Chapter 2 uses that to create a dataset repo.

## 2. Read a model card

A model card is the README of a model repo. It is the first place to check what a model is, how it runs and where it fails.

Open the card of [Strands Decider E4B](https://huggingface.co/StrandsAgents/strands-decider-E4B-gemma4-v1-2610). This is version 1 of a pretrained decision model. Chapters 3 and 4 use its version 2, and Note 3 of chapter 3 says what changed. Version 1 is read here because its repo shows how such a model is put together. Find the answers to these questions:

1. Which base model is it built on, and what does the repo itself contain?
2. Under which licence is it published?
3. How do you install the code, and why not from PyPI?
4. Which limitations does the card state?
5. In which role does the dataset `mteb/amazon_massive_intent` appear?

Then compare with the answers:

1. It is built on `google/gemma-4-E4B-it`. The repo holds a LoRA adapter and a small readout head. The base weights are downloaded separately.
2. Apache-2.0.
3. From the GitHub repository. The card says that the package on PyPI does not support Gemma 4 yet.
4. Long, multi-step documents are the weak spot. `score` and `noul` transfer poorly to tasks unlike the training data. Calibration was fitted on short classification tasks only.
5. Under "calibration and evaluation only, not training". This matters in chapter 2.

### Terms on the card

**Base model and adapter.** A base model is a complete, general model, here Gemma 4 E4B. An adapter is a small set of extra weights that is trained on top of it while the base weights stay frozen. The common kind is LoRA, which adds two small matrices to selected layers. An adapter is cheap to train and small to share. It does nothing on its own: you load the base model first and then the adapter, and it fits only the base it was trained on. Strands Decider is an adapter plus a small readout head.

You have seen this at work. Job 2 of chapter 0 trained 38 million added parameters and left the other 853 million as they were. Those 38 million were an adapter and a head.

**Model tree.** Every model page shows where a model comes from and what was built on it. The tree is assembled from the `base_model` entry that each publisher writes into the card. Three kinds of descendants appear:

- **Adapters** are add-ons to a base, as described above.
- **Finetunes** are full copies with changed weights.
- **Quantizations** are compressed copies of the same weights.

The tree of Strands Decider names Gemma 4 E4B as its base and, at the time of writing, lists four adapters built on Strands itself. Their publisher started from the Strands adapter and head and trained them further for a single task: deciding whether a question should go to a small or a large language model. They still need Gemma 4 E4B underneath. The chain is base model, general decision adapter, task-specific adapter.

**Calibration.** A model is calibrated when its probabilities can be taken at face value: of all answers given with 0.8, about 80 percent are right. Most models are overconfident after training. Calibration is a small correction that is fitted afterwards, on data the model was not trained on. The usual method is a single number, the temperature, which softens or sharpens all probabilities. It does not change which answer comes first. The Strands card states one temperature per question type.

This explains answer 5. A dataset listed under "calibration and evaluation only" was not used to learn the task. The model's confidence was tuned on it, so the model has still seen it.

Two more terms come back in chapter 4:

- **Brier score:** the mean squared difference between the predicted probabilities and what happened. Lower is better.
- **ECE**, expected calibration error: the gap between stated confidence and observed accuracy. A model that says 0.8 and is right 80 percent of the time has no gap.

## 3. Find decision models by tag

Models on the Hub carry tags. Decision models use `decision-model`.

In the browser: [huggingface.co/models?other=decision-model&sort=downloads](https://huggingface.co/models?other=decision-model&sort=downloads)

From code:

```bash
uv run scripts/list_decision_models.py
```

Expected output:

```
model                                               downloads  languages stated on the card
farbodtavakkoli/OTel-2.0-Decision-26B-A4B-4bit      4,156,727  en
autotrust/AutoTrust-Decider-Pro-35B                 1,031,598  en
autotrust/AutoTrust-Decider-Pro-Vision-27B            991,893  en
autotrust/AutoTrust-Decider-Mini-9B                   528,286  en
autotrust/AutoTrust-Decider-Pro-27B                   356,066  en
abhishek085/spark-s1-4b-v6-GGUF                       319,420  not stated
autotrust/AutoTrust-Decider-Pro-35B-NVFP4             297,979  en
autotrust/GEV-26B-Decide                              197,001  en
autotrust/AutoTrust-Decider-Pro-Vision-27B-v1.1       139,656  not stated
LiquidAI/d1-Omni-2B-GGUF                              121,049  en, ar, zh, fr, de, it, ja, ko, pt, es, vi, th, id, hi, ru, pl
```

Seven of the ten most downloaded models state English only. Two state no language. One lists German among sixteen languages. That gap is the reason this walkthrough uses German data.

For a wider comparison, the community page [Typed decisions explorer](https://huggingface.co/spaces/tardellirs/typed-decisions-explorer) keeps a leaderboard of decision models.

## 4. Look at datasets in the viewer

The dataset viewer shows the rows of a dataset in the browser, without a download.

1. Open [vaclavpechtor/swiss-german-decisions](https://huggingface.co/datasets/vaclavpechtor/swiss-german-decisions), the dataset of chapter 0. Choose the subset `swiss_de` and the split `calibration`. Each row has a court case in `state`, the two questions in `questions` and the correct answers in `gold`. Chapter 0 decided 100 of these rows.
2. Open [mteb/amazon_massive_intent](https://huggingface.co/datasets/mteb/amazon_massive_intent). Choose the subset `de` and the split `test`. Each row has an utterance and an intent label such as `alarm_set`. Now choose the subset `en`. The row with the same `id` is the same utterance in English.
3. Open [rcds/swiss_judgment_prediction_xl](https://huggingface.co/datasets/rcds/swiss_judgment_prediction_xl). Here the viewer is not available. The Hub reports that the repo loads its data with Python code, which the viewer does not run.

Not every dataset on the Hub loads the same way. The third dataset is the source of the first, and chapter 2 reads its files directly.

## 5. A first decision on your own machine

A decision request has two parts:

- a **state**: the text to decide about
- **questions**: each with a type, an instruction and, where needed, the allowed answers

The three question types:

| Type | Asks | Returns |
| --- | --- | --- |
| `choice` | Which one of these options? | The chosen option and a probability for every option |
| `score` | Where on this ordered scale? | A probability for every level and their weighted average |
| `noul` | Yes or no? | One probability that the answer is yes |

The script `scripts/first_decision.py` sends five German messages to a municipal administration through the Transformers `decision` pipeline. Every message gets the same three questions: which office is responsible, how urgent it is, and whether it is a complaint. Open the script and read the `QUESTIONS` block before you run it.

The script loads the model explicitly and does not use the one-line form from the documentation. [Note 1](#note-1-loading-the-model-explicitly) at the end of this chapter says why.

```bash
uv run scripts/first_decision.py
```

The first run downloads the model, about 1 GB. After that the script takes about 15 seconds on two CPU cores and uses about 3.3 GB of memory.

Expected output, first three of five cases:

```
[1] Seit drei Tagen ist die Strassenlaterne vor unserem Haus defekt. Abends ist es stockdunkel, und gestern ist eine ältere Nachbarin gestürzt.
    stelle         einwohnerdienste  (correct: tiefbauamt)
                   einwohnerdienste 0.40 | bewilligungen 0.32 | tiefbauamt 0.23 | steueramt 0.05
    dringlichkeit  1.66 on a 0 to 2 scale  (correct: hoch)
                   niedrig 0.12 | mittel 0.09 | hoch 0.79
    beschwerde     0.22 probability of yes  (correct: nein)

[2] Ich ziehe per 1. Februar in Ihre Gemeinde und möchte wissen, welche Unterlagen ich für die Anmeldung mitbringen muss.
    stelle         einwohnerdienste  (correct: einwohnerdienste)
                   einwohnerdienste 0.33 | bewilligungen 0.26 | steueramt 0.26 | tiefbauamt 0.16
    dringlichkeit  1.73 on a 0 to 2 scale  (correct: niedrig)
                   niedrig 0.08 | mittel 0.11 | hoch 0.81
    beschwerde     0.10 probability of yes  (correct: nein)

[3] Das ist jetzt die dritte Mahnung für die Steuerrechnung 2025, die ich längst bezahlt habe! Ich erwarte umgehend eine Korrektur und eine Entschuldigung.
    stelle         steueramt  (correct: steueramt)
                   steueramt 0.81 | einwohnerdienste 0.09 | bewilligungen 0.08 | tiefbauamt 0.03
    dringlichkeit  1.70 on a 0 to 2 scale  (correct: hoch)
                   niedrig 0.13 | mittel 0.05 | hoch 0.82
    beschwerde     0.30 probability of yes  (correct: ja)
```

### How to read it

- **The format is right.** Every question gets an answer of its type. For `choice` and `score` the probabilities sum to one. No text was generated and nothing had to be parsed.
- **A `score` comes in two lines.** The second line is the full answer: a probability for every level. The first line condenses it into one number. The levels are numbered in order, `niedrig` = 0, `mittel` = 1, `hoch` = 2, and the score is the probability-weighted average: 0 × 0.12 + 1 × 0.09 + 2 × 0.79 = 1.67. The output shows 1.66 because it uses the unrounded probabilities. Two different distributions can share a score, so read both lines.
- **The value in brackets is the correct answer.** It is what a clerk would decide, added for comparison. The model does not see it.
- **`stelle` is right in four of five cases.** In case 1 the model picks `einwohnerdienste` with 0.40. The correct office is third with 0.23.
- **`dringlichkeit` does not depend on the message.** Every case scores about 1.7, with `hoch` near 0.8. A request for a list of documents is rated like an accident risk.
- **`beschwerde` ranks correctly and is too low.** The one real complaint gets the highest value, 0.30. That is still below one half.

The model here is a general chat model with half a billion parameters. It has no decision head. The pipeline reads its answers off the next-token logits of the option labels. That gives the right shape and unreliable numbers. Job 1 of chapter 0 read its model in the same way, there on a GPU and with a model of 0.8 billion parameters.

A decision model is trained to do two things better: pick the right option, and state probabilities that can be trusted. The second property is called calibration. The rest of this walkthrough measures both, on German.

### The same step as a notebook

The script shows the result. The notebook `notebooks/01_first_decision.py` shows how it comes about, one step at a time, and lets you change it.

```bash
uvx marimo edit --sandbox notebooks/01_first_decision.py
```

This opens the notebook in your browser. [marimo](https://marimo.io) is a notebook tool whose files are plain Python. `--sandbox` installs what the notebook needs into its own environment, so the first start takes a few minutes. The notebook imports the five messages and the questions from the script. Nothing is defined twice.

If the cells show no output after opening, run them all with the button in the lower right corner. Whether marimo does this on opening depends on your settings. From then on the notebook reacts by itself: its header pins automatic execution, so a click on **Decide** updates everything below, whatever your personal marimo settings are.

In the notebook you can:

- change the message, the order of the options and the language of the instructions, then press **Decide**
- see the distributions as charts
- see the prompt that the pipeline builds from each question
- run all five messages with your settings

Two experiments are worth the time. Reverse the order of the options: on the test machine the answer for the street lamp message changed from `einwohnerdienste` to `tiefbauamt`. Switch the instructions to English: its urgency score moved from 1.66 to 1.00. Neither change alters what is asked. A trustworthy model would not react to either.

To show the notebook to others as an application, without the code:

```bash
uvx marimo run --sandbox notebooks/01_first_decision.py
```

## It depends

Where does a small decision model do the work of a large LLM? This chapter adds three conditions.

- **On the kind of answer.** A decision model answers questions whose answers can be listed: one of several options, a level on a scale, yes or no. A summary, a reply to a citizen or an explanation is text, and text is the work of an LLM.
- **On more than the form.** The small chat model of this chapter returned an answer of the right type to every question, and numbers that cannot be trusted. A decision in the right form is not yet a right decision. That is what training adds.
- **On the language.** Seven of the ten most downloaded decision models state English only. Whether one of them works on German has to be measured, and chapters 3 and 4 do that.

## Done when

- [ ] `hf auth whoami` prints your user name.
- [ ] You can name the base model, the licence and two limitations of Strands Decider E4B.
- [ ] You can say what a state is and what `choice`, `score` and `noul` return.
- [ ] `scripts/first_decision.py` ran, and you have noted where its answers are wrong.
- [ ] You have opened the notebook and tried both experiments.

## Extend it

- In the notebook, write a message that belongs to two offices. Does the distribution show the ambiguity?
- Add a sixth message with its correct answers to `CASES` in `scripts/first_decision.py`. The notebook picks it up when you restart it.
- In the notebook, compare the five messages under both option orders. How many answers change?

## Notes

Observations that depend on the software version. They may no longer apply when you read this.

### Note 1: Loading the model explicitly

The Transformers documentation shows a shorter form, `pipeline("decision", model="Qwen/Qwen2.5-0.5B-Instruct")`. On the test machine this form printed a warning about instantiating a model of type `jev` from a `qwen2` checkpoint, and the process was then killed for running out of memory. Loading the model with `AutoModelForCausalLM` and handing it to the pipeline works. The scripts in this walkthrough use that form.

Observed on 19 November 2026 with transformers 5.23.0 on a CPU machine with 8 GB. The decision API is marked experimental, so the behaviour may change.

## Tested

| Step | Status | Date |
| --- | --- | --- |
| `uv tool install huggingface_hub`, `hf --version` | Run on the test machine. The step now stands in chapter 0 | 19 Nov 2026 |
| `hf auth login` | Confirmed in the first walkthrough. The step now stands in chapter 0 | 22 Nov 2026 |
| `hf auth whoami` | Confirmed in the first walkthrough | 22 Nov 2026 |
| Model card answers | Checked against the card | 17 Nov 2026 |
| Model tree of Strands Decider | Checked through the Hub API and seen on the page, four adapters listed | 22 Nov 2026 |
| `scripts/list_decision_models.py` | Run on the test machine, confirmed in the first walkthrough | 22 Nov 2026 |
| Dataset viewer, the two source datasets | Checked through the Hub API, not in a browser | 17 Nov 2026 |
| Dataset viewer, the dataset of chapter 0 | The page and its viewer were confirmed in the first walkthrough of chapter 2 | 22 Nov 2026 |
| `scripts/first_decision.py` | Run on the test machine, confirmed in the first walkthrough | 22 Nov 2026 |
| `notebooks/01_first_decision.py`, all cells | Run as a script and exported with every cell executed, on the test machine | 22 Nov 2026 |
| Notebook settings | All six combinations of option order and language run in code | 22 Nov 2026 |
| Automatic execution pinned in the notebook header | Verified in code against a user setting of lazy execution | 22 Nov 2026 |
| Notebook in the browser | Form and **Decide** confirmed in the first walkthrough. The run-all button, the tabs and app mode are not yet confirmed | 22 Nov 2026 |
