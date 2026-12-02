# Chapter 1: Explore the Hub

> [!NOTE]
> **At the end of this chapter**
> - You have read a model card and can name the base model, the licence and two limitations of
>   Strands Decider E4B.
> - `scripts/list_decision_models.py` has printed the ten most downloaded decision models.
> - `scripts/first_decision.py` has decided five German messages on your computer, and you have
>   noted where its answers are wrong.
> - You can say what a state is and what `choice`, `score` and `noul` return.

## What this is about

Chapter 0 used a decision model and trained one, without a look inside. This chapter takes that
look: what goes into a decision model, what comes out, and where such models are found on the
Hub. It costs nothing and runs on your computer.

> [!TIP]
> **Essential**
>
> A decision request has two parts:
>
> | Part | Content |
> | --- | --- |
> | The state | The text to decide about |
> | The questions | Each with a type, an instruction and, where needed, the allowed answers |
>
> A question has one of three types:
>
> | Type | Asks | Returns |
> | --- | --- | --- |
> | `choice` | Which one of these options? | The chosen option and a probability for every option |
> | `score` | Where on this ordered scale? | A probability for every level and their weighted average |
> | `noul` | Yes or no? | One probability that the answer is yes |

## The case

A municipal administration receives messages in German. Every message gets the same three
questions:

| Question | Type | Asks | Allowed answers |
| --- | --- | --- | --- |
| `stelle` | `choice` | Which office is responsible? | `einwohnerdienste`, `steueramt`, `tiefbauamt`, `bewilligungen` |
| `dringlichkeit` | `score` | How urgent is the matter? | `niedrig`, `mittel`, `hoch` |
| `beschwerde` | `noul` | Is the message a complaint? | yes or no |

One of the five messages, with the answers that a clerk would give:

| | |
| --- | --- |
| The state | "Seit drei Tagen ist die Strassenlaterne vor unserem Haus defekt. Abends ist es stockdunkel, und gestern ist eine ältere Nachbarin gestürzt." |
| In English | The street lamp in front of our house has been broken for three days. It is pitch dark in the evening, and yesterday an elderly neighbour fell |
| Correct answers | `stelle`: `tiefbauamt`. `dringlichkeit`: `hoch`. `beschwerde`: `nein` |

Step 5 sends the five messages to a small chat model on your computer.

## The map

```mermaid
flowchart LR
    H[("the Hub")]
    H -->|"model card, step 2"| C["Strands Decider E4B<br/>read in the browser"]
    H -->|"tag decision-model, step 3"| T["list_decision_models.py<br/>ten models"]
    H -->|"viewer, step 4"| V["three datasets<br/>read in the browser"]
    H -->|"download of 1 GB, step 5"| M["Qwen2.5 0.5B<br/>cache on your computer"]
    M -->|"decides five messages"| F["first_decision.py<br/>step 5"]
    F -->|"messages and questions"| N["01_first_decision.py<br/>notebook, step 6"]
```

## Before you start

| | |
| --- | --- |
| **You need** | The setup of step 1 in [chapter 0](00-teaser.md). Credits are not needed for this chapter or the next |
| **Cost** | $0 |
| **Waits** | The first run of step 5 downloads about 1 GB. The notebook of step 6 needs a few minutes at its first start |
| **Downloads** | About 1 GB for one small model |
| **Scripts** | [`scripts/list_decision_models.py`](scripts/list_decision_models.py), [`scripts/first_decision.py`](scripts/first_decision.py) and the notebook [`notebooks/01_first_decision.py`](notebooks/01_first_decision.py). All three run on your computer |
| **Hugging Face service** | The Hub: model cards, tags, the dataset viewer, the `hf` command line tool |
| **Decision-model essential** | State, typed questions, and the three answer types `choice`, `score` and `noul` |

Run every command from the root of this repository.

## 1. Check the login

> [!NOTE]
> **In this step**
> - **Goal:** you know that your computer is logged in to your account.
> - **You do:** run one command.

**Commands**

```bash
hf auth whoami
```

**In the output**

- **Must appear:** your user name.
- **Stop if:** the command prints `Error: Not logged in.` Then do step 1 of chapter 0 first.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → your user name.
> - [ ] [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) → your access
>   token → it has write access to your own repos. Chapter 2 creates a dataset repo with it.

## 2. Read a model card

> [!NOTE]
> **In this step**
> - **Goal:** you can read from a model card what a model is, how it runs and where it fails.
> - **You do:** open one model card and answer five questions about it.

**In the browser**

1. Open the card of [Strands Decider
   E4B](https://huggingface.co/StrandsAgents/strands-decider-E4B-gemma4-v1-2610).
2. Find the answers to these questions:
   - Which base model is it built on, and what does the repo itself contain?
   - Under which licence is it published?
   - How do you install the code, and why not from PyPI?
   - Which limitations does the card state?
   - In which role does the dataset `mteb/amazon_massive_intent` appear?

> [!IMPORTANT]
> **Check yourself**
> - [ ] The model card → your five answers. Compare them with the table below.

<details>
<summary>The answers</summary>

| Question | Answer |
| --- | --- |
| Base model, and the content of the repo | It is built on `google/gemma-4-E4B-it`. The repo holds a LoRA adapter and a small readout head. The base weights are downloaded separately |
| Licence | Apache-2.0 |
| Installation | From the GitHub repository. The card says that the package on PyPI does not support Gemma 4 yet |
| Limitations | Long, multi-step documents are the weak spot. `score` and `noul` transfer poorly to tasks unlike the training data. Calibration was fitted on short classification tasks only |
| The role of `mteb/amazon_massive_intent` | It stands under "calibration and evaluation only, not training". This matters in chapter 2 |

</details>

**What it means**

A model card is the README of a model repo. It is the first place to check what a model is, how
it runs and where it fails.

This card belongs to version 1 of a pretrained decision model. Chapters 3 and 4 use its version
2. Version 1 is read here because its repo shows how such a model is put together.

| Term on the card | Meaning |
| --- | --- |
| Base model | A complete, general model, here Gemma 4 E4B |
| Adapter | A small set of extra weights that is trained on top of a base model while the base weights stay frozen. The common kind is LoRA, which adds two small matrices to selected layers. An adapter does nothing on its own: you load the base model first and then the adapter, and it fits only the base model it was trained on. The PEFT documentation [shows LoRA with an animation](https://huggingface.co/docs/peft/conceptual_guides/adapter) |
| Head | The last layer of a model. It turns what the layers before it have computed into the output of one task. The card calls it a readout head, and chapter 0 called it a decision head. The Transformers glossary has an entry ["head"](https://huggingface.co/docs/transformers/glossary#head) |
| Model tree | The part of a model page that shows where a model comes from and what was built on it. It is assembled from the `base_model` entry that each publisher writes into the card |
| Finetune | A full copy of a model with changed weights |
| Quantization | A compressed copy of the same weights |
| Calibration | A model is calibrated when its probabilities match what happens: of all answers given with 0.8, about 80 percent are right. Most models are overconfident after training. Calibration is a small correction that is fitted afterwards, on data the model was not trained on |
| Temperature | The usual method of calibration: a single number that softens or sharpens all probabilities. It does not change which answer comes first. The Strands card states one temperature per question type |
| Brier score | The mean squared difference between the predicted probabilities and what happened. A lower score is better. Chapter 4 uses it |
| ECE, expected calibration error | The gap between stated confidence and observed accuracy. A model that says 0.8 and is right 80 percent of the time has no gap. Chapter 4 uses it |

You have seen an adapter at work. Job 2 of chapter 0 trained 38 million added parameters and
left the other 853 million as they were. Those 38 million were an adapter and a head.

The term calibration explains the fifth answer. A dataset listed under "calibration and
evaluation only" was not used to learn the task. The model's confidence was tuned on it, so the
model has still seen it.

<details>
<summary>What does the model tree of Strands Decider show?</summary>

The tree names Gemma 4 E4B as the base model. At the time of writing it lists four adapters that
were built on Strands Decider itself. Their publisher started from the Strands adapter and head
and trained them further for a single task: deciding whether a question should go to a small or
a large language model. They still need Gemma 4 E4B underneath. The chain is base model, general
decision adapter, task-specific adapter.

</details>

## 3. Find decision models by tag

> [!NOTE]
> **In this step**
> - **Goal:** you have a list of the most downloaded decision models and of the languages that
>   their cards state.
> - **You do:** open the page of a tag and run one script.

**In the browser**

1. Open
   [huggingface.co/models?other=decision-model&sort=downloads](https://huggingface.co/models?other=decision-model&sort=downloads).

**Commands**

[`scripts/list_decision_models.py`](scripts/list_decision_models.py) asks the Hub for the models
with this tag:

```bash
uv run scripts/list_decision_models.py
```

**In the output**

The output of our run on 22 November 2026:

```text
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

- **Must appear:** the header line with `languages stated on the card`, and ten rows.
- **May differ:** the download counts and the order of the rows. Both change daily.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → ten rows. Count the rows whose last column is `en` alone.
> - [ ] The page of the tag in the browser → the models are sorted by downloads.

**What it means**

Models on the Hub carry tags, and decision models use `decision-model`. In our run seven of the
ten most downloaded models state English only. Two state no language, and one lists German among
sixteen languages. That gap is the reason this tutorial uses German data.

For a wider comparison, the community page [Typed decisions
explorer](https://huggingface.co/spaces/tardellirs/typed-decisions-explorer) keeps a leaderboard
of decision models.

## 4. Look at datasets in the viewer

> [!NOTE]
> **In this step**
> - **Goal:** you have seen the rows of the dataset of chapter 0 and of two source datasets.
> - **You do:** open three dataset pages in the browser.

**In the browser**

1. Open
   [vaclavpechtor/swiss-german-decisions](https://huggingface.co/datasets/vaclavpechtor/swiss-german-decisions),
   the dataset of chapter 0. Choose the config `swiss_de` and the split `calibration`. The
   viewer says "Subset" for a config.
2. Open
   [mteb/amazon_massive_intent](https://huggingface.co/datasets/mteb/amazon_massive_intent).
   Choose the config `de` and the split `test`. Then choose the config `en`.
3. Open
   [rcds/swiss_judgment_prediction_xl](https://huggingface.co/datasets/rcds/swiss_judgment_prediction_xl).

> [!IMPORTANT]
> **Check yourself**
> - [ ] The first dataset → every row has a court case in `state`, the two questions in
>   `questions` and the correct answers in `gold`. Chapter 0 decided 100 of these rows.
> - [ ] The second dataset → every row has an utterance and an intent label such as `alarm_set`.
>   In the config `en`, the row with the same `id` is the same utterance in English.
> - [ ] The third dataset → the viewer is not available.

**What it means**

The dataset viewer shows the rows of a dataset in the browser, without a download. Datasets on
the Hub do not all load in the same way. For the third dataset the Hub reports that the repo
loads its data with Python code, which the viewer does not run. The third dataset is the source
of the first, and chapter 2 reads its files directly.

## 5. Make a first decision on your computer

> [!NOTE]
> **In this step**
> - **Goal:** a small chat model has decided the five messages on your computer, and you have
>   seen where it is wrong.
> - **You do:** read the questions in the script, run the script and read its output.
> - **Wait:** the first run downloads the model, about 1 GB. After that the script takes about
>   15 seconds. That was on two CPU cores without a GPU, so a laptop is enough.

**Starting point**

The script [`scripts/first_decision.py`](scripts/first_decision.py) sends the five messages of
"The case" through the `decision` pipeline of Transformers. Open the script and read the block
`QUESTIONS` before you run it.

**Commands**

```bash
uv run scripts/first_decision.py
```

**In the output**

The first three of five messages, from our run on 22 November 2026:

```text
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

- **Must appear:** five blocks, `[1]` to `[5]`, each with the lines `stelle`, `dringlichkeit`
  and `beschwerde`.
- **May differ:** a probability in its last digit.
- **Stop if:** no block `[1]` appears. The script needs about 3.3 GB of free memory.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → block `[1]` → the two lines of `dringlichkeit`. The first line is the
>   score, the second line the probability of every level.
> - [ ] The terminal → the line `stelle` of every message. Note the messages where the answer is
>   not the correct one.
> - [ ] The terminal → the score of `dringlichkeit` in all five messages. Does it change with
>   the message?

**What it means**

| In the output | What it shows |
| --- | --- |
| Every question has an answer of its type | The format is right. For `choice` and `score` the probabilities sum to one. The model generated no text, and nothing had to be parsed |
| `dringlichkeit` has two lines | The second line is the full answer: a probability for every level. The first line condenses it into one number. The levels are numbered in order, `niedrig` = 0, `mittel` = 1, `hoch` = 2, and the score is the probability-weighted average: 0 × 0.12 + 1 × 0.09 + 2 × 0.79 = 1.67. The output shows 1.66 because it uses the unrounded probabilities. Two different distributions can share a score, so read both lines |
| The value in brackets | The correct answer. It is what a clerk would decide, added for comparison. The model does not see it |
| `stelle` | Right in four of five messages. In message 1 the model picks `einwohnerdienste` with 0.40. The correct office is third with 0.23 |
| `dringlichkeit` | It does not depend on the message. Every message scores about 1.7, with `hoch` near 0.8. A request for a list of documents is rated like an accident risk |
| `beschwerde` | It ranks correctly and is too low. The one real complaint gets the highest value, 0.30. That is still below one half |

> [!TIP]
> **Essential**
>
> Every question got an answer of its type: one office, one level on a scale, one probability of
> yes. The model generated no text, and nothing had to be parsed.

The model of this step is a general chat model with half a billion parameters. It has no
decision head. The pipeline reads its answers off the next-token logits of the option labels.
That gives answers of the right form and unreliable numbers. Job 1 of chapter 0 read its model
in the same way, there on a GPU and with a model of 0.8 billion parameters.

A decision model is trained to pick the right option and to state probabilities that can be
trusted. The second property is called calibration.

<details>
<summary>Why does the script not use the one-line form from the documentation?</summary>

The Transformers documentation shows a shorter form,
`pipeline("decision", model="Qwen/Qwen2.5-0.5B-Instruct")`. On the test machine this form
printed a warning about instantiating a model of type `jev` from a `qwen2` checkpoint, and the
process was then killed for running out of memory. Loading the model with `AutoModelForCausalLM`
and handing it to the pipeline works. The scripts of this tutorial use that form.

This was observed on 19 November 2026 with transformers 5.23.0, on a computer with 8 GB of
memory and no GPU. The decision API is marked experimental, so the behaviour may change.

</details>

## 6. The same step as a notebook

> [!NOTE]
> **In this step**
> - **Goal:** you have changed the request and seen how the answers react.
> - **You do:** open the notebook, run all its cells and try two experiments.
> - **Wait:** the first start takes a few minutes, because `--sandbox` installs what the
>   notebook needs into its own environment.

**Starting point**

The notebook is written in marimo, a notebook tool whose files are plain Python. If marimo is
new to you, three places show what it is:

| Place | What you find |
| --- | --- |
| [docs.marimo.io](https://docs.marimo.io) | What marimo is, with short videos of a notebook in use |
| [marimo.io/gallery](https://marimo.io/gallery) | Finished notebooks by other people |
| `uvx marimo tutorial intro` | The introduction that ships with marimo, as a notebook on your computer. Run all its cells with the button in the lower right corner |

An open notebook shows these signs:

| What you see | What it means |
| --- | --- |
| A yellow ▷ at the top right of a cell | The cell has not run yet |
| A yellow ▷ in the lower right corner of the window | Cells are waiting. A click on it runs all of them |
| A cell that shows only one grey line of code | Its code is collapsed. The cell has to run all the same. The button ⋯ of the cell opens a menu that shows the code, if you want to read it |

**Commands**

The notebook [`notebooks/01_first_decision.py`](notebooks/01_first_decision.py) opens in your
browser and runs on your computer:

```bash
uvx marimo edit --sandbox notebooks/01_first_decision.py
```

**In the output**

- **Must appear:** the notebook opens in your browser. Its cells have not run yet. They show no
  output, or the output of your last session.
- **Stop if:** a click on **Decide** does not move the time in the blue box under the form. Then
  the cells have not run in this session. Run them all with the button in the lower right
  corner.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The notebook → the yellow ▷ in the lower right corner, which runs all cells → the blue
>   box under the form shows the time of this run.
> - [ ] The notebook → reverse the order of the options → **Decide** → the answer for the street
>   lamp message. On the test machine it changed from `einwohnerdienste` to `tiefbauamt`.
> - [ ] The notebook → switch the instructions to English → **Decide** → the urgency score of
>   the same message. On the test machine it moved from 1.66 to 1.00.

**What it means**

Neither change alters what is asked. A trustworthy model would not react to either.

The script shows the result. The notebook shows how the result comes about, one step at a time,
and lets you change it. The notebook imports the five messages and the questions from the
script, so nothing is defined twice.

| In the notebook you can | |
| --- | --- |
| Change the request | The message, the order of the options and the language of the instructions, then press **Decide** |
| See the distributions | As charts |
| See the prompt | The text that the pipeline builds from each question |
| Run all five messages | With your settings |

By default marimo does not run the cells when a notebook opens. On a second opening it shows the
output of your last session, and the **Decide** button of that old output does nothing. That is
why this step starts with the button that runs all cells. Once they have run, one click on
**Decide** updates everything below it. The header of the notebook pins that, so it also holds
when your personal marimo setting is lazy.

<details>
<summary>Show the notebook to others as an application, without the code</summary>

```bash
uvx marimo run --sandbox notebooks/01_first_decision.py
```

</details>

## What you have now

| Thing | Where |
| --- | --- |
| A small chat model, about 1 GB | The Hugging Face cache on your computer |
| The decisions on five messages | Your terminal. The script saves nothing |
| Your notes on where the answers are wrong | With you. Chapter 3 sends the same five messages to three stronger systems |

## What the result depends on

| It depends on | What this chapter showed |
| --- | --- |
| The kind of answer | A decision model answers questions whose answers can be listed: one of several options, a level on a scale, yes or no. A summary, a reply to a citizen or an explanation is text, and text is the work of an LLM |
| The training | The small chat model returned an answer of the right type to every question, and numbers that cannot be trusted. The pipeline guarantees an answer of the right form. A right answer takes training |
| The language | Seven of the ten most downloaded decision models state English only. Whether one of them works on German has to be measured. Chapters 3 and 4 measure it |

## Exercises

**Exercise 1: a message for two offices**

In the notebook, write a message that belongs to two offices. Does the distribution show the
ambiguity? We have not run this one.

**Exercise 2: a sixth message**

Add a sixth message with its correct answers to `CASES` in `scripts/first_decision.py`. The
notebook picks it up when you restart it.

**Exercise 3: both orders of the options**

In the notebook, compare the five messages under both orders of the options. How many answers
change? We ran all combinations of order and language in code on 22 November 2026 and did not
keep the counts.

## If something goes wrong

| Step | Symptom | Cause | What to do |
| --- | --- | --- | --- |
| 1 | `hf auth whoami` prints `Error: Not logged in.` | No access token is stored on your computer | Do step 1 of chapter 0 |
| 5 | Your own code with `pipeline("decision", model="Qwen/Qwen2.5-0.5B-Instruct")` prints a warning about a model of type `jev` and is killed | The one-line form of the documentation ran out of memory with a chat model on the test machine | Load the model with `AutoModelForCausalLM` and hand it to the pipeline, as `scripts/first_decision.py` does |
| 6 | The cells of the notebook show no output, or a click on **Decide** changes nothing | The cells have not run in this session. By default marimo does not run them on opening, and it shows the output of your last session until they have run | Run them all with the button in the lower right corner |

## Tested

| Step | Status | Date |
| --- | --- | --- |
| `uv tool install huggingface_hub`, `hf --version` | Run on the test machine. The step now stands in chapter 0 | 19 Nov 2026 |
| `hf auth login` | Confirmed in the first walkthrough. The step now stands in chapter 0 | 22 Nov 2026 |
| `hf auth whoami` | Confirmed in the first walkthrough | 22 Nov 2026 |
| The answers about the model card | Checked against the card | 17 Nov 2026 |
| The model tree of Strands Decider | Checked through the Hub API and seen on the page, four adapters listed | 22 Nov 2026 |
| `scripts/list_decision_models.py` | Run on the test machine, confirmed in the first walkthrough | 22 Nov 2026 |
| The dataset viewer, the two source datasets | Checked through the Hub API, not in a browser | 17 Nov 2026 |
| The dataset viewer, the dataset of chapter 0 | The page and its viewer were confirmed in the first walkthrough of chapter 2 | 22 Nov 2026 |
| `scripts/first_decision.py` | Run on the test machine, confirmed in the first walkthrough | 22 Nov 2026 |
| `notebooks/01_first_decision.py`, all cells | Run as a script and exported with every cell executed, on the test machine | 22 Nov 2026 |
| The settings of the notebook | All six combinations of option order and language run in code | 22 Nov 2026 |
| Automatic execution pinned in the header of the notebook | Tested in a headless browser with marimo 0.26.0, on a small notebook with the same form and header. With the personal setting lazy, one click on **Decide** reran the cells below. Without the pin it did not | 1 Dec 2026 |
| Opening the notebook | Tested on the same small notebook. The cells do not run on opening, and a line `auto_instantiate = true` in the header does not change that. On a second opening the old output is shown, and a click on **Decide** does nothing until the cells have run | 1 Dec 2026 |
| The notebook in the browser | Run once in a headless browser with marimo 0.26.0. After the run-all button, one click on **Decide** with English instructions gave a new decision with an urgency score of 1.00. The change to `tiefbauamt` with the reversed order was not read again. The tabs and app mode are not yet confirmed | 1 Dec 2026 |
| The text of two cells of the notebook | Changed on 1 December 2026. The file compiles. Not opened in a browser again | 1 Dec 2026 |
| The signs of an open notebook | The yellow ▷ on cells that have not run and in the lower right corner were seen in a headless browser with marimo 0.26.0. The entry of the cell menu that shows the code was not clicked | 1 Dec 2026 |
| `uvx marimo tutorial intro` | Run on the test machine. It opened the notebook `intro.py`, which starts with "Welcome to marimo!" | 1 Dec 2026 |
| The links to the PEFT documentation, the Transformers glossary and docs.marimo.io | Opened | 1 Dec 2026 |
| The link to marimo.io/gallery | Not opened. The address is the one that docs.marimo.io gives | 1 Dec 2026 |
