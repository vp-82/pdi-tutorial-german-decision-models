# Chapter 2: Publish the evaluation dataset

> [!NOTE]
> **At the end of this chapter**
> - `scripts/check_dataset.py` ends with `All checks passed.` on your local build and on the
>   published dataset.
> - Your dataset page on the Hub shows three configs in the viewer, each with three splits.
> - The dataset card names both sources and the licence.
> - You can state the baseline for the question `approved` and say why it matters.

## What this is about

The 100 court cases of chapter 0 came from a dataset that was built for this tutorial. In this
chapter you build the same dataset yourself and publish it under your own account. From chapter
3 on, every command reads your copy.

Everything in the later chapters is measured on this dataset. A mistake here would be in every
result, so this chapter builds, checks and only then publishes.

> [!TIP]
> **Essential**
>
> One state can carry several typed questions. A decision model reads the court case once and
> answers both questions. With a classic classifier you would train two models.

## The case

The source is
[rcds/swiss_judgment_prediction_xl](https://huggingface.co/datasets/rcds/swiss_judgment_prediction_xl),
published under CC BY-SA 4.0. Each court decision has the facts, the considerations of the
court, the outcome and, for many decisions, the area of law.

| In the source | In the row | Why |
| --- | --- | --- |
| The section `facts` | `state` | The considerations contain the reasoning of the court and would reveal the outcome. The state is the facts only |
| The area of law | `gold`, for the question `law_area` | |
| Approval or dismissal | `gold`, for the question `approved` | |
| The year of the decision | The split | The splits follow time: `train` ends in 2015, `calibration` is 2016 and 2017, `test` is 2018 to 2022. A model is tested on court cases that are newer than everything it was trained on |

Every row is a complete decision request with the correct answers:

| Column | Content |
| --- | --- |
| `state` | The text to decide about |
| `questions` | The typed questions, as a JSON string |
| `gold` | The correct answer for every question, as a JSON string |

One row of the config `swiss_de`, shortened:

```text
state      Sachverhalt: 1. X._ , geboren 1959, arbeitet seit dem 4. September 1978
           bei der Y._ AG als Mechaniker (Urk. 7/26/1). Ab dem 6. Dezember 2018 ...

questions  {"law_area": {"type": "choice",
                         "instructions": "Zu welchem Rechtsgebiet gehört dieser Fall?",
                         "criteria": {"public_law": "Öffentliches Recht",
                                      "civil_law": "Zivilrecht",
                                      "penal_law": "Strafrecht",
                                      "social_law": "Sozialversicherungsrecht"}},
            "approved": {"type": "noul",
                         "instructions": "Heisst das Gericht die Beschwerde gut?"}}

gold       {"law_area": "social_law", "approved": false}
```

The questions have the same format as in chapter 1. It is the format of the `decision` pipeline
of Transformers, so a row can be sent to a model as it is.

## The map

```mermaid
flowchart LR
    S1[("swiss_judgment_prediction_xl<br/>source on the Hub")]
    S2[("amazon_massive_intent<br/>source on the Hub")]
    S1 -->|"about 1.5 GB"| B["build_dataset.py<br/>step 1"]
    S2 -->|"German and English"| B
    B -->|"writes"| L["build/<br/>three configs"]
    L -->|"local check, step 3"| C["check_dataset.py"]
    K["dataset_card.md<br/>step 4"] -->|"becomes the README"| P["publish_dataset.py<br/>step 5"]
    L -->|"uploads"| P
    P -->|"creates"| R[("YOUR_NAME/swiss-german-decisions<br/>dataset on the Hub")]
    R -->|"check of the repo, step 6"| C
```

## Before you start

| | |
| --- | --- |
| **You need** | The setup of step 1 in [chapter 0](00-teaser.md), with an access token that has write access to your own repos |
| **Cost** | $0 |
| **Waits** | Step 1 took three and a half minutes at its first run. After step 5 the viewer needs a few minutes |
| **Downloads** | About 1.5 GB, cached after the first run |
| **Scripts** | [`scripts/build_dataset.py`](scripts/build_dataset.py), [`scripts/check_dataset.py`](scripts/check_dataset.py), [`scripts/publish_dataset.py`](scripts/publish_dataset.py), the card [`dataset_card.md`](dataset_card.md) and the notebook [`notebooks/02_build_the_dataset.py`](notebooks/02_build_the_dataset.py). All of them run on your computer |
| **Hugging Face service** | Dataset repos, the dataset card, the viewer, the local cache |
| **Decision-model essential** | One state can carry several typed questions |

Run every command from the root of this repository.

## 1. Build the dataset on your computer

> [!NOTE]
> **In this step**
> - **Goal:** the folder `build/` holds three configs, each with the splits `train`,
>   `calibration` and `test`.
> - **You do:** run one script.
> - **Wait:** the first run downloads about 1.5 GB into the Hugging Face cache and took three
>   and a half minutes on the test machine. Later runs skip the download and took about a minute
>   and a half.

**Commands**

[`scripts/build_dataset.py`](scripts/build_dataset.py) reads the two sources and writes the
folder `build/`:

```bash
uv run scripts/build_dataset.py
```

**In the output**

The output of our run on the test machine, shortened:

```text
swiss_de: reading the source files (about 1.5 GB on first run, cached afterwards)
    train: 197,432 rows read, 57,965 usable, 4,000 sampled
    validation: 37,485 rows read, 9,434 usable, 500 sampled
    test: 93,908 rows read, 23,415 usable, 1,000 sampled
massive_de, massive_en: loading

swiss_de
  train        4,000 rows   state chars median 2,650, 90th percentile 5,479   years 1954 to 2015
      courts     CH_BGer 2,112, ZH_SVG 1,221, ZH_VG 202
      law_area    4 distinct answers, most frequent: social_law (54.7%, the majority baseline)
      approved    2 distinct answers, most frequent: False (69.6%, the majority baseline)
  calibration    500 rows   state chars median 2,856, 90th percentile 5,476   years 2016 to 2017
      ...
  test         1,000 rows   state chars median 2,731, 90th percentile 6,737   years 2018 to 2022
      courts     CH_BGer 330, ZH_SVG 273, ZH_VG 94
      law_area    4 distinct answers, most frequent: social_law (44.9%, the majority baseline)
      approved    2 distinct answers, most frequent: False (72.8%, the majority baseline)

massive_de
  ...
  test         1,000 rows   state chars median 37, 90th percentile 64
      scenario   18 distinct answers, most frequent: calendar (15.0%, the majority baseline)
      intent     58 distinct answers, most frequent: calendar_set (7.3%, the majority baseline)

written to build/
next step: uv run scripts/check_dataset.py
```

- **Must appear:** the three lines that end with `4,000 sampled`, `500 sampled` and
  `1,000 sampled`, and the line `written to build/`.
- **May differ:** only the time. The sample is drawn with a fixed seed, so your numbers should
  match these.
- **Stop if:** the script ends before the line `written to build/`.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → `swiss_de` → `test` → 1,000 rows from the years 2018 to 2022.
> - [ ] The terminal → `swiss_de` → `test` → the line `approved` → the most frequent answer is
>   `False`, with 72.8%.
> - [ ] `build/swiss_de/test.parquet` exists on your computer.

**What it means**

| In the output | What it tells you |
| --- | --- |
| `usable` | A row is usable if it is German, names one of the four areas of law, is labelled approval or dismissal, and has at least 200 characters of facts. Between a quarter and a third of the source rows pass |
| `the majority baseline` | The baseline. A model that always answers "dismissed" is right in 72.8 percent of the test court cases. A model that always answers `social_law` is right in 44.9 percent. Every later result has to be read against these numbers. An accuracy of 75 percent on `approved` would be close to worthless |
| `state chars` | The median state has about 2,700 characters, and one test court case in ten exceeds 6,700. One measured row of 2,231 characters came to 990 tokens. By that ratio the median state is about 1,200 tokens and the 90th percentile about 3,000. Long documents are the stated weak spot of Strands Decider, so the length will matter in chapters 3 and 4 |
| The three splits | `train` is for training: chapter 0 used 800 of its court cases, and chapter 5 will use all 4,000. `calibration` is for fitting the confidence of a model and for trying things out, as chapter 0 did with 100 of its court cases. `test` is for the final numbers and for nothing else |

<details>
<summary>Why does the script read every row of the source?</summary>

The files of the source are not in random order. In a test, the first 1,500 German rows of one
file had no area of law in 12 percent of the cases. Over the whole file it was 52 percent. The
script therefore reads every row and keeps a uniform random sample.

The repo stores its data as compressed JSON lines, which the script downloads and reads
directly. The older version of this dataset, `rcds/swiss_judgment_prediction`, is not used. It
holds no data files, only a Python script that fetches the data from elsewhere. Current versions
of `datasets` refuse such repos with `Dataset scripts are no longer supported`, and the viewer
does not show them. This was observed on 19 November 2026 with datasets 5.2.0.

</details>

<details>
<summary>What is the second source, MASSIVE, for?</summary>

The second source is another kind of decision: short everyday requests with many possible
answers. No later chapter depends on it. It is in the dataset for your own experiments, and an
exercise at the end of chapter 4 uses it.

[MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) holds the same voice assistant
utterances in 51 languages, under CC BY 4.0. The build uses the copy at
[mteb/amazon_massive_intent](https://huggingface.co/datasets/mteb/amazon_massive_intent), which
loads without a script. German and English rows share their ids. That allows a clean comparison:
the same utterance, the same correct answer, only the language differs.

| Question | Options |
| --- | --- |
| `intent` | 60, such as `alarm_set` |
| `scenario` | 18, such as `alarm`. The scenario is the first part of the name of the intent |

The question `scenario` exists for a practical reason. For a chat model the pipeline of
Transformers accepts at most 26 options per `choice` question. With 60 options it stops with
this error:

```text
ValueError: Question 'intent': this model reads at most 26 options for a choice question, got 60 (`labels.choice` in its decision config).
```

Trained decision models have their own limits, which are often higher. With both questions in
the dataset, every model of the later chapters can answer at least one of them.

The card of Strands Decider lists MASSIVE under "calibration and evaluation only, not training".
Its absolute scores on MASSIVE are therefore not independent. The difference between German and
English remains informative. The Swiss data appears nowhere on that card.

</details>

## 2. Follow one court case through the build

> [!NOTE]
> **In this step**
> - **Goal:** you have seen how one court case becomes a row, and why the sample is drawn from
>   the whole file.
> - **You do:** open the notebook of this chapter and run all its cells.
> - **Wait:** the notebook reads one of the three source files, which takes about 15 seconds.

**Starting point**

The notebook is written in marimo. If marimo is new to you, [step 6 of chapter
1](01-explore-the-hub.md#6-the-same-step-as-a-notebook) shows what it is and how to read its
yellow ▷.

**Commands**

The notebook [`notebooks/02_build_the_dataset.py`](notebooks/02_build_the_dataset.py) opens in
your browser and runs on your computer:

```bash
uvx marimo edit --sandbox notebooks/02_build_the_dataset.py
```

**In the output**

- **Must appear:** the notebook opens in your browser. Its cells have not run yet. They show no
  output, or the output of your last session.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The notebook → the yellow ▷ in the lower right corner, which runs all cells → every cell
>   shows its output.
> - [ ] The notebook → the comparison of the first 500 usable court cases with a random sample →
>   from how many courts do the first 500 come?

**What it means**

The first 500 usable court cases of the file all come from one court, and social law has a share
of 32 percent among them, where the random sample has 51 percent. For that reason the script
reads every file to the end before it samples.

| In the notebook you can | |
| --- | --- |
| Follow one court case | Through the filter and into its row |
| Count | How many court cases each check of the filter removes |
| Compare | The first 500 usable court cases of the file with a random sample |
| Read | The functions of the script next to their results |

## 3. Check the local build

> [!NOTE]
> **In this step**
> - **Goal:** every row of the local build has passed the checks.
> - **You do:** run one script and read one row yourself.

**Commands**

[`scripts/check_dataset.py`](scripts/check_dataset.py) checks every row of the build:

```bash
uv run scripts/check_dataset.py
```

**In the output**

The output of our run on the test machine:

```text
swiss_de     checked: train 4,000, calibration 500, test 1,000
massive_de   checked: train 4,000, calibration 500, test 1,000
massive_en   checked: train 4,000, calibration 500, test 1,000
massive      German and English are aligned row for row

One Swiss test row:
  state      Sachverhalt: 1. X._ , geboren 1959, arbeitet seit dem 4. September 1978 bei der Y._ AG als Mechaniker (Urk. 7/26/1). Ab dem 6. Dezember 2018 bis zum 2 ...
  questions  {"law_area": {"type": "choice", "instructions": "Zu welchem Rechtsgebiet gehört dieser Fall?", "criteria": {"public_law": "Öffentliches Recht", "civil ...
  gold       {"law_area": "social_law", "approved": false}

All checks passed.
next step: read dataset_card.md, then
           uv run scripts/publish_dataset.py YOUR_NAME/swiss-german-decisions
```

- **Must appear:** three lines with `checked: train 4,000, calibration 500, test 1,000`, and the
  line `All checks passed.`
- **Stop if:** the script ends without `All checks passed.` Then build the dataset again with
  step 1.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → the line `All checks passed.`
> - [ ] The terminal → the Swiss test row → read `state`, `questions` and `gold`. Do the
>   questions make sense for this text?

**What it means**

The script checks every row: the JSON parses, the answers match the questions, each answer is an
allowed answer, no id sits in two splits, and the German and English rows of MASSIVE line up.
Open [`scripts/check_dataset.py`](scripts/check_dataset.py) to see how little code that takes.

A check script finds broken structure. It does not find a question that makes no sense. For that
you read rows yourself.

## 4. Read the dataset card

> [!NOTE]
> **In this step**
> - **Goal:** the dataset card says what you are willing to sign.
> - **You do:** read the card and change it where needed.

**In the editor**

1. Open [`dataset_card.md`](dataset_card.md).
2. Read it from the first line to the last. Change what you do not want to sign, in particular
   the section on limits.

> [!IMPORTANT]
> **Check yourself**
> - [ ] `dataset_card.md` → both sources are named, and the licence is CC BY-SA 4.0.
> - [ ] `dataset_card.md` → the section on limits says what you stand behind.

**What it means**

The card becomes the README of your dataset repo. You are the publisher, so the card speaks in
your name. The script of step 5 replaces the placeholder repo name in the code example with
yours.

The Swiss source is CC BY-SA 4.0. Material that is derived from it must be shared under the same
licence and must name the source. MASSIVE is CC BY 4.0 and requires attribution. The card
template does both. This paragraph describes the licence terms and is no legal advice. Read the
cards of the sources before you publish.

## 5. Publish the dataset

> [!NOTE]
> **In this step**
> - **Goal:** your dataset is a public repo on the Hub, with a card and a viewer.
> - **You do:** run one script, then look at the page of the dataset.
> - **Wait:** the viewer needs a few minutes to process a new dataset.

**Commands**

[`scripts/publish_dataset.py`](scripts/publish_dataset.py) uploads the build to your account:

```bash
uv run scripts/publish_dataset.py YOUR_NAME/swiss-german-decisions
```

**While you wait**

Open the page of your dataset. Its address is the one in the line `done:` and has the form
`https://huggingface.co/datasets/YOUR_NAME/swiss-german-decisions`. The [search of the Hub for
the name](https://huggingface.co/datasets?search=swiss-german-decisions) lists every public
dataset of that name, yours among them.

Right after publishing, the viewer shows "The dataset viewer should be available soon." The Hub
processes a new dataset in the background, and the rest of the page works at once. Go on with
step 6 and come back to the viewer afterwards.

**In the output**

The last lines, with your user name in the place of `YOUR_NAME`:

```text
done: https://huggingface.co/datasets/YOUR_NAME/swiss-german-decisions
The viewer on that page needs a few minutes to process a new dataset.
next step: uv run scripts/check_dataset.py --repo YOUR_NAME/swiss-german-decisions
```

- **Must appear:** the line that starts with `done:` and holds the address of your dataset.
- **Stop if:** the script ends without that line. One possible cause is an access token without
  write access to your own repos.

> [!IMPORTANT]
> **Check yourself**
> - [ ] Your dataset page → the viewer → the configs `swiss_de`, `massive_de` and `massive_en`,
>   each with three splits.
> - [ ] Your dataset page → the top of the page → the licence, the languages and the source
>   datasets appear as tags.
> - [ ] Your dataset page → "Files and versions" → the data lies in the repo as Parquet files.
> - [ ] Your dataset page → "Use this dataset" → the code that loads your dataset.

**What it means**

The script creates the repo if it does not exist, uploads one config at a time and writes the
card. Every upload is a commit, because a dataset repo is a git repository.

| Option | What it does |
| --- | --- |
| `--private` | Keeps the repo private. Without it the repo is public. The viewer may not show private datasets on every plan |
| `--card-only` | Changes the card later without uploading the data again. Edit `dataset_card.md` and run the same command with this option |

## 6. Check the published dataset

> [!NOTE]
> **In this step**
> - **Goal:** the dataset on the Hub has passed the same checks as the local build.
> - **You do:** run the check script against your repo.

**Commands**

```bash
uv run scripts/check_dataset.py --repo YOUR_NAME/swiss-german-decisions
```

**In the output**

- **Must appear:** the line `All checks passed.`
- **Stop if:** the script ends without that line.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → the line `All checks passed.`
> - [ ] Your dataset page → the viewer shows rows now. If it does not, reload the page after a
>   few minutes.

**What it means**

This run reads the files of the repo directly and does not wait for the viewer.

## What you have now

| Thing | Where | Content |
| --- | --- | --- |
| Your dataset | `YOUR_NAME/swiss-german-decisions` on the Hub, [found by its name](https://huggingface.co/datasets?search=swiss-german-decisions) | The configs `swiss_de`, `massive_de` and `massive_en`. Each has the splits `train` with 4,000 rows, `calibration` with 500 and `test` with 1,000 |
| The local build | `build/` on your computer | The same rows as Parquet files |
| The source files | The Hugging Face cache on your computer | About 1.5 GB |

The baselines of the split `test` in `swiss_de`, against which chapter 4 reads every score:

| Question | Always the same answer | Right |
| --- | --- | --- |
| `law_area` | `social_law` | 44.9% |
| `approved` | `False`, the appeal was dismissed | 72.8% |

## What the result depends on

| It depends on | What this chapter showed |
| --- | --- |
| Cases with correct answers | Without them you can neither measure a model nor train one. Here the courts have published them. In a project of your own they have to come from past decisions or from people who label cases |
| The baseline | A question where one answer dominates leaves little room above the baseline. 72.8% of the appeals in the split `test` were dismissed. In chapter 0 all three systems ended at the count of "always no" |
| The question itself | A dataset does not tell you in advance whether a question can be answered from the text. Chapter 4 finds that no system gets past the baseline on the question `approved` |

## Exercises

We have not run these three exercises.

**Exercise 1: a French config**

Build a French config. The source holds French and Italian court decisions with the same fields.

**Exercise 2: a `score` question**

Add a `score` question.
[mteb/amazon_reviews_multi](https://huggingface.co/datasets/mteb/amazon_reviews_multi) has
German and English reviews with one to five stars. Its card states no licence, so evaluate on it
and do not republish it.

**Exercise 3: instructions in English**

Write the instructions of `swiss_de` in English and keep the German state. Chapter 4 can then
measure whether the language of the instruction matters.

## If something goes wrong

| Step | Symptom | Cause | What to do |
| --- | --- | --- | --- |
| 2 | The cells of the notebook show no output, or an old one | The cells have not run in this session. By default marimo does not run them on opening, and it shows the output of your last session until they have run | Run them all with the button in the lower right corner |
| 5 | The viewer shows "The dataset viewer should be available soon." | The Hub processes a new dataset in the background | Reload the page after a few minutes. The rest of the page works at once |
| Later, with `massive_de` | An error that starts with `ValueError: Question 'intent': this model reads at most 26 options for a choice question, got 60` | For a chat model the pipeline of Transformers accepts at most 26 options per `choice` question | Ask the question `scenario`, which has 18 options |
| Your own code | `Dataset scripts are no longer supported` | The repo holds no data files, only a Python script that fetches the data. `rcds/swiss_judgment_prediction` is such a repo | Use the XL version, which keeps its data in the repo |

## Tested

| Step | Status | Date |
| --- | --- | --- |
| `scripts/build_dataset.py`, full run | Run on the test machine, 214 seconds including the download | 19 Nov 2026 |
| `scripts/check_dataset.py` on `build/` | Run on the test machine, confirmed in the first walkthrough | 22 Nov 2026 |
| Rows sent through the `decision` pipeline | One row each from `swiss_de` and `massive_de`, with a small chat model | 19 Nov 2026 |
| `scripts/publish_dataset.py` | Confirmed in the first walkthrough, published as `vaclavpechtor/swiss-german-decisions` | 22 Nov 2026 |
| The repo name filled into the card, `--card-only` | The handling of the card was tested without the Hub. Not yet run against the Hub | 23 Nov 2026 |
| An access token without write access in step 5 | Not yet run. What the script prints in that case is not known | |
| The dataset page and its viewer | Confirmed in the first walkthrough. The viewer appeared after a short wait | 22 Nov 2026 |
| `scripts/check_dataset.py --repo` | Run on the test machine against the published dataset | 22 Nov 2026 |
| Reproducibility of the build | The published dataset is identical, row for row, to the build on the test machine | 22 Nov 2026 |
| `scripts/build_dataset.py` split into smaller functions | All three Swiss splits are identical, in every column, to the published dataset | 24 Nov 2026 |
| `notebooks/02_build_the_dataset.py` | All cells run on the test machine, also in a clean environment with `uv`. The charts were rendered and looked at. Not opened in a browser | 24 Nov 2026 |
| The search of the Hub for the name of the dataset | Opened. It listed the datasets of `vaclavpechtor` with that name | 1 Dec 2026 |
| The text of the notebook on running its cells | Changed on 1 December 2026. The file compiles. Not opened in a browser | 1 Dec 2026 |
