# Chapter 2: Publish the evaluation dataset

| | |
| --- | --- |
| **Goal** | Build a German decision dataset from public sources and publish it under your account |
| **Hugging Face service** | Dataset repos, the dataset card, the viewer, the local cache |
| **Decision-model essential** | One state can carry several typed questions |
| **Cost** | $0 |
| **Time** | About 20 minutes, of which 5 are waiting |
| **Downloads** | About 1.5 GB, cached after the first run |

The 100 court cases of chapter 0 came from a dataset that was built for this tutorial. In this chapter you build the same dataset yourself and publish it under your own account. From chapter 3 on, every command reads your copy.

Everything in the later chapters is measured on this dataset. A mistake here would flow into every result, so this chapter builds, checks and only then publishes.

## 1. The row format

Every row is a complete decision request plus the correct answers:

| Column | Content |
| --- | --- |
| `state` | The text to decide about |
| `questions` | The typed questions, as a JSON string |
| `gold` | The correct answer for every question, as a JSON string |

One row of the Swiss config, shortened:

```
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

The questions follow the same format as in chapter 1. It is the format of the Transformers `decision` pipeline, so a row can be sent to a model as it is.

Note the essential of this chapter: **one state, two questions**. A decision model reads the case once and answers both. With a classic classifier you would train two models.

## 2. The sources

### Swiss court decisions

The source is [rcds/swiss_judgment_prediction_xl](https://huggingface.co/datasets/rcds/swiss_judgment_prediction_xl), published under CC BY-SA 4.0. Each case has the facts, the court's considerations, the outcome (approval or dismissal) and, for many cases, the area of law.

Four things about this source shape the build:

- **Facts only.** The considerations contain the court's reasoning and would reveal the outcome. The state is the `facts` section.
- **Read directly.** The repo stores its data as compressed JSON lines, which the build script downloads and reads. [Note 1](#note-1-datasets-with-loading-scripts) at the end of this chapter says why the older version of this dataset is not used.
- **The files are not in random order.** In a test, the first 1,500 German rows of one file had no area of law in 12 percent of the cases. Over the whole file it was 52 percent. The script therefore reads every row and keeps a uniform random sample.
- **The splits follow time.** Training cases end in 2015, calibration cases are from 2016 and 2017, and test cases from 2018 to 2022. A model is tested on cases newer than anything it was trained on.

### MASSIVE

The second source is another kind of decision: short everyday requests with many possible answers. No later chapter depends on it. It is in the dataset for your own experiments, and an exercise at the end of chapter 4 uses it.

[MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) holds the same voice assistant utterances in 51 languages, under CC BY 4.0. The build uses the copy at [mteb/amazon_massive_intent](https://huggingface.co/datasets/mteb/amazon_massive_intent), which loads without a script.

German and English rows share their ids. That allows a clean comparison: the same utterance, the same correct answer, only the language differs.

Each utterance gets two questions:

- `intent`, with 60 options such as `alarm_set`
- `scenario`, with 18 options such as `alarm`. The scenario is the first part of the intent name.

The second question exists for a practical reason. For a general chat model the Transformers pipeline accepts at most 26 options per choice question. With 60 it stops with:

```
ValueError: Question 'intent': this model reads at most 26 options for a choice question, got 60 (`labels.choice` in its decision config).
```

Trained decision models have their own limits, often higher. With both questions in the dataset, every model in the later chapters can answer at least one of them.

One caveat: the Strands Decider card lists MASSIVE under "calibration and evaluation only, not training". Its absolute scores on MASSIVE are therefore not independent. The difference between German and English remains informative. The Swiss data appears nowhere on that card.

## 3. Build the dataset locally

```bash
uv run scripts/build_dataset.py
```

The first run downloads about 1.5 GB into the Hugging Face cache and took three and a half minutes on the test machine. Later runs skip the download and took about a minute and a half.

Expected output of `build_dataset.py`, shortened:

```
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

The sample is drawn with a fixed seed, so your numbers should match these.

### What the output tells you

- **Usable rows.** A row is usable if it is German, names one of the four areas of law, is labelled approval or dismissal, and has at least 200 characters of facts. Between a quarter and a third of the source rows pass.
- **The majority baseline.** A model that always answers "dismissed" is right in 72.8 percent of the test cases. A model that always answers `social_law` is right in 44.9 percent. Every later result has to be read against these numbers. An accuracy of 75 percent on `approved` would be close to worthless.
- **Text length.** The median state has about 2,700 characters, and one test case in ten exceeds 6,700. One measured row of 2,231 characters came to 990 tokens. By that ratio the median state is about 1,200 tokens and the 90th percentile about 3,000. Long documents are the stated weak spot of Strands Decider, so truncation will matter in chapter 3.
- **Three splits, three purposes.** `train` is for training: chapter 0 used 800 of its cases, and chapter 5 will use all 4,000. `calibration` is for fitting the model's confidence and for trying things out, as chapter 0 did with 100 of its cases. `test` is for the final numbers and for nothing else.

### The same step as a notebook

The script prints the numbers. The notebook `notebooks/02_build_the_dataset.py` shows how a row comes about, and why the sample is drawn the way it is.

```bash
uvx marimo edit --sandbox notebooks/02_build_the_dataset.py
```

It reads one of the three source files, which takes about 15 seconds. In the notebook you can:

- follow one court case through the filter and into its row
- see how many cases each check of the filter removes
- compare the first 500 usable cases of the file with a random sample
- read the functions of the script next to their results

One finding is worth the time. The first 500 usable cases of the file all come from one court, and social law has a share of 32 percent among them instead of 51 percent. That is why the script reads every file to the end before it samples.

## 4. Check the dataset

```bash
uv run scripts/check_dataset.py
```

Expected output of `check_dataset.py`:

```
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

The script checks every row: the JSON parses, the answers match the questions, each answer is an allowed option, no id sits in two splits, and the German and English MASSIVE rows line up. Open `scripts/check_dataset.py` to see how little code that takes.

Then read a few rows yourself. A check script finds broken structure. It does not find a question that makes no sense.

## 5. Publish it

Read `dataset_card.md` first. It becomes the README of your dataset repo. You are the publisher, so the card speaks in your name. Change what you do not want to sign, in particular the section on limits. The script replaces the placeholder repo name in the code example with yours.

Then publish:

```bash
uv run scripts/publish_dataset.py YOUR_NAME/swiss-german-decisions
```

The script creates the repo if it does not exist, uploads one config at a time and writes the card. The repo is public. Add `--private` to keep it private. The viewer may not show private datasets on every plan.

To change the card later without uploading the data again, edit `dataset_card.md` and run the same command with `--card-only`.

Expected output of `publish_dataset.py`, last lines:

```
done: https://huggingface.co/datasets/YOUR_NAME/swiss-german-decisions
The viewer on that page needs a few minutes to process a new dataset.
next step: uv run scripts/check_dataset.py --repo YOUR_NAME/swiss-german-decisions
```

Then open `https://huggingface.co/datasets/YOUR_NAME/swiss-german-decisions`. Right after publishing, the viewer shows "The dataset viewer should be available soon." That is normal. The Hub processes a new dataset in the background, and the rest of the page works at once. Reload after a few minutes and look at four things:

1. **The viewer.** The subset menu offers `swiss_de`, `massive_de` and `massive_en`, each with three splits.
2. **The card.** The licence, languages and source datasets appear as tags at the top of the page.
3. **Files and versions.** The data lies in the repo as Parquet files. Every upload is a commit. A dataset repo is a git repository.
4. **Use this dataset.** The button shows the code that loads your dataset.

Finally, run the checks against the published version. This reads the files directly and does not wait for the viewer:

```bash
uv run scripts/check_dataset.py --repo YOUR_NAME/swiss-german-decisions
```

### A note on licences

The Swiss source is CC BY-SA 4.0. Material derived from it must be shared under the same licence and must name the source. MASSIVE is CC BY 4.0 and requires attribution. The card template does both. This is a description of the licence terms, not legal advice. Read the source cards before you publish.

## It depends

Where does a small decision model do the work of a large LLM? This chapter adds three conditions.

- **On cases with correct answers.** Without them you can neither measure a model nor train one. Here the courts have published them. In a project of your own they have to come from somewhere: from past decisions, or from people who label cases.
- **On the baseline.** A question where one answer dominates leaves little to win. 72.8% of the appeals in the test split were dismissed, and chapter 0 showed what follows: all three systems ended where "always no" ends.
- **On the question itself.** A dataset does not tell you in advance whether a question can be answered from the text. Chapter 4 finds that for the outcome of an appeal no system gets past the baseline.

## Done when

- [ ] `scripts/check_dataset.py` ends with `All checks passed.` on the local build.
- [ ] Your dataset page shows three subsets in the viewer.
- [ ] The card names both sources and the licence.
- [ ] `scripts/check_dataset.py --repo ...` passes on the published dataset.
- [ ] You can state the majority baseline for `approved` and say why it matters.

## Extend it

- Build a French config. The source holds French and Italian cases with the same fields.
- Add a `score` question. [mteb/amazon_reviews_multi](https://huggingface.co/datasets/mteb/amazon_reviews_multi) has German and English reviews with one to five stars. Its card states no licence, so evaluate on it and do not republish it.
- Write the instructions of `swiss_de` in English and keep the German state. Chapter 4 can then measure whether the language of the instruction matters.

## Notes

Observations that depend on the software version. They may no longer apply when you read this.

### Note 1: Datasets with loading scripts

Some older datasets on the Hub hold no data files, only a Python script that fetches the data from elsewhere. `rcds/swiss_judgment_prediction`, the older version of the Swiss source, is one of them. Current versions of `datasets` refuse such repos with `Dataset scripts are no longer supported`, and the viewer does not show them. This walkthrough uses the XL version, which keeps its data in the repo.

Observed on 19 November 2026 with datasets 5.2.0.

## Tested

| Step | Status | Date |
| --- | --- | --- |
| `scripts/build_dataset.py`, full run | Run on the test machine, 214 seconds including the download | 19 Nov 2026 |
| `scripts/check_dataset.py` on `build/` | Run on the test machine, confirmed in the first walkthrough | 22 Nov 2026 |
| Rows sent through the `decision` pipeline | One row each from `swiss_de` and `massive_de`, with a small chat model | 19 Nov 2026 |
| `scripts/publish_dataset.py` | Confirmed in the first walkthrough, published as `vaclavpechtor/swiss-german-decisions` | 22 Nov 2026 |
| Repo name filled into the card, `--card-only` | Card handling tested without the Hub. Not yet run against the Hub | 23 Nov 2026 |
| The dataset page and its viewer | Confirmed in the first walkthrough. The viewer appeared after a short wait | 22 Nov 2026 |
| `scripts/check_dataset.py --repo` | Run on the test machine against the published dataset | 22 Nov 2026 |
| Reproducibility of the build | The published dataset is identical, row for row, to the build on the test machine | 22 Nov 2026 |
| `scripts/build_dataset.py` split into smaller functions | All three Swiss splits are identical, in every column, to the published dataset | 24 Nov 2026 |
| `notebooks/02_build_the_dataset.py` | All cells run on the test machine, also in a clean environment with `uv`. The charts were rendered and looked at. Not opened in a browser | 24 Nov 2026 |
