# Chapter 5: Train it for longer and publish it

> [!NOTE]
> **At the end of this chapter**
> - You have trained the small decision model on all 4,000 training court cases, in one Job of
>   about half an hour.
> - You have compared it with the hosted LLM and with Strands Decider, on the 1,000 court cases
>   of chapter 4.
> - You can say on which question the training helped and on which it did not.
> - You have a public model repo on the Hub that holds your trained decision model, with a card
>   that states its results and its limits.

## What this is about

Chapter 0 trained the small decision model for four minutes, and the model was gone when its Job
ended. Chapter 4 then measured three systems on 1,000 court cases. On the area of law the best
of them was the hosted LLM, with 95.2%.

This chapter trains the small decision model again, on all 4,000 training court cases and for 26
minutes. It measures the result on the same 1,000 court cases, with the script of chapter 4. And
it keeps the model: the Job publishes it in a model repo on the Hub.

| System | What it is | Parameters | A decision model? | Trained on court cases? |
| --- | --- | --- | --- | --- |
| The trained decision model | The small decision model of chapter 0, Qwen3.5 0.8B, after the training of step 1 | 0.8 billion | Yes, a specialist | Yes, on 4,000 |
| Way 1, the hosted LLM | Gemma 4 31B, with a JSON schema | 31 billion | No | No |
| Way 3, Strands Decider | Strands Decider v2 E4B | 8 billion | Yes, a generalist | No |

Ways 1 and 3 answered the 1,000 court cases in chapter 4, and their answers are in your answers
repo. Way 2, the plain model, is left out here. Strands Decider is built on it, and in step 5 of
chapter 4 the difference between the two on the area of law was too small to count.

The three systems differ in more than their size. Only the trained decision model has seen court
cases with their correct answers. That is the choice a team has: train a small model on cases of
its own, or take a large model as it is.

| Concept | What it is | Step |
| --- | --- | --- |
| Training step | One update of the model, computed from 8 court cases | 2 |
| Pass | One run through all 4,000 training court cases, in 500 training steps. Unsloth calls it an epoch | 2 |
| Loss | The number that the training makes smaller. It is lower when the model gives the correct answers a higher probability | 2 |
| Baseline, interval | The accuracy of "always the same answer", and the margin around an accuracy. [Step 4 of chapter 4](04-accuracy-and-calibration.md#4-accuracy-against-the-baseline) explains both | 3 |
| Case by case | The court cases where only one of two systems is right. [Step 5 of chapter 4](04-accuracy-and-calibration.md#5-one-way-against-another) explains the table | 3 |
| Specialist, generalist | A decision model that was trained for the questions of one task, and a decision model that takes any typed question | 5 |
| Adapter, decision head | The two parts of a model that the training changes. [Step 2 of chapter 1](01-explore-the-hub.md#2-read-a-model-card) met both on the card of Strands Decider | 6 |
| Model repo, model card | A repo on the Hub that holds a model, and the README of that repo | 6 |

| The court cases | |
| --- | --- |
| The split `train` | 4,000 court cases from the years up to 2015. The training reads each of them twice |
| The split `calibration` | 500 court cases of 2016 and 2017. The Job decides them after each pass, so that you see what a pass changes |
| The split `test` | The 1,000 court cases of chapter 4, from 2018 to 2022. The Job decides them once, at the end |
| The cut | When a system decides, every state is cut at 25,000 characters, as in chapter 4. The training reads a court case up to 4,096 tokens, which cuts 32 of the 4,000 |

## The map

```mermaid
flowchart LR
    D[("YOUR_NAME/swiss-german-decisions<br/>splits train, calibration and test")]
    B[("unsloth/Qwen3.5-0.8B<br/>base model")]
    D -->|"5,500 court cases"| J["Job: train_and_publish.py<br/>step 1"]
    B -->|"0.8 billion parameters"| J
    J -->|"log"| L["hf jobs logs<br/>steps 2 and 5"]
    J -->|"config trained"| A[("YOUR_NAME/swiss-german-decisions-answers<br/>answers repo of chapter 4")]
    J -->|"adapter, decision head, card"| M[("YOUR_NAME/swiss-german-decisions-qwen3.5-0.8b<br/>model repo on the Hub, step 6")]
    A -->|"hosted, strands, trained"| S["score.py<br/>steps 3 and 4"]
```

## Before you start

| | |
| --- | --- |
| **You need** | Your dataset of [chapter 2](02-publish-the-dataset.md), your answers repo of [chapter 4](04-accuracy-and-calibration.md) with the configs `hosted` and `strands`, and the setup and the credits of [chapter 0](00-teaser.md). Your access token needs write access to your own repos, as in chapters 2 and 4 |
| **Cost** | About 55 cents. The Job ran for 32 minutes on a flavor that cost 1 dollar per hour on 29 November 2026. The [pricing page for Jobs](https://huggingface.co/docs/hub/jobs-pricing) has the current price |
| **Waits** | The Job of step 1 waited about 8 minutes for a GPU and then ran for 32 minutes |
| **Downloads** | None on your computer |
| **Scripts** | [`scripts/train_and_publish.py`](scripts/train_and_publish.py) runs on the rented GPU. [`scripts/score.py`](scripts/score.py) runs on your computer |
| **Hugging Face service** | Jobs, model repos |
| **Decision-model essential** | Decision head and adapter, specialist and generalist |

Run every command from the root of this repository.

## 1. Start the training Job

> [!NOTE]
> **In this step**
> - **Goal:** a Job trains the small decision model on your 4,000 training court cases, measures
>   it and publishes it.
> - **You do:** start one Job.
> - **Wait:** about 40 minutes. In our run the Job waited 8 minutes for a GPU and ran for 32
>   minutes.

**Commands**

The Job runs [`scripts/train_and_publish.py`](scripts/train_and_publish.py) on the rented GPU.
Put your user name in the place of `YOUR_NAME`, three times:

```bash
hf jobs uv run --detach --flavor a10g-small --timeout 90m --secrets HF_TOKEN \
    scripts/train_and_publish.py --repo YOUR_NAME/swiss-german-decisions \
    --answers YOUR_NAME/swiss-german-decisions-answers \
    --model-repo YOUR_NAME/swiss-german-decisions-qwen3.5-0.8b
```

**While you wait**

The list of your Jobs is at
[huggingface.co/settings/jobs](https://huggingface.co/settings/jobs). The Job needs neither your
terminal nor your computer. Read "What it means" below. Step 2 needs the finished Job.

**In the output**

- **Must appear:** the command prints the id of the Job and a link to the page of the Job.
- **May differ:** the id, and the wait in the status Scheduling. On 2 December 2026 an
  `a10g-small` was free after about 8 minutes. On the same evening no `a10g-large` was free for
  more than 20 minutes.
- **Stop if:** the Job still has the status Scheduling after ten minutes. The box in [step 2 of
  chapter 0](00-teaser.md#2-start-the-two-jobs) says what to do then.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The page of the Job, at the link that the command printed → a status: Scheduling at
>   first, then Running.
> - [ ] [The models with this name on the
>   Hub](https://huggingface.co/models?search=swiss-german-decisions-qwen3.5-0.8b) → once the
>   Job runs, the list holds `YOUR_NAME/swiss-german-decisions-qwen3.5-0.8b`. The repo stays
>   empty until the Job ends.

**What it means**

| Part of the command | What it does |
| --- | --- |
| `--flavor a10g-small` | The flavor of chapter 0: one Nvidia A10G with 24 GB of GPU memory. The training needed 3.2 GB of it |
| `--timeout 90m` | Stops the Job after 90 minutes of running. That caps its cost at 1.50 dollars |
| `--secrets HF_TOKEN` | Passes your access token to the Job. The Job needs it to create the model repo and to write to your answers repo |
| `--detach` | Returns at once, as in chapter 0 |
| `--repo`, `--answers`, `--model-repo` | Your dataset of chapter 2, your answers repo of chapter 4, and the name of the model repo that the Job creates |

The Job does these things one after the other:

| What the Job does | How long in our run |
| --- | --- |
| It creates your model repo. An access token without write access fails here, in the first seconds | Seconds |
| It loads the 5,500 court cases, installs Unsloth and loads the base model | Under 2 minutes, together with the uploads at the end |
| It trains: the first pass, 500 training steps | 13.8 minutes |
| It decides the 500 court cases of the split `calibration` | About 1 minute |
| It trains: the second pass | 12.1 minutes |
| It decides the split `calibration` again, then the 1,000 court cases of the split `test` | About 3 minutes |
| It asks the trained model three questions about five messages. Step 5 reads the answers | Seconds |
| It uploads the answers to your answers repo and the model to your model repo | Seconds |

The training is the one of chapter 0, with more of everything:

| | Chapter 0, Job 2 | This chapter |
| --- | --- | --- |
| Training court cases | 800 | 4,000 |
| How often the training reads a court case | Once | Twice |
| Training steps of 8 court cases | 100 | 1,000 |
| Time of the training | 3.9 minutes | 25.9 minutes |
| Measured on | 100 court cases of the split `test` | 500 of the split `calibration` after each pass, then all 1,000 of the split `test` |
| The model after the Job | Gone | In your model repo |

<details>
<summary>How were these settings chosen?</summary>

By measuring, before this chapter was written. Six Jobs on an L4 ran
[`scripts/explore_chapter5.py`](scripts/explore_chapter5.py). Each trained for two passes and
decided the split `calibration` at five points of the training.

| Tried | Area of law right on the split `calibration` |
| --- | --- |
| The model of this chapter with three seeds, after two passes | 94.8% to 97.2% |
| The same three runs after one pass | 88.4% to 94.0% |
| A model with 2 billion parameters in place of 0.8 billion | Not better |
| A learning rate of 2e-5 in place of 2e-4 | Worse |

The sixth Job trained a plain classifier, which is a topic of its own and no part of this
chapter. None of the six read the split `test`. The Job of this chapter is the first that
decides it with a trained model.

</details>

<details>
<summary>Why does the Job train in a second process?</summary>

The Job holds your access token. The training uses Unsloth, a package from outside this
repository, and it needs no access token: it reads the court cases from a file and the base
model from a public repo. The script therefore starts the training in a process of its own and
removes the access token from the environment of that process. The log shows the effect: the
training process prints a warning that its requests to the Hub are unauthenticated.

</details>

## 2. What the training changed

> [!NOTE]
> **In this step**
> - **Goal:** you know what each pass of the training changed, on court cases that the training
>   did not read.
> - **You do:** check that the Job is finished and read its log.

**Commands**

Put the id of the Job in the place of `JOB_ID`:

```bash
hf jobs ps -a
hf jobs logs JOB_ID
```

**In the output**

The log has several hundred lines. Most of them are downloads, progress bars and warnings. The
lines of the training, from our run on `a10g-small` on 2 December 2026. Three dots stand for
lines that are left out, among them a banner of Unsloth:

```text
Training: 1,000 training steps of 8 court cases, 2 passes over 4,000 court cases
    38 million of 891 million parameters are trained
    ...
    training step    50 of 1,000, loss 0.610, 3.0 minutes
    training step   100 of 1,000, loss 0.469, 4.2 minutes
    ...
    training step   500 of 1,000, loss 0.398, 13.8 minutes

After pass 1 of 2: 500 court cases of the split calibration
    ...
    area of law       477 of 500 right
    appeal approved   355 of 500 right
    training step   550 of 1,000, loss 0.353, 15.1 minutes
    ...
    training step 1,000 of 1,000, loss 0.328, 25.9 minutes

After pass 2 of 2: 500 court cases of the split calibration
    ...
    area of law       486 of 500 right
    appeal approved   355 of 500 right
```

The end of the log:

```text
===== TRAINING RESULT =====
unsloth/Qwen3.5-0.8B after 1,000 training steps: 2 passes over 4,000 court cases, on NVIDIA A10G

The split calibration, 500 court cases
                      after pass 1    after pass 2    always the same answer
    area of law       477 of 500      486 of 500      232 of 500 (social_law)
    appeal approved   355 of 500      355 of 500      355 of 500 (no)

The split test, 1,000 court cases
                      right           always the same answer
    area of law       978 of 1,000    449 of 1,000 (social_law)
    appeal approved   728 of 1,000    728 of 1,000 (no)

The five messages of chapter 1, with questions that the training never saw
    stelle            5 of 5 right
    dringlichkeit     2 of 5 right, the answer is always hoch
    beschwerde        4 of 5 right, the answer is always nein

    the training took 25.9 minutes, 1.56 seconds per training step
    loss 0.610 at the first report, 0.328 at the last
    0.12 seconds per court case when the model decides
    3.2 GB of GPU memory at the peak
    the answers: https://huggingface.co/datasets/vaclavpechtor/swiss-german-decisions-answers-chapter5, config trained
    the model: https://huggingface.co/vaclavpechtor/swiss-german-decisions-qwen3.5-0.8b
===== END =====

done
```

- **Must appear:** the line `===== TRAINING RESULT =====`, the line `===== END =====` and `done`
  as the last line.
- **May differ:** the counts, the loss and the minutes. In the Jobs that chose the settings,
  three seeds gave 474 to 486 of 500 after two passes. The two addresses at the end carry your
  user name and the name of your answers repo.
- **Stop if:** the log ends without `done`, or its last line starts with `done, with errors`.
  The table "If something goes wrong" says what to do.

> [!IMPORTANT]
> **Check yourself**
> - [ ] `hf jobs ps -a` → the row of the Job shows that it has ended.
> - [ ] The log → the block `TRAINING RESULT` → your counts for `area of law` after pass 1 and
>   after pass 2. Write them down.
> - [ ] The same block → the split `test` → your count for `area of law`.
> - [ ] The log → the line `training step 1,000 of 1,000` → your loss, next to the loss of the
>   line `training step    50`.

**What it means**

The loss falls fast at first and slowly later: from 0.610 to 0.398 in the first pass, and to
0.328 in the second. It does not fall with every line. A loss is measured on the court cases of
the training, so it does not say how the model decides new ones.

The counts after each pass say that. The 500 court cases of the split `calibration` are from
2016 and 2017, and the training read none of them. After the first pass the model has 477 of
them right, after the second 486. The second pass added 9 court cases.

| Training | Area of law right | Measured on |
| --- | --- | --- |
| None. Job 1 of chapter 0 read the model through the `decision` pipeline | 63 of 100 | 100 court cases of the split `test` |
| 100 training steps on 800 court cases, in Job 2 of chapter 0 | 93 of 100 | The same 100 court cases |
| 500 training steps: every training court case once | 477 of 500, which is 95.4% | The split `calibration` |
| 1,000 training steps: every training court case twice | 486 of 500, which is 97.2% | The split `calibration` |
| The same 1,000 training steps | 978 of 1,000, which is 97.8% | The split `test` |

The rows do not form one series, because they are measured on 100, 500 and 1,000 court cases.
Step 3 compares systems on the same court cases.

The line `appeal approved` did not move: 355 of 500 after both passes, which is the baseline.
Step 4 comes back to the outcome.

## 3. The trained model against the LLM

> [!NOTE]
> **In this step**
> - **Goal:** you know whether the trained decision model is right more often than the hosted
>   LLM, on the same 1,000 court cases.
> - **You do:** run the script of chapter 4 for three systems.

**Starting point**

Your answers repo holds the configs `hosted` and `strands` since chapter 4. The Job of step 1
added the config `trained`: the answers of the trained decision model to the splits
`calibration` and `test`.

**Commands**

[`scripts/score.py`](scripts/score.py) runs on your computer, as in step 3 of chapter 4.
`--ways` names the three configs:

```bash
uv run scripts/score.py --answers YOUR_NAME/swiss-german-decisions-answers --ways hosted,strands,trained
```

**In the output**

The script prints the five tables of chapter 4. The first table and the upper half of the third,
from our run on 3 December 2026:

```text
Accuracy on the test split, 1,000 court cases. In brackets the 95% interval.

                      always the same answer        way 1, hosted LLM             way 3, decision model         trained
  court cases answered                              1,000                         1,000                         1,000
  law_area            44.9% (social_law)            95.2% (93.7% to 96.4%)        93.8% (92.1% to 95.1%)        97.8% (96.7% to 98.5%)
  approved            72.8% (nein)                  74.4% (71.6% to 77.0%)        73.6% (70.8% to 76.2%)        72.8% (70.0% to 75.5%)
  no usable answer                                  0 of 2,000                    0 of 2,000                    0 of 2,000

Case by case: is one way right where the other is wrong?
The last number says how likely such a split is if both ways are equally good.

  law_area
  way 1, hosted LLM and way 3, decision model: both right 931, only the first 21, only the second 7, neither 41, likelihood 0.01
  way 1, hosted LLM and trained: both right 941, only the first 11, only the second 37, neither 11, likelihood 0.00
  way 3, decision model and trained: both right 927, only the first 11, only the second 51, neither 11, likelihood 0.00
```

- **Must appear:** the first lines of the two tables, and a column `trained` in the first one.
- **May differ:** the numbers of the column `trained`. The other two columns are your numbers of
  chapter 4.
- **Stop if:** the first table has no column `trained`. Then your answers repo has no config
  `trained`, and the Job of step 1 has not uploaded its answers.

> [!IMPORTANT]
> **Check yourself**
> - [ ] Your first table → the line `law_area` → the column `trained` next to the column of the
>   hosted LLM. Ours: 97.8% and 95.2%.
> - [ ] The same line → the two intervals in brackets → do they overlap? Ours do not: the lower
>   one ends at 96.4%, the upper one starts at 96.7%.
> - [ ] Your third table → `law_area` → the line of the hosted LLM and `trained` → the counts
>   after `only the first` and `only the second`. Ours: 11 and 37.

**What it means**

> [!TIP]
> **The result**
>
> A decision model with 0.8 billion parameters, trained for 26 minutes on 4,000 court cases,
> names the area of law correctly in 97.8% of 1,000 court cases. The hosted LLM with 31 billion
> parameters is right in 95.2%.

The trained decision model gives a wrong answer in 22 of the 1,000 court cases, the hosted LLM
in 48. The third table looks at each court case. In 37 court cases only the trained decision
model is right, in 11 only the hosted LLM. The likelihood at the end of the line says how often
two equally good systems would give such a split. It rounds to 0.00.

Against Strands Decider the counts are 51 and 11. Strands Decider has 8 billion parameters and
was trained for decisions in general.

The result does not say that a small model is better than a large one. The hosted LLM and
Strands Decider have never seen court cases with their correct answers. The result says what
4,000 such court cases are worth: with them, a small model is ahead of a large one that has
none.

Chapter 4 found a limit for ready-made decision models. In [step 10 of chapter
4](04-accuracy-and-calibration.md#10-six-smaller-decision-models), `d3-lite` with 0.85 billion
parameters had 80.2% of the areas of law right. Its page on the Hub names the same base model,
Qwen3.5 0.8B. Trained on your court cases, that base model has 97.8%.

## 4. The outcome

> [!NOTE]
> **In this step**
> - **Goal:** you know what the training did not change.
> - **You do:** read the lines of `approved` in the output of step 3.

**In the output**

The lower half of the second table and of the third, from the same run:

```text
  approved            correct                       way 1, hosted LLM             way 3, decision model         trained
  nein                728                           972                           970                           1,000
  ja                  272                           28                            30                            0

  approved
  way 1, hosted LLM and way 3, decision model: both right 726, only the first 18, only the second 10, neither 246, likelihood 0.18
  way 1, hosted LLM and trained: both right 722, only the first 22, only the second 6, neither 250, likelihood 0.00
  way 3, decision model and trained: both right 717, only the first 19, only the second 11, neither 253, likelihood 0.20
```

- **Must appear:** the lines `nein` and `ja` of the second table, and three lines under
  `approved` in the third.
- **May differ:** the counts of the column `trained`.

> [!IMPORTANT]
> **Check yourself**
> - [ ] Your first table, in step 3 → the line `approved` → the column `trained` next to the
>   column `always the same answer`. Ours: 72.8% in both.
> - [ ] Your second table → the line `ja` → how often does the trained decision model answer
>   that the appeal was approved? Ours: 0 times.
> - [ ] Your third table → `approved` → the line of the hosted LLM and `trained` → the two
>   counts. Ours: 22 and 6.

**What it means**

The trained decision model answers `nein` for every one of the 1,000 court cases: the appeal was
dismissed. That is "always the same answer", and it has exactly the baseline of 72.8%.

It was the same at every stage of the training:

| Training | Outcome right | Baseline |
| --- | --- | --- |
| 100 training steps, in chapter 0 | 77 of 100 | 77 of 100 |
| 500 training steps | 355 of 500 | 355 of 500 |
| 1,000 training steps | 355 of 500 | 355 of 500 |
| 1,000 training steps, on the split `test` | 728 of 1,000 | 728 of 1,000 |

Every training court case came with both questions and both correct answers. Ten times the
training of chapter 0 still found nothing that is better than "dismissed".

On this question the hosted LLM is right more often, 74.4% against 72.8%. It is right in 22
court cases where the trained decision model is wrong, and the reverse holds for 6. Its interval
still contains the baseline, as step 4 of chapter 4 showed.

The last cell of the notebook of chapter 4 asked whether training can move the outcome above its
baseline. With this model and these 4,000 court cases it cannot. In chapter 4 none of the three
ways showed that it is better than the baseline on this question. The training did not change
that.

## 5. What the model can still do

> [!NOTE]
> **In this step**
> - **Goal:** you know what the trained decision model answers to questions that it was not
>   trained for.
> - **You do:** read three lines of the log of step 2.

**Starting point**

At its end the Job asked the trained decision model about the five messages of chapters 1 and 3.
They are messages to a municipal administration, and each has three questions:

| Question | Type | Allowed answers |
| --- | --- | --- |
| `stelle` | `choice` | Four departments: `einwohnerdienste`, `steueramt`, `tiefbauamt`, `bewilligungen` |
| `dringlichkeit` | `score` | Three levels: `niedrig`, `mittel`, `hoch` |
| `beschwerde` | `noul` | Yes or no: is the message a complaint? |

The training read no message and none of these questions.

**In the output**

The three lines in the block `TRAINING RESULT` of step 2:

```text
The five messages of chapter 1, with questions that the training never saw
    stelle            5 of 5 right
    dringlichkeit     2 of 5 right, the answer is always hoch
    beschwerde        4 of 5 right, the answer is always nein
```

- **Must appear:** the three lines, one per question.
- **May differ:** the level in the line `dringlichkeit`. In the Jobs that chose the settings the
  model answered with the middle level every time. In this run it answers `hoch`.

> [!IMPORTANT]
> **Check yourself**
> - [ ] Your log → the line `stelle` → how many of the five departments are right?
> - [ ] Your log → the lines `dringlichkeit` and `beschwerde` → does each end with
>   `the answer is always`?

**What it means**

> [!TIP]
> **Essential**
>
> A specialist is a decision model that was trained for the questions of one task. A generalist
> takes any typed question. The training of this chapter made a specialist. On its task it is
> more accurate than the generalist. To a yes-or-no question and to a scale from another task it
> gave the same answer every time.

| Question | The trained decision model | What the training had |
| --- | --- | --- |
| `stelle` | Names the right department for all five messages | One `choice` question, the area of law, with other options |
| `beschwerde` | Answers `nein` five times. Four of the messages are no complaints, so four answers are right | One `noul` question, the outcome, where the model also answers `nein` every time |
| `dringlichkeit` | Answers `hoch` five times | No `score` question |

A question with new options still worked here. Five messages are a hint and no measurement.

Strands Decider, the generalist, answered the same questions in [step 4 of chapter
3](03-three-ways-to-decide.md#4-put-the-three-ways-side-by-side). Its answers followed the
message: `hoch` for message 1 and `mittel` for message 4.

| | Strands Decider, a generalist | The trained decision model, a specialist |
| --- | --- | --- |
| Area of law right on the split `test` | 93.8% | 97.8% |
| Parameters | 8 billion | 0.8 billion |
| A new question | You write the question, and the model answers | It needs cases with correct answers, and a training |

## 6. The model repo and its card

> [!NOTE]
> **In this step**
> - **Goal:** you know what the Job published, and what the card says about your model.
> - **You do:** open your model repo on the Hub and answer five questions about it.

**In the browser**

1. Open your model repo: `https://huggingface.co/YOUR_NAME/swiss-german-decisions-qwen3.5-0.8b`.
   [This search of the
   Hub](https://huggingface.co/models?search=swiss-german-decisions-qwen3.5-0.8b) finds it too.
2. Find the answers to these questions. Step 2 of chapter 1 asked such questions about the card
   of Strands Decider. This card is that of your own model:
   - Which base model is it built on, and what does the repo itself contain? The tab "Files and
     versions" shows the files.
   - Under which licence is it published?
   - Which results does the card state, and on which court cases?
   - Which limits does the card state?
   - What does the model tree show?

> [!IMPORTANT]
> **Check yourself**
> - [ ] The model card → your five answers. Compare them with the table below.
> - [ ] The model card → "Results" → the line `law_area` → the same count as in your log of step
>   2.
> - [ ] The tags under the name of the model → `decision-model`.
> - [ ] [The decision models with this name on the
>   Hub](https://huggingface.co/models?other=decision-model&search=swiss-german-decisions) →
>   your model is in the list. It is the list of step 3 in chapter 1, narrowed to this name.

<details>
<summary>The answers</summary>

| Question | Answer for our model |
| --- | --- |
| Base model, and the content of the repo | It is built on `unsloth/Qwen3.5-0.8B`. The repo holds a LoRA adapter in `adapter_model.safetensors`, 43 MB, a decision head in `joint_head.safetensors`, 55 MB, and the files of the tokenizer. The base weights are not in the repo |
| Licence | Apache-2.0, like the base model. The card also names the licence of the training data, CC BY-SA 4.0 |
| Results | 97.8% on the area of law and 72.8% on the outcome, on the 1,000 court cases of the split `test`. Each has its interval and its baseline, and a column that says whether the whole interval lies above the baseline |
| Limits | Three: the model was trained for two questions, on Swiss court decisions in German, and no temperature was fitted. A table shows the answers to the five messages |
| Model tree | The model is one of the adapters of `unsloth/Qwen3.5-0.8B`. On 3 December 2026 the page counted 91 of them |

</details>

**What it means**

> [!TIP]
> **Essential**
>
> The training left the 853 million parameters of the base model as they were. It trained 38
> million new ones: an adapter inside the model and a decision head at its end. Only these two
> are published. Whoever uses your model loads the base model first, then your adapter and your
> decision head.

The base model has 1.7 GB. Your two files have 98 MB together. The model tree and the tag
`decision-model` come from the first lines of the card, which the Job wrote: `base_model`,
`base_model_relation: adapter` and `tags`. The Hub documentation on [model
cards](https://huggingface.co/docs/hub/model-cards) explains these lines, in its section
"Specifying a base model".

The Job also wrote the rest of the card, from the numbers of your run. So the card and the log
agree, and the card states results and limits side by side: the line of the outcome says that
the model is not above the baseline.

| On the model page | What to know |
| --- | --- |
| The section "How to use it" of the card | The code that loads your model through [Unsloth](https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth): the base model, then the adapter and the decision head. We ran these calls in two Jobs on 3 December 2026, with a GPU and without one. From the Hub the model gave the same answer as in the training Job for 100 of 100 decisions |
| The button "Use this model" | It offers code for the library PEFT. We have not run that code. Use the code of the card |
| The note on Inference Providers | No provider serves your model. It is published, and nobody runs it yet. Chapter 6 is about that |
| Public or private | The repo is public, like your dataset. With `--private` in the command of step 1, the Job creates it as private |

## What you have now

| Thing | Where | Content |
| --- | --- | --- |
| Your trained decision model | `YOUR_NAME/swiss-german-decisions-qwen3.5-0.8b` on the Hub | The adapter, the decision head, the card and `training_results.json` with the numbers of the run |
| Its answers | The config `trained` of your answers repo | One row per decision: 1,000 for the split `calibration`, 2,000 for the split `test` |
| Your credits | | About 55 cents less |

What the measurement says about the trained decision model, on the area of law:

| Compared with | Area of law right | Case by case |
| --- | --- | --- |
| The hosted LLM, with about 35 times the parameters and no training on court cases | 97.8% against 95.2% | Only the trained decision model is right in 37 court cases, only the hosted LLM in 11 |
| Strands Decider, with about 9 times the parameters and no training on court cases | 97.8% against 93.8% | 51 and 11 |
| `d3-lite`, a ready-made decision model on the same base model | 97.8% against 80.2% | Not compared |
| The same model after the four minutes of chapter 0 | 93 of 100 then, 978 of 1,000 now | Not compared |

## What the result depends on

| It depends on | What this chapter showed |
| --- | --- |
| Whether you have cases with correct answers | The 4,000 court cases with their correct answers put a model with 0.8 billion parameters ahead of the hosted LLM with 31 billion. Without such cases there is nothing to train on, and the choice is among the systems of chapter 4 |
| How much training the task needs | 100 training steps gave 93 of 100 in chapter 0. One pass over all 4,000 court cases gave 95.4% on the split `calibration`, the second pass 97.2% |
| The question | On the outcome the trained decision model is at the baseline, after every amount of training. Here the hosted LLM is right more often |
| What else the model has to do | The trained decision model is a specialist. To a yes-or-no question and to a scale from another task it gave the same answer every time. A second task needs cases and a training of its own, or a generalist such as Strands Decider |

## Exercises

We have run both exercises. Their numbers are in the output of step 3.

**Exercise 1: the confidence of the trained decision model**

The command of step 3 also printed the fourth and the fifth table of chapter 4. Read the lines
of `trained` for `law_area`. How far can its confidence be believed, and how many court cases
could it decide alone above a confidence of 0.95?

<details>
<summary>What we measured</summary>

```text
  law_area                                      confidence    right     gap     Brier
  always the same answer                        44.9%         44.9%     0.0     0.247
  way 1, hosted LLM, as stated                  99.5%         95.2%     4.3     0.046
  way 3, decision model, as it is               92.8%         93.8%     1.4     0.053
  way 3, decision model, with temperature 1.19  90.4%         93.8%     3.4     0.055
  trained, as it is                             99.4%         97.8%     1.7     0.019
  trained, with temperature 2.48                98.1%         97.8%     0.9     0.017

  law_area            way 1, hosted LLM             way 3, decision model         trained
  above 0.50          100% decided, 95% right       99% decided, 94% right        100% decided, 98% right
  above 0.80          100% decided, 95% right       86% decided, 96% right        97% decided, 99% right
  above 0.90          100% decided, 95% right       70% decided, 98% right        95% decided, 99% right
  above 0.95          95% decided, 96% right        47% decided, 99% right        92% decided, 100% right
  above 0.99          95% decided, 96% right        9% decided, 100% right        84% decided, 100% right
```

As it is, the trained decision model states 99.4% on average and is right in 97.8%. The gap is
1.7 points, without a temperature. With the temperature that the script fits on the split
`calibration`, 2.48, the gap is 0.9 points.

The fifth table uses that temperature, for the trained decision model as for way 3. Above a
confidence of 0.95 the trained decision model decides 92% of the court cases alone, and the
table rounds the share of right answers among them to 100%. Strands Decider decides 47% of the
court cases above that confidence.

</details>

**Exercise 2: the probabilities behind "dismissed"**

The trained decision model answers `nein` for every court case. Is its probability for `nein`
the same every time? Read the lines of `trained` for `approved` in the fourth and the fifth
table.

<details>
<summary>What we measured</summary>

```text
  approved                                      confidence    right     gap     Brier
  always the same answer                        72.8%         72.8%     0.0     0.198
  way 1, hosted LLM, as stated                  44.4%         74.4%     34.9    0.401
  way 3, decision model, as it is               87.0%         73.6%     13.9    0.212
  way 3, decision model, with temperature 2.25  71.6%         73.6%     2.6     0.193
  trained, as it is                             66.8%         72.8%     6.8     0.195
  trained, with temperature 0.73                72.0%         72.8%     1.6     0.190

  approved            way 1, hosted LLM             way 3, decision model         trained
  above 0.50          58% decided, 78% right        100% decided, 74% right       100% decided, 73% right
  above 0.80          41% decided, 81% right        11% decided, 81% right        16% decided, 85% right
  above 0.90          18% decided, 84% right        1% decided, 100% right        none decided
  above 0.95          11% decided, 83% right        none decided                  none decided
  above 0.99          11% decided, 84% right        none decided                  none decided
```

The probability is not the same every time. With its temperature of 0.73, the trained decision
model is above a confidence of 0.80 in 16% of the court cases, and 85% of those answers are
right. Over all court cases 72.8% are right.

So the probability holds some information about the outcome, although the answer never changes.
It is not enough for a single answer `ja`.

</details>

## If something goes wrong

| Step | Symptom | Cause | What to do |
| --- | --- | --- | --- |
| 1 | The Job still has the status Scheduling after ten minutes | No machine of the flavor is free | `hf jobs cancel JOB_ID`, then start the Job again. The box in [step 2 of chapter 0](00-teaser.md#2-start-the-two-jobs) names `l4x1` as the other flavor. We have not run this script on an L4. The six Jobs that chose the settings trained there, at 1.86 seconds per training step where the A10G took 1.56 |
| 1 | The Job ends within its first seconds | One possible cause is an access token without write access. The script creates the model repo before it loads anything | Give the access token write access to your own repos |
| 2 | The log has hundreds of lines of downloads, progress bars and warnings, among them one about `causal_conv1d` | All of them are normal | Read the end of the log |
| 2 | The last line starts with `done, with errors:` | The training or an upload has failed | Read the lines above the last one. Start the Job again |
| 2 | The log ends without `done` | The Job has failed or has reached its time limit | `hf jobs ps -a` shows its status. Start the Job again |
| 3 | The tables have no column `trained` | Your answers repo has no config `trained` | Near the end of the log of step 2, look for the two lines `pushed ... rows to` with the name of your answers repo |
| 3 | The tables have no column for way 1 or for way 3 | Your answers repo has no config `hosted` or `strands` | Steps 1 and 2 of chapter 4 create them |

## Tested

| Step | Status | Date |
| --- | --- | --- |
| The Job of step 1, on `a10g-small` | Run once by Václav. The outputs of steps 2 and 5 are that run. Its answers went to another repo than the command of step 1 names, `vaclavpechtor/swiss-german-decisions-answers-chapter5`, and were copied to the published answers repo on 3 December | 2 Dec 2026 |
| The wait of that Job in the status Scheduling | About 8 minutes, read from the times of the Job and of its log, and not from the record of Hugging Face | 2 Dec 2026 |
| The same script on `a10g-large` | Not run. A trial waited over 20 minutes for that flavor and was cancelled | 2 Dec 2026 |
| The same script on `l4x1` | Not run. `scripts/explore_chapter5.py` trained with the same settings on an L4 | 26 Nov 2026 |
| `scripts/train_and_publish.py` after its two changes of 3 December: the import in the card, and the word "messages" in one line of the log | Run on the test machine without a GPU, with a model of 0.5 billion parameters, 16 training court cases and 6 court cases per split. Not run as a Job | 3 Dec 2026 |
| `hf jobs ps -a` and `hf jobs logs JOB_ID` for this Job | Not run. We read the log through the API of the Hub | 3 Dec 2026 |
| The command of step 3 | Run on the test machine on the published answers repo. The outputs of steps 3 and 4 and of the exercises are that run | 3 Dec 2026 |
| The model repo of step 6 | Read through the API of the Hub and on its page: the files, the tags, the model tree with 91 adapters, the note on Inference Providers and the button "Use this model" | 3 Dec 2026 |
| The code of the section "How to use it" | `scripts/probe_published_model.py` ran the same calls in two Jobs, on `a10g-small` and on `cpu-upgrade`. 100 of 100 decisions were the same as in the training Job. A court case took 0.12 seconds with the GPU and 4.9 seconds without. The card of our own model was written on 2 December and still has an import line that fails without a GPU. The script writes the corrected lines since 3 December | 3 Dec 2026 |
| The code behind "Use this model" | Not run | |
| `--private` in the command of step 1 | Not run | |
| The two searches of the Hub in steps 1 and 6 | Opened. Each lists the model of our run | 3 Dec 2026 |
| An access token without write access in step 1 | Not run. What the script prints in that case is not known | |
| The page of `vllm-sr/d3-lite` | Read through the API of the Hub: 853 million parameters, base model `Qwen/Qwen3.5-0.8B` | 3 Dec 2026 |
| The links to the pricing page for Jobs, to the page on model cards and to the guide of Unsloth | The page on model cards and the guide of Unsloth were opened. The pricing page is the link of chapter 0 and was not opened again | 3 Dec 2026 |
