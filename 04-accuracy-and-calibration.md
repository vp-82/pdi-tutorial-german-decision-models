# Chapter 4: Accuracy and calibration

> [!NOTE]
> **At the end of this chapter**
> - You have let three systems decide the same 1,000 court cases: the hosted LLM, a chat model
>   used through the `decision` pipeline, and Strands Decider, a decision model.
> - You have scored their answers against a baseline, against each other and for their
>   confidence.
> - You can explain why 73.6% right on the outcome is not a result.
> - You can say what a temperature changes and what it leaves as it is.
> - You can read the table of nine models and say at which size the accuracy on the area of law
>   starts to fall.

## What this is about

Chapter 0 compared three systems on 100 court cases and called the result level. Chapter 3
showed on seven cases what each of three ways returns. Neither chapter can say how often a
system is right, or how far its confidence can be believed.

This chapter measures the accuracy and the calibration of the three ways of chapter 3, on the
1,000 court cases of the split `test` of your dataset. It then compares six smaller decision
models on the same court cases.

| Way | System | A decision model? |
| --- | --- | --- |
| 1 | The hosted LLM, Gemma 4 31B, with a JSON schema | No |
| 2 | The plain model, Gemma 4 E4B, used through the `decision` pipeline | No. It is a chat model without any training for decisions |
| 3 | Strands Decider v2 E4B | Yes |

The small decision model of chapter 0 is not among them, because it was gone when its Job ended.
Chapter 5 will measure a trained model on the same 1,000 court cases.

Accuracy is how often a system is right. Calibration is how far its confidence can be believed,
and it is the less familiar of the two. Ways 2 and 3 return a probability with every answer, and
chapter 3 showed that a probability can mislead: the plain model gave 1.00 to a wrong answer. A
probability helps only when it can be believed. Then the sure court cases can be decided
automatically, and a person looks at the rest.

| Concept | What it is | Step |
| --- | --- | --- |
| Accuracy | The share of the court cases that a system answers correctly | 4 |
| Baseline | The accuracy of "always the same answer", the most frequent one. It needs no model, so a system has to be above it | 4 |
| Margin | 1,000 court cases are a sample. The margin is the interval around an accuracy that says how far it could move with other court cases | 4 |
| Confidence | The probability that a system gives to the answer it chose. For way 1 it is the number that the hosted LLM writes next to its answer | 6 |
| Calibration | How well the confidence matches the share of right answers. A system is calibrated when its answers with a confidence of 90% are right nine times out of ten | 6 |
| Temperature | One number that makes every confidence of a system lower or higher. It is fitted on the split `calibration` and changes no answer | 7 |
| Threshold | The confidence above which a system decides alone. Below it a person looks at the court case | 8 |

Chapter 1 met calibration and temperature as words on the card of Strands Decider, in [step
2](01-explore-the-hub.md#2-read-a-model-card). This chapter measures them.

| What is measured | |
| --- | --- |
| The court cases | The 1,000 court cases of the split `test`, from the years 2018 to 2022. Each has two questions: the area of law and the outcome. All three ways answer them |
| One cut for all | Every state is cut at 25,000 characters. A few court cases are too long for a GPU with 24 GB, and a comparison is only fair when all ways read the same text. The cut touches 16 of the 1,000 court cases |
| The split `calibration` | Its 500 court cases, from 2016 and 2017, have one purpose: step 7 fits a temperature on them. A temperature rescales the probabilities of all allowed answers. Ways 2 and 3 return those, so they answer these 500 court cases as well. Way 1 writes one number, so it does not |

## The case

Every decision becomes one row. One court case with its two questions gives two rows per way.

| Column | Content |
| --- | --- |
| `id`, `question` | The court case and the question |
| `gold`, `answer` | The correct answer and the answer of the system |
| `confidence` | The probability that the system gave to its answer. For way 1 the confidence that it wrote |
| `probabilities` | The probability of every allowed answer, as JSON. For way 1 only its one answer |
| `problem` | Empty, or the reason why there is no usable answer |
| `seconds`, `state_chars`, `cut` | The time for the court case, its length, and whether it was cut |

The rows go to a dataset repo on the Hub, the answers repo. The machine of a Job is gone when
the Job ends, so its results have to leave it. A dataset repo also gives you the viewer, and the
later steps read the answers from there.

## What runs when

| Step | You, on your computer | The Job: ways 2 and 3 | The hosted LLM: way 1 |
| --- | --- | --- | --- |
| 1 | start the Job | decide 1,500 court cases each: the 1,000 of `test` and the 500 of `calibration`. The Job ran for 31 minutes | |
| 2 | send the 1,000 court cases of `test`, in a second terminal | still runs | answers 1,000 requests |
| 3 to 8 | score the answers and read the five tables | is finished | |
| 9 to 11 | read the cost, compare six smaller decision models, open the notebook | | |

## The map

```mermaid
flowchart LR
    D[("YOUR_NAME/swiss-german-decisions<br/>splits calibration and test")]
    D -->|"1,500 court cases"| J["Job: evaluate_gpu.py<br/>step 1"]
    D -->|"1,000 court cases"| H["evaluate_hosted.py<br/>step 2"]
    H -->|"1,000 requests"| L["hosted LLM<br/>Gemma 4 31B"]
    J -->|"configs pipeline and strands"| A[("YOUR_NAME/swiss-german-decisions-answers<br/>answers repo on the Hub")]
    H -->|"config hosted"| A
    A -->|"three ways"| S["score.py<br/>steps 3 to 8"]
    A -->|"three ways"| N["04_accuracy_and_calibration.py<br/>notebook, step 11"]
    P[("vaclavpechtor/swiss-german-decisions-answers<br/>published answers of nine models")] -->|"nine models"| C["compare_models.py<br/>step 10"]
```

## Before you start

| | |
| --- | --- |
| **You need** | Your dataset of [chapter 2](02-publish-the-dataset.md), and the setup and the credits of [chapter 0](00-teaser.md) |
| **Cost** | About 2 dollars |
| **Waits** | The Job of step 1 ran for 31 minutes. Step 2 sends 1,000 requests in that time, which is about 15 minutes at the 0.88 seconds per request of the first walkthrough |
| **Downloads** | None on your computer |
| **Scripts** | [`scripts/evaluate_gpu.py`](scripts/evaluate_gpu.py) runs on the rented GPU, and so does [`scripts/evaluate_candidates.py`](scripts/evaluate_candidates.py) if you run the six smaller decision models yourself. [`scripts/evaluate_hosted.py`](scripts/evaluate_hosted.py), [`scripts/score.py`](scripts/score.py), [`scripts/compare_models.py`](scripts/compare_models.py) and the notebook [`notebooks/04_accuracy_and_calibration.py`](notebooks/04_accuracy_and_calibration.py) run on your computer |
| **Hugging Face service** | Jobs, Inference Providers, a dataset repo for results |
| **Decision-model essential** | Accuracy against a baseline, calibration, temperature, size against accuracy |

Run every command from the root of this repository.

## 1. Start the Job for ways 2 and 3

> [!NOTE]
> **In this step**
> - **Goal:** ways 2 and 3 have answered the 1,000 court cases of the split `test` and the 500
>   of the split `calibration`, and their answers are in a repo on the Hub.
> - **You do:** start one Job and leave the terminal open.
> - **Wait:** in our run on `a10g-large` the Job started after 9 seconds and ran for 31 minutes.

**Commands**

The Job runs [`scripts/evaluate_gpu.py`](scripts/evaluate_gpu.py) on the rented GPU:

```bash
hf jobs uv run --flavor a10g-large --timeout 90m --secrets HF_TOKEN \
    scripts/evaluate_gpu.py --repo YOUR_NAME/swiss-german-decisions \
    --answers YOUR_NAME/swiss-german-decisions-answers
```

**While you wait**

The command prints the id of the Job and a link to its page, as in chapter 3. The list of your
Jobs is at [huggingface.co/settings/jobs](https://huggingface.co/settings/jobs). Do step 2 in a
second terminal. Then read step 9, which needs no output of yours.

**In the output**

The end of the log, shortened. This block is from the first walkthrough, which ran on an L4.
Between these lines the log also shows the progress bars of the upload and a warning of
Transformers about `past_key_values`.

```text
strands, test: 1,000 court cases
    100 of 1,000 cases, 0.37 seconds per case
    200 of 1,000 cases, 0.38 seconds per case
    ...
    900 of 1,000 cases, 0.38 seconds per case
    1,000 of 1,000 cases, 0.39 seconds per case
    pushed 2,000 rows to vaclavpechtor/swiss-german-decisions-answers, config strands, split test

summary: {"way": "strands", "model": "StrandsAgents/strands-decider-E4B-gemma4-v2-2611", "load_seconds": 97, "gpu": "NVIDIA L4", "gpu_memory_peak_gb": 16.8}

done
```

- **Must appear:** near the start a line that begins with `answers go to` and names your answers
  repo, four lines that start with `pushed`, one line `summary:` for each way, and the last line
  `done`.
- **May differ:** the summary line names the GPU of your Job, `NVIDIA A10G`. The seconds per
  case were 0.83 and 0.39 on the L4 and 0.85 and 0.38 on the A10G.
- **Stop if:** the Job ends within its first seconds. One possible cause is an access token
  without write access. The script creates the answers repo before it loads a model, so that
  this error comes early. Stop also if the last line starts with `done, with errors in:`. Then a
  way has ended with an error, and the lines above say which.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → the last line of the log is `done`.
> - [ ] Your answers repo on the Hub → the viewer → the configs `pipeline` and `strands`, each
>   with the splits `calibration` and `test`.
> - [ ] Your answers repo → the config `strands`, the split `test` → 2,000 rows.
> - [ ] The terminal → the line `summary:` of each way → the value of `gpu_memory_peak_gb`.

**What it means**

The Job cost about 80 cents on the A10G. In the first walkthrough, on an L4, it took 33 minutes.
With the cut at 25,000 characters Strands Decider used at most 16.8 GB of GPU memory on both
GPUs. The Jobs of this chapter run on `a10g-large`, as in chapter 3.

The answers repo is public unless you add `--private`. It holds the ids of the court cases, the
answers and the probabilities, and no texts.

Its address is the one in the line `answers go to` and has the form
`https://huggingface.co/datasets/YOUR_NAME/swiss-german-decisions-answers`. The [search of the
Hub for the name](https://huggingface.co/datasets?search=swiss-german-decisions-answers) lists
every public answers repo of that name, yours among them.

<details>
<summary>Run a trial with 20 court cases first</summary>

A Job that fails after half an hour costs time. With `--limit 20` the same Job takes only the
first 20 court cases of each split, so you see within a few minutes whether the answers arrive
in your repo. The Job of this step then replaces the answers of the trial.

```bash
hf jobs uv run --flavor a10g-large --timeout 20m --secrets HF_TOKEN \
    scripts/evaluate_gpu.py --repo YOUR_NAME/swiss-german-decisions \
    --answers YOUR_NAME/swiss-german-decisions-answers --limit 20
```

The last line of the log is `done`, as in the full run. The trial costs about 10 cents. In the
first walkthrough it ran on an L4 in under 5 minutes. It has not run on `a10g-large`.

</details>

## 2. Send the 1,000 court cases to the hosted LLM

> [!NOTE]
> **In this step**
> - **Goal:** way 1 has answered the same 1,000 court cases of the split `test`, and its answers
>   are in your answers repo.
> - **You do:** run one script in a second terminal, while the Job of step 1 runs.
> - **Wait:** about 15 minutes.

**Commands**

[`scripts/evaluate_hosted.py`](scripts/evaluate_hosted.py) runs on your computer and sends each
court case to the hosted LLM:

```bash
uv run scripts/evaluate_hosted.py --repo YOUR_NAME/swiss-german-decisions \
    --answers YOUR_NAME/swiss-german-decisions-answers
```

**In the output**

- **Must appear:** at the start the line `1,000 court cases, 0 already answered, 1,000 to send`,
  near the end a line that starts with `1,000 replies`, and after it a line with
  `pushed 2,000 rows`.
- **May differ:** the number of decisions without a usable answer. In the first walkthrough it
  was 0 of 2,000, because the script sends a schema.
- **Stop if:** the output holds a line that starts with `The run stopped:`. Run the same command
  again. The script keeps every reply and goes on where it stopped.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → the line that starts with `1,000 replies` → the number of tokens in.
>   Ours: 1.42 million.
> - [ ] The terminal → the line that ends with `decisions have no usable answer` → your number.
> - [ ] Your answers repo → the viewer → the config `hosted`, with the split `test` and 2,000
>   rows.
> - [ ] [router.huggingface.co/v1/models](https://router.huggingface.co/v1/models) →
>   `google/gemma-4-31B-it` → the providers and their prices per million input tokens.

**What it means**

The hosted LLM is paid per token. A court case costs about 1,400 tokens of input and 40 of
output. In the first walkthrough the 1,000 court cases took 1.42 million tokens of input and
38,000 of output.

The price per token depends on the provider. On 25 November 2026 the router of Inference
Providers listed nine providers for Gemma 4 31B, at 0.10 to 0.75 dollars per million input
tokens. For 1,000 court cases that is between 15 cents and about 1 dollar.

Way 1 answers only the split `test`. The split `calibration` serves to fit a temperature, and
way 1 returns nothing that a temperature could rescale.

<details>
<summary>How do I choose a provider, and do all of them support a schema?</summary>

The list at [router.huggingface.co/v1/models](https://router.huggingface.co/v1/models) shows for
every model which providers serve it, at which price, and whether they support structured
output. On 25 November 2026 one of the nine providers of Gemma 4 31B did not. With `--provider`
you pick one by name. Without it, Hugging Face picks the first one that is available, in the
order of your settings.

</details>

<details>
<summary>Send 100 court cases first, to see the cost</summary>

With `--limit 100` the script sends only the first 100 court cases. Their number of tokens and
the price per token of your provider tell you what 1,000 court cases will cost.

```bash
uv run scripts/evaluate_hosted.py --repo YOUR_NAME/swiss-german-decisions --limit 100
```

The last lines before the script saves its file, from the first walkthrough:

```text
100 replies, 137,846 tokens in, 3,789 tokens out
0 of 200 decisions have no usable answer
```

The command of this step then goes on where the 100 court cases stopped. Its first line is
`1,000 court cases, 100 already answered, 900 to send`.

</details>

<details>
<summary>What if the Job and the script upload at the same moment?</summary>

The Job and the script write to the same answers repo, each to a config of its own. If both
upload at the same moment, the function `push_to_hub` of the library `datasets` reads the card
of the repo again and repeats its commit. We have read that in the code of `datasets` 5.2.0 and
have not seen it happen.

If the script ends with an error after the line that starts with `1,000 replies`, run the same
command again. It sends no request, because every reply is kept, and it uploads again.

</details>

## 3. Score the answers

> [!NOTE]
> **In this step**
> - **Goal:** `scripts/score.py` has printed five tables for your three ways.
> - **You do:** run one script. Steps 4 to 8 read its tables one after the other.

**Commands**

[`scripts/score.py`](scripts/score.py) runs on your computer. It reads the answers of the three
ways from your answers repo and runs no model:

```bash
uv run scripts/score.py --answers YOUR_NAME/swiss-german-decisions-answers
```

**In the output**

The first lines of the five tables:

```text
Accuracy on the test split, 1,000 court cases. In brackets the 95% interval.
What the ways answer on the test split, next to the correct answers.
Case by case: is one way right where the other is wrong?
Calibration on the test split. The gap is the expected calibration error, in percentage points.
Decide automatically above a confidence: the share of cases decided, and how many of those are right.
```

- **Must appear:** these five lines.
- **May differ:** the numbers. For ways 2 and 3 they can differ from ours in the last digit,
  because our tables come from an L4. For way 1 they can differ by a few court cases, because a
  hosted LLM can answer differently from one day to the next and from one provider to the next.
- **Stop if:** the first table shows fewer than three ways. Then the answers repo lacks a
  config. Go back to the step that writes it.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → five tables with the first lines above.
> - [ ] The terminal → the first table → three columns after `always the same answer`, each with
>   1,000 court cases answered.

**What it means**

The tables in steps 4 to 8 are from the first walkthrough, where ways 2 and 3 ran on an L4. The
text quotes those numbers.

<details>
<summary>How much do the numbers differ between an L4 and an A10G?</summary>

We ran the Job of step 1 on both GPUs:

| 1,000 court cases of the split `test` | Right on the L4 | Right on the A10G | Answers that differ |
| --- | --- | --- | --- |
| The plain model, area of law | 926 | 927 | 1 |
| The plain model, outcome | 733 | 735 | 2 |
| Strands Decider, area of law | 938 | 939 | 3 |
| Strands Decider, outcome | 736 | 737 | 1 |

The models, the court cases and the cut are the same, and nothing in a readout is left to
chance. But the two GPUs do not compute in exactly the same way in the last digits. 97 of 100
probabilities move by less than 0.01, a few by up to 0.09. All seven answers that differ were
close: on both GPUs the model gave its answer a probability below 0.6.

In the tables of `score.py` about half of the lines for ways 2 and 3 change in the last digit.
92.6% becomes 92.7%, and one temperature moves from 2.25 to 2.36. No conclusion of this chapter
changes.

</details>

## 4. Accuracy against the baseline

> [!NOTE]
> **In this step**
> - **Goal:** you can read a score against its baseline and its margin.
> - **You do:** read the first two tables of step 3.

**In the output**

```text
Accuracy on the test split, 1,000 court cases. In brackets the 95% interval.

                      always the same answer        way 1, hosted LLM             way 2, plain model            way 3, decision model
  court cases answered                              1,000                         1,000                         1,000
  law_area            44.9% (social_law)            95.2% (93.7% to 96.4%)        92.6% (90.8% to 94.1%)        93.8% (92.1% to 95.1%)
  approved            72.8% (nein)                  74.4% (71.6% to 77.0%)        73.3% (70.5% to 75.9%)        73.6% (70.8% to 76.2%)
  no usable answer                                  0 of 2,000                    0 of 2,000                    0 of 2,000

What the ways answer on the test split, next to the correct answers.

  law_area            correct                       way 1, hosted LLM             way 2, plain model            way 3, decision model
  social_law          449                           440                           440                           436
  public_law          323                           313                           334                           316
  civil_law           132                           131                           118                           131
  penal_law           96                            116                           108                           117

  approved            correct                       way 1, hosted LLM             way 2, plain model            way 3, decision model
  nein                728                           972                           991                           970
  ja                  272                           28                            9                             30
```

> [!IMPORTANT]
> **Check yourself**
> - [ ] Your first table → the line `approved` → for each way: does the interval in brackets
>   contain the baseline of 72.8%?
> - [ ] Your first table → the line `law_area` → for each way: how far is the interval above the
>   baseline of 44.9%?
> - [ ] Your second table → the line `ja` → how often does each way answer that the appeal was
>   approved? Ours: 28, 9 and 30 times, where 272 would be correct.

**What it means**

> [!TIP]
> **Essential**
>
> An accuracy needs a baseline and a margin. The baseline is the accuracy of "always the same
> answer", which needs no model. The margin is the interval around an accuracy. A system has
> shown something only when its whole interval lies above the baseline.

73.6% right on the outcome sounds like a result. But 72.8% of the appeals in the split `test`
were dismissed, so the answer "always dismissed" scores 72.8% without reading a word. Every
score has to be read against the column `always the same answer`.

1,000 court cases are a sample, and another 1,000 would give a slightly different score. The
interval in brackets, a [Wilson score
interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval), says how
different: for 73.6% it runs from 70.8% to 76.2%. The baseline of 72.8% lies inside it. On the
outcome, none of the three ways has shown that it is better than the baseline. On the area of
law all three are far above their baseline of 44.9%.

The second table explains the outcome. Of 1,000 appeals, 272 were approved. All three ways
answer "dismissed" in at least 97% of the court cases. They reach the baseline because they
answer like the baseline.

## 5. One way against another

> [!NOTE]
> **In this step**
> - **Goal:** you can say whether one way is better than another on the same court cases.
> - **You do:** read the third table of step 3.

**In the output**

```text
Case by case: is one way right where the other is wrong?
The last number says how likely such a split is if both ways are equally good.

  law_area
  way 1, hosted LLM and way 2, plain model: both right 920, only the first 32, only the second 6, neither 42, likelihood 0.00
  way 1, hosted LLM and way 3, decision model: both right 931, only the first 21, only the second 7, neither 41, likelihood 0.01
  way 2, plain model and way 3, decision model: both right 909, only the first 17, only the second 29, neither 45, likelihood 0.10

  approved
  way 1, hosted LLM and way 2, plain model: both right 728, only the first 16, only the second 5, neither 251, likelihood 0.03
  way 1, hosted LLM and way 3, decision model: both right 726, only the first 18, only the second 10, neither 246, likelihood 0.18
  way 2, plain model and way 3, decision model: both right 724, only the first 9, only the second 12, neither 255, likelihood 0.66
```

> [!IMPORTANT]
> **Check yourself**
> - [ ] Your third table → `law_area` → way 2 and way 3 → the counts after `only the first` and
>   `only the second`. Ours: 17 and 29.
> - [ ] The same line → the likelihood at its end. Ours: 0.10.
> - [ ] Your third table → `law_area` → way 1 and way 3 → the same two counts. Ours: 21 and 7.

**What it means**

92.6% against 93.8% on the area of law: is Strands Decider better than the plain model? Their
intervals overlap, so the two scores alone do not say. The third table looks at each court case.
Where both ways are right or both are wrong, the table shows no difference.

The court cases where only one way is right count: 17 for the plain model, 29 for Strands
Decider. If the two ways were equally good, a split at least this uneven would happen in about
one of ten trials. That is too often to call a difference. The script computes this likelihood
with a sign test, the exact form of [McNemar's
test](https://en.wikipedia.org/wiki/McNemar%27s_test).

For the hosted LLM the table shows a difference. Against the plain model it is the only one that
is right in 32 court cases, the plain model in 6. Against Strands Decider the counts are 21 and
7. Such a split is very unlikely between two ways that are equally good. On the area of law the
hosted LLM is better, by about 1.5 to 2.5 points.

## 6. The confidence as delivered

> [!NOTE]
> **In this step**
> - **Goal:** you know how far the confidence of each way is from the share of its right
>   answers.
> - **You do:** read the rows `as it is` and `as stated` in the fourth table of step 3.

**In the output**

```text
Calibration on the test split. The gap is the expected calibration error, in percentage points.

  law_area                                      confidence    right     gap     Brier
  always the same answer                        44.9%         44.9%     0.0     0.247
  way 1, hosted LLM, as stated                  99.5%         95.2%     4.3     0.046
  way 2, plain model, as it is                  98.6%         92.6%     6.0     0.063
  way 2, plain model, with temperature 3.32     91.2%         92.6%     4.4     0.052
  way 3, decision model, as it is               92.8%         93.8%     1.4     0.053
  way 3, decision model, with temperature 1.19  90.4%         93.8%     3.4     0.055

  approved                                      confidence    right     gap     Brier
  always the same answer                        72.8%         72.8%     0.0     0.198
  way 1, hosted LLM, as stated                  44.4%         74.4%     34.9    0.401
  way 2, plain model, as it is                  99.7%         73.3%     26.5    0.264
  way 2, plain model, with temperature 13.01    70.7%         73.3%     2.7     0.197
  way 3, decision model, as it is               87.0%         73.6%     13.9    0.212
  way 3, decision model, with temperature 2.25  71.6%         73.6%     2.6     0.193
```

> [!IMPORTANT]
> **Check yourself**
> - [ ] Your fourth table → `approved` → the gap of each way in the rows `as stated` and
>   `as it is`. Ours: 34.9, 26.5 and 13.9.
> - [ ] Your fourth table → `law_area` → the same three gaps. Ours: 4.3, 6.0 and 1.4.

**What it means**

> [!TIP]
> **Essential**
>
> A system is calibrated when its confidence matches the share of its right answers. Of all
> answers that it gives with a confidence of 90%, nine of ten are right. Calibration is a second
> property next to accuracy: a system can be right often and badly calibrated.

The gap measures how far a system is from that. The script sorts the answers into ten bins by
their confidence. In each bin it takes the distance between the mean confidence and the share of
right answers. The gap is the mean of these distances, weighted by the number of answers in each
bin, in percentage points. It can therefore be larger than the distance between the two columns
before it.

The paper [On Calibration of Modern Neural Networks](https://huggingface.co/papers/1706.04599)
describes this measure under the name expected calibration error, which the table also uses.
Step 7 reads the column `Brier`.

| Way | What the table shows | What follows |
| --- | --- | --- |
| 2, the plain model | On the outcome its mean confidence is 99.7%, and it is right in 73.3% of the court cases. The gap is 26.5 points | The plain model is sure of everything |
| 3, Strands Decider | 87.0% against 73.6% on the outcome. On the area of law 92.8% against 93.8%, a gap of 1.4 points | Its confidence is closer. That is the calibration that its training aimed at, and on the area of law it holds for German court cases |
| 1, the hosted LLM | On the outcome its mean confidence is 44.4%. In 424 of the 1,000 court cases it wrote 0.0 next to "dismissed", as in chapter 3. On the area of law it wrote 1.00 in 952 court cases. Where it wrote 0.90, it was right in 70% of the court cases | Its written confidence cannot be used as a number |

As a rough ranking the written confidence still says something. Where the hosted LLM wrote 0.8
or more on the outcome, 81% of its answers were right. Where it wrote 0.0 or 0.5, about 70% were
right.

## 7. The confidence with a temperature

> [!NOTE]
> **In this step**
> - **Goal:** you can say what a temperature changes in a confidence and what it leaves as it
>   is.
> - **You do:** read the rows `with temperature` in the fourth table, which stands in step 6.

**Starting point**

The fourth table of step 3. This step runs no command.

> [!IMPORTANT]
> **Check yourself**
> - [ ] Your fourth table → `approved` → way 2 → the temperature, and the gap before and after.
>   Ours: 13.01, and 26.5 before, 2.7 after.
> - [ ] Your fourth table → `law_area` → way 3 → the gap before and after. Ours: 1.4 before, 3.4
>   after.
> - [ ] Your fourth table → `approved` → the column `Brier` of ways 2 and 3 with their
>   temperature, next to `always the same answer`.

**What it means**

> [!TIP]
> **Essential**
>
> A temperature is one number that rescales the probabilities of a system. Above 1 it makes the
> system less sure, below 1 more sure. It never changes an answer, only the confidence.

The script tries many values on the split `calibration` and keeps the one where the
probabilities fit the correct answers best. The method is called [temperature
scaling](https://scikit-learn.org/stable/modules/calibration.html#temperature-scaling).

| A temperature | In our tables |
| --- | --- |
| repairs overconfidence | For the plain model on the outcome the temperature is 13.01. The mean confidence drops from 99.7% to 70.7%, and the gap from 26.5 to 2.7 points |
| adds no knowledge | The [Brier score](https://scikit-learn.org/stable/modules/model_evaluation.html#brier-score-loss) is the mean squared distance between a confidence and what happened: 1 for a right answer, 0 for a wrong one. It punishes confident mistakes, and a lower score is better. After the temperature, both ways score about 0.195 on the outcome. "Always dismissed, with 72.8% confidence" scores 0.198. The repaired confidence says that the way knows no more than the baseline |
| can make a confidence worse | For Strands Decider on the area of law, the gap grows from 1.4 to 3.4 points |

<details>
<summary>Why does the temperature make Strands Decider worse on the area of law?</summary>

The splits follow time, as chapter 2 explains: `calibration` holds court cases from 2016 and
2017, `test` from 2018 to 2022. A system is used in practice in the same way, on cases that are
newer than those it was tuned on.

Both ways are right less often on the older court cases: 89.5% on the area of law, against about
93% in the split `test`. A temperature that was fitted on the harder court cases is a little too
high for the easier ones.

</details>

<details>
<summary>How does the script find the temperature?</summary>

The script tries 132 values between 0.25 and about 150 and keeps the best one. That is slower
than a solver and easier to follow. If the best value lies at an edge of this range, the script
says so.

</details>

## 8. Decide automatically above a confidence

> [!NOTE]
> **In this step**
> - **Goal:** you know which share of the court cases each way could decide alone, and how many
>   of those it gets right.
> - **You do:** read the fifth table of step 3.

**In the output**

```text
Decide automatically above a confidence: the share of cases decided, and how many of those are right.
Ways 2 and 3 with their temperature, where a calibration split was answered.

  law_area            way 1, hosted LLM             way 2, plain model            way 3, decision model
  above 0.50          100% decided, 95% right       100% decided, 93% right       99% decided, 94% right
  above 0.80          100% decided, 95% right       88% decided, 97% right        86% decided, 96% right
  above 0.90          100% decided, 95% right       79% decided, 99% right        70% decided, 98% right
  above 0.95          95% decided, 96% right        47% decided, 99% right        47% decided, 99% right
  above 0.99          95% decided, 96% right        1% decided, 100% right        9% decided, 100% right

  approved            way 1, hosted LLM             way 2, plain model            way 3, decision model
  above 0.50          58% decided, 78% right        100% decided, 73% right       100% decided, 74% right
  above 0.80          41% decided, 81% right        none decided                  11% decided, 81% right
  above 0.90          18% decided, 84% right        none decided                  1% decided, 100% right
  above 0.95          11% decided, 83% right        none decided                  none decided
  above 0.99          11% decided, 84% right        none decided                  none decided
```

> [!IMPORTANT]
> **Check yourself**
> - [ ] Your fifth table → `law_area` → the line `above 0.90` → the share decided and the share
>   right of each way. Ours: 100% and 95%, 79% and 99%, 70% and 98%.
> - [ ] Your fifth table → `approved` → the line `above 0.80` → what way 2 decides. Ours: none.

**What it means**

A calibrated confidence makes a threshold possible. Above the threshold the system decides
alone, below it a person looks at the court case.

On the area of law, above a confidence of 0.90 the plain model decides 79% of the court cases,
and 99% of those are right. Strands Decider decides 70%, with 98% right. The hosted LLM cannot
be used in this way. Its written confidence is 0.90 or more in every court case, so a threshold
separates nothing.

On the outcome there is nothing to automate. After its temperature the plain model is never
above 0.80.

## 9. Cost per 1,000 court cases and per month

> [!NOTE]
> **In this step**
> - **Goal:** you can compute what 1,000 court cases cost with each way, and what a machine
>   costs that runs all month.
> - **You do:** compute your own cost from the seconds per case of step 1 and the tokens of step
>   2.

**Starting point**

The line `seconds per case` in the log of step 1, and the number of tokens in the output of step
2. This step runs no command.

> [!IMPORTANT]
> **Check yourself**
> - [ ] Your cost for 1,000 court cases with way 3: seconds per case × 1,000 ÷ 3,600 × the price
>   per hour. Ours on an L4: 0.39 × 1,000 ÷ 3,600 × $0.80, which is about 9 cents.
> - [ ] Your cost for 1,000 court cases with way 1: the tokens in of step 2 × the price per
>   million input tokens of your provider.

**What it means**

Cost per 1,000 court cases, from the first walkthrough:

| | Cost | Basis |
| --- | --- | --- |
| Strands Decider on an L4 | about 9 cents | 0.39 seconds per court case at $0.80 per hour |
| The plain model on an L4 | about 18 cents | 0.83 seconds per court case |
| The hosted LLM | 15 cents to about 1 dollar | 1.42 million tokens, depending on the provider |

The two GPU rows are computed for an L4, the cheapest GPU that fits these models, with the times
measured on it. Your Jobs ran on an A10G so that they start without a long wait. For a cost
comparison the L4 is the right basis: a decision model in production runs all the time, so the
price of the machine counts and the wait for it does not.

Strands Decider and the plain model are the same size, and still one takes half the time. The
pipeline builds one prompt per question, so the plain model reads each court case twice. Strands
Decider reads the court case once and answers both questions from it. The more questions you ask
about one text, the larger this advantage becomes.

The GPU prices hold only while the GPU is busy, because loading a model and waiting are paid
too. And against the cheapest provider the cost of the hosted LLM is not far away.

A service that has to answer at any time, such as a support desk or an incident line, runs
around the clock. Then the machine that a model needs sets the price, and the number of cases
does not.

| Model | What it needs | Flavor | Per hour | Per month, around the clock |
| --- | --- | --- | --- | --- |
| Gemma 4 E4B, plain or as Strands Decider | 16 GB of weights, ran here on 24 GB | `l4x1` | $0.80 | $576 |
| Gemma 4 31B | 63 GB of weights, its card asks for 80 GB | `a100-large` | $2.50 | $1,800 |
| For comparison: no GPU, 8 CPU cores | | `cpu-upgrade` | $0.03 | $22 |

These are the prices of Jobs on 25 November 2026, for 720 hours. The [pricing page for
Jobs](https://huggingface.co/docs/hub/jobs-pricing) has the current ones. A permanent service
would run on [Inference Endpoints](hugging-face-in-brief.md#where-a-model-runs) or on your own
hardware, and both have their own prices. Chapter 6 will come back to running a model
permanently.

One L4 with Strands Decider answers about 9,000 court cases per hour. At the prices of the
hosted LLM above, 576 dollars pay for between half a million and four million court cases. Below
that volume the hosted LLM is cheaper than a GPU of your own that runs all month. Above it, or
when the texts may not leave your own computers, Strands Decider on a GPU of your own is the
cheaper way.

## 10. Six smaller decision models

> [!NOTE]
> **In this step**
> - **Goal:** you know at which size the accuracy on the area of law starts to fall on this
>   task.
> - **You do:** read the published answers of nine models with one command. You do not have to
>   run the six models.

**Starting point**

Strands Decider has 8 billion parameters, as many as the plain model that it is built on. Step 9
showed that the machine sets the price of a service around the clock, and the machine follows
from the size of the model. In the first walkthrough six smaller decision models answered the
same court cases, with the same cut:

| Name in the script | Model on the Hub | Parameters |
| --- | --- | --- |
| `vela-pico-150m` | `vllm-sr/vela3.1-pico-150m` | 0.15 billion |
| `vela-pico-380m` | `vllm-sr/vela3.1-pico-380m` | 0.38 billion |
| `d1-omni-600m` | `LiquidAI/d1-omni-600M` | 0.59 billion |
| `d3-lite` | `vllm-sr/d3-lite` | 0.85 billion |
| `d1-2b` | `LiquidAI/d1-2B` | 1.92 billion |
| `pplx-flash` | `perplexity-ai/pplx-decider-flash-v1.2` | 4.54 billion |

**Commands**

[`scripts/compare_models.py`](scripts/compare_models.py) runs on your computer. It reads the
answers of the first walkthrough, which are published at
[vaclavpechtor/swiss-german-decisions-answers](https://huggingface.co/datasets/vaclavpechtor/swiss-german-decisions-answers):

```bash
uv run scripts/compare_models.py --answers vaclavpechtor/swiss-german-decisions-answers
```

**In the output**

```text
Always the same answer: law_area 44.9% (social_law), approved 72.8% (nein)
A star marks a score whose 95% interval lies above that baseline. The gap is the calibration error
of the confidence as delivered, in percentage points.

  model                                     billion  cases  seconds  hardware     law_area right   gap    approved right   gap    says approved   no answer
  Vela 3.1 pico 150m                        0.15     1,000  0.10     NVIDIA L4    72.4% *          11.3   39.3%            36.5   781 of 1,000    0
  Vela 3.1 pico 380m                        0.38     1,000  0.16     NVIDIA L4    49.6% *          21.1   38.4%            32.1   768 of 1,000    0
  Liquid d1-omni-600M                       0.59     1,000  0.08     NVIDIA L4    63.5% *          18.3   67.9%            1.8    95 of 1,000     0
  vLLM-SR d3-lite                           0.85     1,000  0.28     NVIDIA L4    80.2% *          2.7    65.3%            10.3   141 of 1,000    0
  Liquid d1-2B                              1.92     1,000  0.12     NVIDIA L4    87.8% *          16.0   69.0%            12.3   112 of 1,000    0
  pplx-decider-flash v1.2                   4.54     1,000  0.50     NVIDIA L4    92.9% *          2.3    72.9%            8.2    41 of 1,000     0
  Gemma 4 E4B, plain, through the pipeline  8        1,000  0.83                  92.6% *          6.0    73.3%            26.5   9 of 1,000      0
  Strands Decider v2 E4B                    8        1,000  0.39                  93.8% *          1.4    73.6%            13.9   30 of 1,000     0
  Gemma 4 31B, hosted, writes JSON          30.7     1,000  0.88                  95.2% *          4.3    74.4%            34.9   28 of 1,000     0

  Appeals that were approved: 272 of 1,000.
  Seconds are per court case, on the hardware named. For the hosted model per request.
  Not in this table, because they are no models of chapter 4: trained. scripts/score.py reads them with --ways.
```

- **Must appear:** nine rows of models, sorted by size, and the line
  `Appeals that were approved: 272 of 1,000.`
- **May differ:** nothing. The command reads the published answers of the first walkthrough.
  The last line names the config `trained`. It holds the answers of the model that
  [chapter 5](05-train-and-publish.md) trains, and it is in the published answers since 3
  December 2026.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → the column `law_area right` → the smallest model that is above 90%.
> - [ ] The terminal → the column `says approved` → the five smallest models, next to the 272
>   appeals that were approved.
> - [ ] The terminal → the column `seconds` → `pplx-decider-flash` and Strands Decider.

**What it means**

The last three rows are the ways of steps 1 and 2, as measured in the first walkthrough. Their
rows do not record the hardware. Ways 2 and 3 ran on an L4 as well.

| In the table | What it shows |
| --- | --- |
| 4.5 billion parameters | The accuracy holds down to this size. `pplx-decider-flash` is right on the area of law in 92.9% of the court cases. That lies between the plain model and Strands Decider, which are almost twice its size. Case by case no difference shows |
| Below 2 billion parameters | The accuracy falls: 87.8% at 1.9 billion parameters and 80.2% at 0.85 billion |
| The three smallest models | Size is not the only thing. The smallest model scores more than the two next larger ones. The six models come from three publishers with different training, so the table is not one model at six sizes |
| `approved right` | On the outcome the small models are below the baseline. Where the five smallest say "approved", 23% to 33% of the appeals were in fact approved. Over all court cases it is 27%. Their answer "approved" carries no information |
| The two columns `gap` | The confidence differs from model to model. `pplx-decider-flash` and `d3-lite` are within 3 points on the area of law. The two Liquid models are too modest: `d1-2B` gives its answers a mean confidence of 71.8% and is right in 87.8% |
| `seconds` | A smaller model is not always faster. `pplx-decider-flash` takes 0.50 seconds per court case, Strands Decider 0.39 on the same L4. Its saving would have to come from a smaller machine, and nobody has tested that yet |

The task is hard on purpose. The texts are legal German and several times longer than a support
request, and no way of this chapter answered the outcome better than the baseline. A test that
every model passes would not show where the limit is.

No model in this table was trained on these court cases. The decision models in it are used as
generalists, in the words of chapter 3: ready-made, and asked a question that is typed in.

Chapter 0 gave a first indication of what a specialist changes. The small decision model of
chapter 0 has 0.8 billion parameters, and after four minutes of training on 800 of the 4,000
training court cases it had 92 or 93 of 100 court cases right. The ready-made model of that size
in the table has 80.2%. The two numbers come from different court cases, so they are an
indication and no comparison. Chapter 5 will measure a trained model on the split `test`.

<details>
<summary>How were the six models chosen?</summary>

On 25 November 2026 the Hub listed more than 1,000 models with the tag `decision-model`, from
150 million to 35 billion parameters. The six models are a selection by hand and no ranking.
They cover the sizes below Strands Decider, come from three publishers, and can be loaded from
Python on one GPU.

Two other models were looked at and left out. `fastino/GLiNER2.5-multi-Decide` has a different
interface and a library of its own. `h2oai/h2o-lightning-4b` expects a server.

</details>

<details>
<summary>What was not checked for the six models?</summary>

| Not checked | Why it matters |
| --- | --- |
| Their training data | If Swiss court decisions were part of it, a model looks better here than it is |
| Their licences, beyond the name | The cards of the two Vela models, of `d3-lite` and of `pplx-decider-flash` state Apache 2.0. The two Liquid models have a licence of their own, which sets conditions for commercial use. Read the licence before you use a model in a product |
| Other tasks and other settings | Every model ran with the code and the settings of its publisher. The two Vela models are built for short requests such as routing and safety checks. On such requests the order of the models may be another one |
| Why Vela with 380 million parameters is 23 points behind its smaller sibling on the area of law | Do not read it as a verdict on the model |
| Why `d1-omni-600M` is weaker on long court cases | It is right in 66.5% of the shorter two thirds of the court cases and in 57.5% of the longest third, which starts at about 3,600 characters. The other eight models show no clear drop. The card of the model names a context of 16,384 tokens. It also says that the text is cut to 896 tokens when a request holds images, as in its training. The court cases hold no images, but 896 tokens are roughly the length at which the longest third starts. That may be the reason. It was not verified |

The same holds for the training data of Strands Decider. Its data card and its source list name
no Swiss court data. But the list does not cover all 758 sources of version 2, so it cannot be
ruled out. The result of this chapter does not depend on it, because Strands Decider is not
ahead on accuracy. All of this was checked on 25 November 2026.

</details>

<details>
<summary>Run the six models yourself</summary>

Two Jobs with [`scripts/evaluate_candidates.py`](scripts/evaluate_candidates.py) produced the
published answers: a trial with five court cases and the full run. On an L4 they took about 40
minutes together. On the A10G of the commands below that time costs about 1 dollar. The trial
alone ran there in 3 minutes.

```bash
hf jobs uv run --flavor a10g-large --timeout 30m \
    scripts/evaluate_candidates.py --repo YOUR_NAME/swiss-german-decisions --limit 5

hf jobs uv run --flavor a10g-large --timeout 90m --secrets HF_TOKEN \
    scripts/evaluate_candidates.py --repo YOUR_NAME/swiss-german-decisions \
    --answers YOUR_NAME/swiss-german-decisions-answers
```

Each Job ends with a report, one line per model. In the first walkthrough the trial caught an
error in the call of one model before the full run. `MAKING-OF.md` has the story.

| The script does | Why |
| --- | --- |
| Every model gets its own environment | The models pin different versions of the same libraries, so the script starts each one in a process of its own with `uv run --with` |
| Every model brings its own code | Transformers does not hold the code of any of the six models. Each one comes with Python files in its repo, and these files run on the machine of the Job |
| The models run without your access token | The script itself loads the court cases and pushes the answers. It starts each model with the access token removed from its environment |

All six models come with Python code in their repo. For some of them Transformers asks for
`trust_remote_code=True`, for the others the script imports the files itself. Either way the
code can do whatever the Job can do. The code of the six repos was not reviewed for this
tutorial. It ran only inside Jobs, on a machine that is gone afterwards, and never on the test
machine.

`--add NAME=LOADER=REPO` runs one more model, if it is loaded like one of the six. The loaders
are `vela`, `automodel`, `automodel-named` and `pplx`, and `pipeline` for a chat model.

</details>

## 11. The same as a notebook

> [!NOTE]
> **In this step**
> - **Goal:** you have moved a temperature and a threshold yourself and seen what changes.
> - **You do:** open the notebook of this chapter and run all its cells.

**Starting point**

The notebook is written in marimo. If marimo is new to you, [step 6 of chapter
1](01-explore-the-hub.md#6-the-same-step-as-a-notebook) shows what it is and how to read its
yellow ▷.

**Commands**

The notebook
[`notebooks/04_accuracy_and_calibration.py`](notebooks/04_accuracy_and_calibration.py) opens in
your browser and runs on your computer:

```bash
uvx marimo edit --sandbox notebooks/04_accuracy_and_calibration.py
```

**In the output**

- **Must appear:** the notebook opens in your browser. Its cells have not run yet. They show no
  output, or the output of your last session.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The notebook → the yellow ▷ in the lower right corner, which runs all cells → the blue
>   box under the field "Answers repo" starts with `Found on the test split:`.
> - [ ] The notebook → the reliability diagram of one way → move the slider for the temperature.
> - [ ] The notebook → the slider for the threshold → the curve of court cases decided against
>   court cases right.
> - [ ] The notebook → put in the name of your answers repo.

**What it means**

The script prints tables. The notebook lets you move things for the three ways of steps 1 to 8.
It reads the answers from the Hub. It opens with the answers of the first walkthrough, so it
also works before you have run anything.

| In the notebook | |
| --- | --- |
| A [reliability diagram](https://scikit-learn.org/stable/modules/calibration.html#calibration-curves) | For every way and question, with a slider for the temperature |
| The confidence of each way | How it is spread |
| A slider for the threshold | And a curve of court cases decided against court cases right, for all three ways |

## What you have now

| Thing | Where | Content |
| --- | --- | --- |
| Your answers repo | `YOUR_NAME/swiss-german-decisions-answers` on the Hub, [found by its name](https://huggingface.co/datasets?search=swiss-german-decisions-answers) | The configs `hosted`, `pipeline` and `strands`. One row per decision, without the texts |
| The replies of the hosted LLM | `build/answers/hosted/` on your computer | Every reply as it came back |
| Your credits | | About 2 dollars less |

What the measurement says about Strands Decider:

| Compared with | Accuracy | Cost and confidence |
| --- | --- | --- |
| The plain model that it is built on | The same on both questions | Strands Decider takes half the time, and its confidence as delivered is better |
| The plain model with a temperature | The same | The plain model reaches the same gap. That needs 500 court cases with correct answers, and it only holds while new cases resemble them |
| The hosted LLM, which is about four times larger | 1.4 points behind on the area of law | Strands Decider needs a quarter of the memory and costs less per court case when the GPU is busy |
| The baseline on the outcome | No way is above it | |

## What the result depends on

| It depends on | What this chapter showed |
| --- | --- |
| The question | On the area of law every system is far above the baseline. On the outcome none is. No choice of model helps where the text does not hold the answer |
| What "as good" has to mean | The hosted LLM with 31 billion parameters is 1.4 points ahead of Strands Decider with 8 billion on the area of law, and case by case that difference holds. Whether 1.4 points matter depends on what a wrong answer costs |
| Whether you need a confidence | If the sure cases are to be decided automatically and the rest by a person, the probabilities of a decision model can be used for that. The confidence that the hosted LLM writes cannot |
| The number of cases, and where the texts may go | Below half a million to four million court cases a month, the hosted LLM is cheaper than a GPU of your own that runs all month. Above that, or when the texts may not leave your own computers, Strands Decider on a GPU of your own is cheaper |
| The size that you take ready-made | On this task ready-made decision models keep their accuracy down to 4.5 billion parameters and lose it below 2 billion. These models are generalists. Chapter 0 indicates that a specialist, trained on your own cases, moves that limit, and chapter 5 will measure it |

## Exercises

We have run the first exercise. The others are open.

**Exercise 1: the court cases that were cut**

Look at the 16 court cases that were cut. Are the ways right less often on them? The column
`cut` marks them.

<details>
<summary>What we measured</summary>

| 16 cut court cases | Area of law right | Outcome right |
| --- | --- | --- |
| The plain model | 15 | 7 |
| Strands Decider | 16 | 10 |

On the other 984 court cases both ways are right in 73.8% on the outcome. 16 court cases are too
few to say that the cut costs accuracy. The counts are from the run on the L4.

</details>

**Exercise 2: a temperature from the split `test`**

Fit the temperature on one half of the split `test` and score the other half. Does Strands
Decider on the area of law still get worse?

**Exercise 3: the order of the options**

Reverse the order of the options in the questions and run the Job again on 200 court cases. How
many answers change?

**Exercise 4: a smaller hosted LLM**

Send the court cases to a smaller model with `--model`. How many points of accuracy does the
size add?

**Exercise 5: German against English**

The dataset also holds everyday requests in German and in English, in the configs `massive_de`
and `massive_en`. Change `CONFIG` in `scripts/evaluate_gpu.py` and measure whether German costs
accuracy.

**Exercise 6: other models in the tables of `score.py`**

`scripts/score.py` prints its tables for any three models of the published answers. Pass their
names with `--ways`, for example `--ways pplx-flash,strands,pipeline`.

**Exercise 7: a cascade**

Build a cascade from the published answers: `d1-2B` decides above a confidence of 0.90, Strands
Decider takes the rest. How accurate is the pair, and how many court cases reach the larger
model?

**Exercise 8: a smaller GPU**

Run `pplx-decider-flash` alone on a GPU with 16 GB: the flavor `t4-small` and
`--only pplx-flash`. Does it fit, and how long does a court case take there?

**Exercise 9: one more model**

Pick one more model with the tag `decision-model` on the Hub and add it with `--add`. The block
"Run the six models yourself" in step 10 says when that works.

## If something goes wrong

| Step | Symptom | Cause | What to do |
| --- | --- | --- | --- |
| 1 | The Job still has the status Scheduling after ten minutes | No machine of the flavor is free | `hf jobs cancel JOB_ID`, then start the Job again with `--flavor l4x1`. The box in [step 2 of chapter 0](00-teaser.md#2-start-the-two-jobs) explains the wait |
| 1 | The Job ends within its first seconds | One possible cause is an access token without write access. The script creates the answers repo before it loads a model | Give the access token write access to your own repos |
| 1 | The log shows progress bars of the upload and a warning about `past_key_values` | Both are normal | Nothing |
| 1 | The last line starts with `done, with errors in:` | A way has ended with an error | Read the lines above the last one. Start the Job again |
| 2 | The output holds a line that starts with `The run stopped:` | A request has failed | Run the same command again. The script keeps every reply and goes on where it stopped |
| 2 | The script stops with an error 403 | Your access token may not call Inference Providers | Open [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), edit the access token and tick "Make calls to Inference Providers" |
| 2 | The script ends with an error after the line that starts with `1,000 replies` | The upload to the answers repo has failed | Run the same command again. It sends no request, because every reply is kept, and it uploads again |
| 11 | The cells of the notebook show no output, or an old one | The cells have not run in this session. By default marimo does not run them on opening, and it shows the output of your last session until they have run | Run them all with the button in the lower right corner |

## Tested

| Step | Status | Date |
| --- | --- | --- |
| `scripts/evaluate_gpu.py` as a Job, trial with `--limit 20` | Confirmed in the first walkthrough, under 5 minutes | 25 Nov 2026 |
| `scripts/evaluate_gpu.py` as a Job, full run | Confirmed in the first walkthrough, 33 minutes on an L4 | 25 Nov 2026 |
| The full run on `a10g-large` | Run once, 31 minutes. Its answers went to a repo of their own and were compared with the published ones case by case | 29 Nov 2026 |
| The trial with `--limit 20` on `a10g-large` | Not yet run on this flavor | |
| An access token without write access in step 1 | Not yet run | |
| Step 2 in a second terminal while the Job of step 1 runs | Not run as one sequence | |
| `scripts/evaluate_hosted.py --limit 100`, then the full run | Confirmed in the first walkthrough, with the provider chosen automatically | 25 Nov 2026 |
| The wait of about 15 minutes in step 2 | Computed from 0.88 seconds per request. Not measured as a whole | |
| Resuming `scripts/evaluate_hosted.py` | Confirmed in the first walkthrough: the full run went on from the 100 court cases. Stopping in the middle was only tested with a made-up client | 25 Nov 2026 |
| The Job of step 1 and the script of step 2 uploading at the same moment | Not run. Read in the code of `datasets` 5.2.0: `push_to_hub` reads the card of the repo again and repeats its commit when another commit came in between | 2 Dec 2026 |
| `scripts/evaluate_hosted.py` on all 1,000 court cases in one run, and the same command a second time | Run on the test machine with made-up replies and without `--answers`. No request was sent. The first lines were `1,000 court cases, 0 already answered, 1,000 to send` and `1,000 court cases, 1,000 already answered, 0 to send` | 2 Dec 2026 |
| The line `pushed 2,000 rows` in step 2 | Not copied from a run of step 2. The same function printed it in the Job of step 1 | |
| The order of the steps | Changed on 2 December 2026. Steps 1 and 2 were four steps before: a trial, the Job, 100 requests and the other 900. The trial and the 100 requests are now collapsed notes, with the commands and outputs of the first walkthrough | 2 Dec 2026 |
| `scripts/score.py` on the published answers | Run on the test machine. The tables in steps 4 to 8 are that run | 25 Nov 2026 |
| The formulas of the scores | Checked on the test machine against values worked out by hand | 25 Nov 2026 |
| One prompt per question in the pipeline of Transformers | Checked on the test machine with a request of three questions | 25 Nov 2026 |
| The counts of exercise 1 | Counted in the published answers of ways 2 and 3 | 29 Nov 2026 |
| `notebooks/04_accuracy_and_calibration.py` | All cells run on the test machine, also in a clean environment with `uv`. The five charts were rendered and looked at. Not opened in a browser | 25 Nov 2026 |
| The text of the notebook on running its cells, and the first check of step 11 | Changed on 2 December 2026. The file compiles, and the check quotes a string from the code of the notebook. Not opened in a browser | 2 Dec 2026 |
| `scripts/evaluate_candidates.py` as a Job, trial with `--limit 5` | Confirmed in the first walkthrough. Five models ran, `d3-lite` failed and the script was corrected | 25 Nov 2026 |
| `scripts/evaluate_candidates.py` as a Job, full run | Confirmed in the first walkthrough for all six models, with the timeout of 3 hours that the script named then. It took 35 minutes, read from the times of the uploads to the answers repo | 25 Nov 2026 |
| The trial after the correction, with the timeout of 30 minutes | Run once on `a10g-large`. All six models answered, in 3 minutes | 29 Nov 2026 |
| The full run of the six models with the timeout of 90 minutes, and on `a10g-large` | Not yet run | |
| `scripts/evaluate_candidates.py` with `--add`, `--only` and `--out` | Run on the test machine without a GPU, with a small chat model through the loader `pipeline` | 25 Nov 2026 |
| The loaders of the six models | Only run in the Jobs of the first walkthrough | 25 Nov 2026 |
| `scripts/compare_models.py` on the published answers | Run on the test machine. The output in step 10 is that run | 25 Nov 2026 |
| `scripts/compare_models.py` after its change of 3 December, which leaves out configs that are no models of chapter 4 | Run on the test machine on the published answers, before and after the config `trained` was added to them. The nine rows are the same as before the change. The last line of the output in step 10 is new and is copied from the second of these runs | 3 Dec 2026 |
| `scripts/score.py` with `--ways` | Run on the test machine for all six models | 25 Nov 2026 |
| `pplx-decider-flash` on `t4-small` | Not yet run | |
| The list of Jobs at `huggingface.co/settings/jobs` | Opened by Václav while logged in. The address works | 1 Dec 2026 |
| The published answers repo, and the search of the Hub for `swiss-german-decisions-answers` | The repo is public and holds the configs of the nine models. The search lists it | 2 Dec 2026 |
| The explanation of the gap in step 6 | Read against the function `calibration_error` in `scripts/score.py` | 2 Dec 2026 |
| The links to scikit-learn, to the paper on calibration and to the two pages of Wikipedia | Opened. Each page explains the term that links to it | 2 Dec 2026 |
