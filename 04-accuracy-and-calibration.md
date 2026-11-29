# Chapter 4: Accuracy and calibration

| | |
| --- | --- |
| **Goal** | Measure on 1,000 court cases how often each way is right, how far its confidence can be trusted, and how small a decision model can be |
| **Hugging Face service** | Jobs, Inference Providers, a dataset repo for results |
| **Decision-model essential** | Accuracy against a baseline, calibration, temperature, size against accuracy |
| **Cost** | About 2 dollars |
| **Time** | About 1 hour, of which 45 minutes are waiting |
| **Downloads** | None on your machine |

Chapter 0 compared three systems on 100 court cases and called the result level. Chapter 3 showed on seven cases what each of three ways returns. Neither can say which way is right more often, or whose confidence means something. This chapter measures both on the 1,000 cases of the test split of your dataset, against a baseline and with a margin. It then compares six smaller decision models on the same cases.

## 1. What is measured

- **The cases.** The 1,000 court cases of the test split, from the years 2018 to 2022. Each has two questions: the area of law, and whether the appeal was approved.
- **The three ways** of chapter 3: a hosted LLM with a JSON schema (Gemma 4 31B), a plain chat model read through the pipeline (Gemma 4 E4B), and a decision model (Strands Decider v2 E4B).
- **One cut for all.** Every state is cut at 25,000 characters. A few court cases are too long for a GPU with 24 GB, and a comparison is only fair when all ways read the same text. The cut touches 16 of the 1,000 test cases.
- **The calibration split.** Ways 2 and 3 also answer its 500 cases, from 2016 and 2017. Section 5 uses them to correct the confidence.

Every decision becomes one row:

| Column | Content |
| --- | --- |
| `id`, `question` | The court case and the question |
| `gold`, `answer` | The correct answer and the answer of the system |
| `confidence` | The probability the system gave to its answer. For way 1 the confidence it wrote |
| `probabilities` | The probability of every option, as JSON. For way 1 only its one answer |
| `problem` | Empty, or the reason why there is no usable answer |
| `seconds`, `state_chars`, `cut` | Time for the case, its length, and whether it was cut |

The rows go to a dataset repo on the Hub. The machine of a Job is gone when the Job ends, so its results have to leave it. A dataset repo also gives you the viewer, and the next chapter can read the answers from there.

## 2. Ways 2 and 3 as a Job

Start with a trial on 20 court cases per split. It takes a few minutes and costs about 10 cents, and it shows that the answers arrive on the Hub before a long Job depends on it. The Jobs run on `a10g-large`, as in chapter 3.

```bash
hf jobs uv run --flavor a10g-large --timeout 20m --secrets HF_TOKEN \
    scripts/evaluate_gpu.py --repo YOUR_NAME/swiss-german-decisions \
    --answers YOUR_NAME/swiss-german-decisions-answers --limit 20
```

The first lines of the log name the repo for the answers. The script creates it before it loads a model, so a token without write access fails in the first seconds and not after half an hour. The repo is public unless you add `--private`. It holds case ids, answers and probabilities, but no texts.

When the trial ends with `done`, open the repo on the Hub. It has two configs, `pipeline` and `strands`, each with the splits `calibration` and `test`. Then start the full run. It replaces the answers of the trial.

```bash
hf jobs uv run --flavor a10g-large --timeout 90m --secrets HF_TOKEN \
    scripts/evaluate_gpu.py --repo YOUR_NAME/swiss-german-decisions \
    --answers YOUR_NAME/swiss-german-decisions-answers
```

Expected output, the end of the log, shortened. This block is from the first walkthrough, which ran on an L4. On the A10G the summary line names that GPU, and the seconds per case are about the same:

```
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

Between these lines the log also shows the progress bars of the upload and a warning from Transformers about `past_key_values`. Both can be ignored.

On the A10G the full run started after 9 seconds and took 31 minutes, which is about 80 cents. In the first walkthrough, on an L4, the trial took under 5 minutes and the full run 33 minutes. The plain model needed 0.83 seconds per court case on average there, the decision model 0.39. On the A10G it was 0.85 and 0.38. With the cut at 25,000 characters the decision model used at most 16.8 GB of GPU memory on both.

## 3. Way 1 on your machine

The hosted model is paid per token, so look at the price before you send 1,000 court cases. Send 100 first:

```bash
uv run scripts/evaluate_hosted.py --repo YOUR_NAME/swiss-german-decisions --limit 100
```

Expected output, the last lines before the file is saved:

```
100 replies, 137,846 tokens in, 3,789 tokens out
0 of 200 decisions have no usable answer
```

A court case costs about 1,400 tokens of input and 40 of output. The price per token depends on the provider. The router of Inference Providers lists every provider of a model with its prices, at [router.huggingface.co/v1/models](https://router.huggingface.co/v1/models). On 25 November 2026 it listed nine providers for Gemma 4 31B, at 0.10 to 0.75 dollars per million input tokens. For 1,000 court cases that is between 15 cents and about 1 dollar.

Then send all of them. The script keeps every reply in a file and goes on from the 100 it already has. If it stops, run it again.

```bash
uv run scripts/evaluate_hosted.py --repo YOUR_NAME/swiss-german-decisions \
    --answers YOUR_NAME/swiss-german-decisions-answers
```

In the first walkthrough the 1,000 court cases took 1.42 million tokens of input and 38,000 of output. With the schema, no reply was unusable.

## 4. The scores

```bash
uv run scripts/score.py --answers YOUR_NAME/swiss-german-decisions-answers
```

Expected output:

```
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

### The same Job on another GPU

The output above is from the first walkthrough, where ways 2 and 3 ran on an L4. Your Job runs on an A10G, and your numbers for these two ways can differ from the ones above in the last digit. We ran both:

| 1,000 test cases | Right on the L4 | Right on the A10G | Answers that differ |
| --- | --- | --- | --- |
| Plain model, area of law | 926 | 927 | 1 |
| Plain model, outcome | 733 | 735 | 2 |
| Decision model, area of law | 938 | 939 | 3 |
| Decision model, outcome | 736 | 737 | 1 |

The models, the cases and the cut are the same, and nothing in a readout is left to chance. But the two kinds of GPU do not compute in exactly the same way in the last digits. 97 of 100 probabilities move by less than 0.01, a few by up to 0.09. All seven answers that differ were close calls: on both GPUs the model gave its answer a probability below 0.6.

In the tables of `score.py` about half of the lines for ways 2 and 3 change in the last digit. 92.6% becomes 92.7%, and one temperature moves from 2.25 to 2.36. No conclusion of this chapter changes. The text below quotes the numbers of the run on the L4.

Way 1 can differ by a few cases for another reason. A hosted model can answer differently from one day to the next, and from one provider to the next.

## 5. How to read it

### A score needs a baseline and a margin

73.6% right on the outcome question sounds like a result. It is not, because 72.8% of the appeals in the test split were dismissed. Always answering "dismissed" scores 72.8% without reading a word. Every score has to be read against "always the same answer".

It also needs a margin. 1,000 cases are a sample, and another 1,000 would give a slightly different score. The interval in brackets says how different: for 73.6% it runs from 70.8% to 76.2%. The baseline of 72.8% lies inside it. So on the outcome question none of the three ways has shown that it is better than the baseline.

On the area of law all three are far above their baseline of 44.9%.

### Look at the answers, not only at the score

The second table explains the outcome question. Of 1,000 appeals, 272 were approved. The hosted model says "approved" 28 times, the plain model 9 times and the decision model 30 times. All three say "dismissed" in at least 97% of the cases. They reach the baseline because they behave like the baseline.

### Is one way better than another?

92.6% against 93.8% on the area of law: is the decision model better than the plain model? Their intervals overlap, so the scores alone do not say. The third table looks at each case. Where both ways are right or both are wrong, nothing is learned. What counts are the cases where only one is right: 17 for the plain model, 29 for the decision model. If the two were equally good, a split at least this uneven would happen in about one of ten trials. That is too often to call a difference.

The hosted model is a different matter. Against the plain model it wins 32 to 6, against the decision model 21 to 7. A split like that is very unlikely between equals. On the area of law the large model is better, by about 1.5 to 2.5 points.

### The confidence as delivered

Now the fourth table, the rows "as it is" and "as stated".

- **The plain model is sure of everything.** On the outcome question its mean confidence is 99.7%, and it is right in 73.3% of the cases. The gap is 26.5 points.
- **The decision model is closer.** 87.0% against 73.6% on the outcome question, and on the area of law 92.8% against 93.8%, a gap of 1.4 points. That is the calibration its training aimed at, and here it holds for German court cases.
- **The stated confidence of the hosted model cannot be used as a number.** On the outcome question its mean is 44.4%. The reason is the one from chapter 3: in 424 of the 1,000 cases the model wrote 0.0 next to "dismissed". On the area of law it wrote 1.00 in 952 cases. Where it wrote 0.90, it was right in 70% of the cases.

As a rough ranking the stated confidence still carries something. Where the hosted model wrote 0.8 or more on the outcome question, 81% of its answers were right. Where it wrote 0.0 or 0.5, it was about 70%.

### What a temperature does, and what it cannot do

A temperature is one number that rescales the probabilities of a system. Above 1 it makes the system less sure, below 1 more sure. It never changes an answer, only the confidence. The script tries many values on the calibration split and keeps the one where the probabilities fit the correct answers best.

- **It repairs overconfidence.** For the plain model on the outcome question the temperature is 13.01. The mean confidence drops from 99.7% to 70.7%, and the gap from 26.5 to 2.7 points.
- **It adds no knowledge.** Look at the Brier score, which punishes confident mistakes. After the temperature, both ways score about 0.195 on the outcome question. "Always dismissed, with 72.8% confidence" scores 0.198. The repaired confidence is honest, and it says: I do not know more than the base rate.
- **It can make things worse.** For the decision model on the area of law, the gap grows from 1.4 to 3.4 points. The temperature was fitted on cases from 2016 and 2017, where both ways are right in about 89.5% of the cases. On the test split, with cases from 2018 to 2022, they are right in about 93%. A correction learned on harder cases is too strong for easier ones. See Note 3.

### Decide automatically above a confidence

This is what a calibrated confidence is for. Above a threshold the system decides alone, below it a person looks at the case.

On the area of law, above a confidence of 0.90 the plain model decides 79% of the cases, and 99% of those are right. The decision model decides 70%, with 98% right. The hosted model cannot be steered this way. Its stated confidence is 0.90 or more in every case, so a threshold separates nothing.

On the outcome question there is nothing to automate. After its temperature the plain model is never above 0.80.

### What it cost

Cost per 1,000 court cases, from the runs above:

| | Cost | Basis |
| --- | --- | --- |
| Decision model on an L4 | about 9 cents | 0.39 seconds per case at $0.80 per hour |
| Plain model on an L4 | about 18 cents | 0.83 seconds per case |
| Hosted model | 15 cents to about 1 dollar | 1.42 million tokens, depending on the provider |

The two GPU rows are computed for an L4, the cheapest GPU that fits these models, with the times measured on it. Your Jobs ran on an A10G so that they start without a long wait. For a cost comparison the L4 is the right basis: a decision model in production runs all the time, so the price of the machine counts and the wait for it does not.

The decision model and the plain model are the same size, and still one takes half the time. The reason is in how they are read. The pipeline builds one prompt per question, so the plain model reads each court case twice. The decision model reads the case once and answers both questions from it. The more questions you ask about one text, the larger this advantage becomes.

Two limits apply to the table. The GPU prices hold only while the GPU is busy: loading a model and waiting are paid too. And against the cheapest provider the hosted model is not far away.

### The class of hardware

A service that has to answer at any time, such as a support desk or an incident line, runs around the clock. Then the price is set by the machine a model needs, not by the number of cases.

| Model | What it needs | Flavour | Per hour | Per month, around the clock |
| --- | --- | --- | --- | --- |
| Gemma 4 E4B, plain or as a decision model | 16 GB of weights, ran here on 24 GB | `l4x1` | $0.80 | $576 |
| Gemma 4 31B | 63 GB of weights, its card asks for 80 GB | `a100-large` | $2.50 | $1,800 |
| For comparison: no GPU, 8 CPU cores | | `cpu-upgrade` | $0.03 | $22 |

These are the prices of Jobs on 25 November 2026, for 720 hours. Read them as a snapshot. A permanent service would run on Inference Endpoints or on your own hardware, and both have their own prices. Chapter 6 will come back to running a model permanently.

One L4 with the decision model answers about 9,000 court cases per hour. At the hosted prices above, 576 dollars buy between half a million and four million court cases. Below that volume a hosted model is cheaper than a GPU of your own that runs all month. Above it, or when the texts may not leave your own machines, the smaller model on the smaller machine wins.

### What the measurement says

A useful way to judge a decision model: the same accuracy at lower cost is the floor, better accuracy is the ceiling.

- **Against the plain model it is built on, the floor is reached.** The accuracy is the same on both questions. The decision model takes half the time, and its confidence is better as delivered.
- **Against the hosted model, which is about four times larger, it is 1.4 points behind on the area of law.** It needs a quarter of the memory and costs less per case when the GPU is busy.
- **The ceiling is not reached.** No way is more accurate than the large hosted model on the area of law, and on the outcome of an appeal none of the three beats the baseline.
- **With a temperature the plain model catches up on confidence.** That needs 500 labelled cases, and it only holds while new cases resemble them.

Strands Decider is one decision model of many, and it is as large as the plain model. The next section measures six smaller ones.

## 6. How small can the model be?

Strands Decider has 8 billion parameters, as many as the plain model it is built on. Section 5 showed that a service around the clock is priced by its machine, and the machine follows from the size of the model. So how small can a decision model be before it stops being right?

The Hub lists more than 1,000 models with the tag `decision-model`. In the first walkthrough six of them answered the same court cases, with the same cut:

| Name in the script | Model on the Hub | Parameters |
| --- | --- | --- |
| `vela-pico-150m` | `vllm-sr/vela3.1-pico-150m` | 0.15 billion |
| `vela-pico-380m` | `vllm-sr/vela3.1-pico-380m` | 0.38 billion |
| `d1-omni-600m` | `LiquidAI/d1-omni-600M` | 0.59 billion |
| `d3-lite` | `vllm-sr/d3-lite` | 0.85 billion |
| `d1-2b` | `LiquidAI/d1-2B` | 1.92 billion |
| `pplx-flash` | `perplexity-ai/pplx-decider-flash-v1.2` | 4.54 billion |

The task is hard on purpose. The texts are legal German and several times longer than a support request, and the outcome question is one that no way of this chapter answered better than the baseline. A test that every model passes would not show where the limit is.

You do not have to run the six models. Their answers are published, and one command reads them:

```bash
uv run scripts/compare_models.py --answers vaclavpechtor/swiss-german-decisions-answers
```

Expected output:

```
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
```

The rows are sorted by size. The last three are the ways of sections 2 and 3, as measured in the first walkthrough. Their rows do not record the hardware. Ways 2 and 3 ran on an L4 as well.

### How to read the table

- **The accuracy holds down to 4.5 billion parameters.** `pplx-decider-flash` is right on the area of law in 92.9% of the cases. That lies between the plain model and Strands Decider, which are almost twice its size. Case by case no difference shows.
- **Below that it falls.** 87.8% at 1.9 billion parameters and 80.2% at 0.85 billion.
- **Size is not the only thing.** The smallest model scores more than the two next larger ones. The six come from three publishers with different training, so the table is not one model at six sizes.
- **On the outcome question the small models fall below the baseline.** Where the five smallest say "approved", 23% to 33% of the appeals were in fact approved. Over all cases it is 27%. Their "approved" carries no information.
- **Confidence differs from model to model.** The column `gap` shows it as delivered. `pplx-decider-flash` and `d3-lite` are within 3 points on the area of law. The two Liquid models are too modest: `d1-2B` gives its answers a mean confidence of 71.8% and is right in 87.8%.
- **Smaller is not always cheaper.** `pplx-decider-flash` takes 0.50 seconds per court case, Strands Decider 0.39 on the same L4. Its saving would have to come from a smaller machine, and nobody has tested that yet.

### The floor and the ceiling, again

- **The floor is reached at 4.5 billion parameters, with one condition.** `pplx-decider-flash` has the accuracy of the models with 8 billion parameters, and a good confidence as delivered. The lower cost is not shown yet.
- **Under 2 billion parameters the floor breaks on this task.** The best of them loses 6 points on the area of law.
- **The ceiling has not moved.** No model is more accurate than the hosted one with 31 billion parameters, and none beats the baseline on the outcome.

The table is one task with the settings of each publisher, and some things were not checked. Note 7 lists them.

No model in this table was trained on these court cases. Chapter 0 gave a first hint of what training changes: a model with 0.8 billion parameters, trained for four minutes on 800 of the 4,000 training cases, had 92 or 93 of 100 court cases right. The ready-made model of that size in the table has 80.2%. The two numbers come from different cases, so they are a hint and not a comparison. Chapter 5 will measure a trained model on the test split.

### Run the six models yourself (optional)

Two Jobs produced the answers above: a trial with five court cases and the full run. On an L4 they took about 40 minutes together. On the A10G of the commands below that time costs about 1 dollar. The trial alone ran there in 3 minutes.

```bash
hf jobs uv run --flavor a10g-large --timeout 30m \
    scripts/evaluate_candidates.py --repo YOUR_NAME/swiss-german-decisions --limit 5

hf jobs uv run --flavor a10g-large --timeout 90m --secrets HF_TOKEN \
    scripts/evaluate_candidates.py --repo YOUR_NAME/swiss-german-decisions \
    --answers YOUR_NAME/swiss-german-decisions-answers
```

The script is worth a look even if you do not run it. It does three things that the Job of section 2 did not do:

- **Every model gets its own environment.** The models pin different versions of the same libraries, so the script starts each one in a process of its own with `uv run --with`.
- **Every model brings its own code.** Transformers does not hold the code of any of the six. Each one comes with Python files in its repo, and these files run on the machine of the Job.
- **The models run without your token.** The script itself loads the court cases and pushes the answers. It starts each model with the token removed from its environment. See Note 6.

Each Job ends with a report, one line per model. In the first walkthrough the trial caught an error in the call of one model before the full run. `MAKING-OF.md` has the story.

## 7. The same as a notebook

The script prints tables. The notebook `notebooks/04_accuracy_and_calibration.py` lets you move things for the three ways of sections 1 to 5:

```bash
uvx marimo edit --sandbox notebooks/04_accuracy_and_calibration.py
```

- a reliability diagram for every way and question, with a slider for the temperature
- how the confidence of each way is spread
- a slider for the threshold, and a curve of cases decided against cases right for all three ways

The notebook reads the answers from the Hub. It opens with the answers of the first walkthrough, so it also works before you have run anything. Put in your own repo name to see yours.

## It depends

Where does a small decision model do the work of a large LLM? This chapter gives the answer its numbers.

- **On the question.** On the area of law every system is far above the baseline. On the outcome of an appeal none is. No choice of model helps where the text does not carry the answer.
- **On what "as good" has to mean.** The LLM with 31 billion parameters is 1.4 points ahead of the decision model with 8 billion on the area of law, and case by case that lead is real. Whether 1.4 points matter depends on what a wrong answer costs.
- **On whether you need a confidence.** If the sure cases are to be decided automatically and the rest by a person, the probabilities of a decision model can be used for that. The confidence that the LLM writes cannot.
- **On the number of cases, and on where the texts may go.** Below half a million to four million court cases a month, a hosted LLM is cheaper than a GPU of your own that runs all month. Above that, or when the texts may not leave your machines, the small model on the small machine wins.
- **On the size you take ready-made.** On this task ready-made decision models hold their accuracy down to 4.5 billion parameters and lose it below 2 billion. Chapter 0 hints that training on your own cases moves that limit, and chapter 5 will measure it.

## Done when

- [ ] Your answers repo has the configs `hosted`, `pipeline` and `strands`.
- [ ] `scripts/score.py` prints all tables for three ways.
- [ ] Your numbers for ways 2 and 3 are within a few cases of the ones above.
- [ ] You can explain why 73.6% on the outcome question is not a result.
- [ ] You can say what a temperature changes and what it leaves as it is.
- [ ] You can read the table of nine models and say at which size the accuracy on the area of law starts to fall.
- [ ] You can say what has to be measured before the smaller model may be called cheaper.

## Extend it

- Look at the 16 court cases that were cut. Are the ways right less often on them? The column `cut` marks them.
- Fit the temperature on one half of the test split and score the other half. Does the decision model on the area of law still get worse?
- Reverse the order of the options in the questions and run the Job again on 200 cases. How many answers change?
- Send the court cases to a smaller hosted model with `--model`. How many points of accuracy does the size buy?
- The dataset also holds everyday requests in German and in English, in the configs `massive_de` and `massive_en`. Change `CONFIG` in `scripts/evaluate_gpu.py` and measure whether German costs accuracy.
- `scripts/score.py` prints its tables for any three models of the published answers. Pass their names with `--ways`, for example `--ways pplx-flash,strands,pipeline`.
- Build a cascade from the published answers: `d1-2B` decides above a confidence of 0.90, Strands Decider takes the rest. How accurate is the pair, and how many cases reach the larger model?
- Run `pplx-decider-flash` alone on a GPU with 16 GB: the flavour `t4-small` and `--only pplx-flash`. Does it fit, and how long does a court case take there?
- Pick one more model with the tag `decision-model` on the Hub and add it with `--add`. Note 5 says when that works.

## Notes

Observations that depend on the date or on the software version. They may no longer apply when you read this.

### Note 1: What Strands Decider v2 was trained on

A model that saw the test cases during training would look better than it is. The data card and the source list of Strands Decider name no Swiss court data. But the list does not cover all 758 sources of version 2, so it cannot be ruled out. The result of this chapter does not depend on it: the decision model is not ahead on accuracy.

Checked on 25 November 2026.

### Note 2: Providers, prices and structured output

The list at [router.huggingface.co/v1/models](https://router.huggingface.co/v1/models) shows for every model which providers serve it, at which price, and whether they support structured output. On 25 November 2026 one of the nine providers of Gemma 4 31B did not. With `--provider` you pick one by name. Without it, Hugging Face picks the first one available in the order of your settings.

### Note 3: The calibration split is older than the test split

The splits follow time, as chapter 2 explains: calibration from 2016 and 2017, test from 2018 to 2022. That is how a system is used in practice, and it has a price. Both ways are right less often on the older cases, 89.5% against about 93% on the area of law. A temperature fitted on the older cases is therefore a little too high for the newer ones.

### Note 4: The temperature is searched, not solved

The script tries 132 values between 0.25 and about 150 and keeps the best one. That is slower than a solver and easier to follow. If the best value lies at an edge of this range, the script says so.

### Note 5: How the six models were chosen

On 25 November 2026 the Hub listed more than 1,000 models with the tag `decision-model`, from 150 million to 35 billion parameters. The six of section 6 are a selection by hand, not a ranking. They cover the sizes below Strands Decider, come from three publishers, and can be loaded from Python on one GPU.

Two others were looked at and left out. `fastino/GLiNER2.5-multi-Decide` has a different interface and a library of its own. `h2oai/h2o-lightning-4b` expects a server.

`--add NAME=LOADER=REPO` runs one more model, if it is loaded like one of the six. The loaders are `vela`, `automodel`, `automodel-named` and `pplx`, and `pipeline` for a plain chat model.

### Note 6: Code from a model repo

All six models come with Python code in their repo. For some of them Transformers asks for `trust_remote_code=True`, for the others the script imports the files itself. Either way the code can do whatever the Job can do.

The code of the six repos was not reviewed for this tutorial. The script therefore removes every access token from the environment of a model before it starts it. The code ran only inside Jobs, on a machine that is gone afterwards, and never on the test machine of this tutorial.

### Note 7: What was not checked for the six models

- **Their training data.** If Swiss court decisions were part of it, a model looks better here than it is. Note 1 says the same for Strands Decider.
- **Their licences, beyond the name.** The cards of the two Vela models, of `d3-lite` and of `pplx-decider-flash` state Apache 2.0. The two Liquid models have a licence of their own, which sets conditions for commercial use. Read the licence before you use a model in a product.
- **Other tasks and other settings.** Every model ran with the code and the settings of its publisher. The two Vela models are built for short requests such as routing and safety checks. On such requests the order of the models may be another one.
- **Why Vela with 380 million parameters is 23 points behind its smaller sibling** on the area of law. Do not read it as a verdict on the model.
- **Why `d1-omni-600M` is weaker on long cases.** It is right in 66.5% of the shorter two thirds of the cases and in 57.5% of the longest third, which starts at about 3,600 characters. The other eight models show no clear drop. The card of the model names a context of 16,384 tokens. It also says that the text is cut to 896 tokens when a request holds images, as in its training. The court cases hold no images, but 896 tokens are roughly the length at which the longest third starts. That may be the reason. It was not verified.

Checked on 25 November 2026.

## Tested

| Step | Status | Date |
| --- | --- | --- |
| `scripts/evaluate_gpu.py` as a Job, trial with `--limit 20` | Confirmed in the first walkthrough, under 5 minutes | 25 Nov 2026 |
| `scripts/evaluate_gpu.py` as a Job, full run | Confirmed in the first walkthrough, 33 minutes on an L4 | 25 Nov 2026 |
| The full run on `a10g-large` | Run once, 31 minutes. Its answers went to a repo of their own and were compared with the published ones case by case | 29 Nov 2026 |
| The trial with `--limit 20` on `a10g-large` | Not yet run on this flavour | |
| `scripts/evaluate_hosted.py --limit 100`, then the full run | Confirmed in the first walkthrough, with the provider chosen automatically | 25 Nov 2026 |
| Resuming `scripts/evaluate_hosted.py` | Confirmed in the first walkthrough: the full run went on from the 100 cases. Stopping in the middle was only tested with a made-up client | 25 Nov 2026 |
| `scripts/score.py` on the published answers | Run on the test machine. The output in section 4 is that run | 25 Nov 2026 |
| The formulas of the scores | Checked on the test machine against values worked out by hand | 25 Nov 2026 |
| One prompt per question in the Transformers pipeline | Checked on the test machine with a request of three questions | 25 Nov 2026 |
| `notebooks/04_accuracy_and_calibration.py` | All cells run on the test machine, also in a clean environment with `uv`. The five charts were rendered and looked at. Not opened in a browser | 25 Nov 2026 |
| `scripts/evaluate_candidates.py` as a Job, trial with `--limit 5` | Confirmed in the first walkthrough. Five models ran, `d3-lite` failed and the script was corrected | 25 Nov 2026 |
| `scripts/evaluate_candidates.py` as a Job, full run | Confirmed in the first walkthrough for all six models, with the timeout of 3 hours that the script named then. The 35 minutes are read from the times of the uploads to the answers repo | 25 Nov 2026 |
| The trial after the correction, with the timeout of 30 minutes | Run once on `a10g-large`. All six models answered, in 3 minutes | 29 Nov 2026 |
| The full run of the six models with the timeout of 90 minutes, and on `a10g-large` | Not yet run | |
| `scripts/evaluate_candidates.py` with `--add`, `--only` and `--out` | Run on the test machine without a GPU, with a small chat model through the loader `pipeline` | 25 Nov 2026 |
| The loaders of the six models | Only run in the Jobs of the first walkthrough, see Note 6 | 25 Nov 2026 |
| `scripts/compare_models.py` on the published answers | Run on the test machine. The output in section 6 is that run | 25 Nov 2026 |
| `scripts/score.py` with `--ways` | Run on the test machine for all six models | 25 Nov 2026 |
| `pplx-decider-flash` on `t4-small` | Not yet run | |
