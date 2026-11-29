# Chapter 0: A decision model, trained in four minutes

| | |
| --- | --- |
| **Goal** | Train a small decision model on a rented GPU and compare it with a large LLM, before anything is explained |
| **Hugging Face service** | Jobs, Inference Providers |
| **Decision-model essential** | A probability for every allowed answer, and what a few minutes of training change |
| **Cost** | About 20 cents |
| **Time** | About 20 minutes. In our runs the Jobs started within seconds. The box in section 2 says what to do if yours do not |
| **Downloads** | None on your machine |

This chapter comes before the explanations. You run three commands and get one result: a model with 0.8 billion parameters, trained for four minutes, decides Swiss court cases as well as an LLM that is about 35 times larger. That is the idea of this tutorial in one result: decision models work, and in certain scenarios they make more sense than a full LLM. The chapters after this one take the result apart and show where it holds.

The task is the one of the whole tutorial. A court case is the facts section of a Swiss court decision, in German. Two questions are asked about it:

| Question | Allowed answers |
| --- | --- |
| Which area of law does the case belong to? | `public_law`, `civil_law`, `penal_law`, `social_law` |
| Does the court approve the appeal? | yes or no |

A decision model does not write an answer. It gives a probability to every allowed answer.

Three systems decide the same 100 court cases:

| System | Size | Where it runs |
| --- | --- | --- |
| A large LLM, Gemma 4 31B | 31 billion parameters | At an inference provider |
| A small model, Qwen3.5 0.8B, as it is | 0.8 billion parameters | On a GPU that you rent, Job 1 |
| The same small model after four minutes of training | 0.8 billion parameters | On a GPU that you rent, Job 2 |

The court cases come from a public dataset, [vaclavpechtor/swiss-german-decisions](https://huggingface.co/datasets/vaclavpechtor/swiss-german-decisions). Chapter 2 shows how it was built. None of the 100 cases is used for the training.

## 1. Set up

1. Create an account at [huggingface.co/join](https://huggingface.co/join) if you do not have one.
2. Add credits at [huggingface.co/settings/billing](https://huggingface.co/settings/billing). Jobs are paid from them. This chapter needs about 20 cents.
3. Install [uv](https://docs.astral.sh/uv/) and the command line tool:

   ```bash
   uv tool install huggingface_hub
   hf --version
   ```

   Expected output: a version number, `2.4.0` at the time of writing.

4. Create an access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). Give it write access to your own repositories, which chapter 2 needs, and tick "Make calls to Inference Providers".
5. Log in and check:

   ```bash
   hf auth login
   hf auth whoami
   ```

   `whoami` prints your user name.

The token is stored on your machine. Never commit it to a repository. The later chapters build on this setup.

## 2. Start the two Jobs

A [Job](https://huggingface.co/docs/huggingface_hub/guides/jobs) is a script, a kind of hardware and a time limit. Hugging Face starts a machine, runs the script and stops the machine.

```bash
hf jobs uv run --detach --flavor a10g-small --timeout 30m scripts/teaser_before.py
hf jobs uv run --detach --flavor a10g-small --timeout 30m scripts/teaser_train.py
```

Each command prints the id of its Job and a link to its page. Keep both ids.

- **`--flavor a10g-small`** picks the hardware: one Nvidia A10G with 24 GB of GPU memory, at $1.00 per hour. An L4 is 20 cents cheaper per hour, but it often kept us waiting. Note 4 says what these GPUs are.
- **`--timeout 30m`** stops a Job after 30 minutes of running, whatever happens. That caps the cost of one Job at 50 cents.
- **`--detach`** returns at once. Without it the command stays open and prints the log as it grows.
- **No token** is passed to the Jobs. Everything they read is public, and they upload nothing.

What the two Jobs do:

- **Job 1**, `teaser_before.py`, loads the small model as it is and lets it decide the 100 court cases. Nothing is trained.
- **Job 2**, `teaser_train.py`, trains the same model on 800 other court cases with their correct answers, in 100 steps of 8 cases. Then it decides the same 100 court cases. This is fine-tuning: the model keeps its weights, and a small set of added parameters is trained for the task.

> [!IMPORTANT]
> **Waiting for a GPU: the status "Scheduling"**
>
> A Job does not start at once. First its status is Scheduling: the Job is accepted and waits for a free machine of the flavour you asked for. The documentation does not describe this stage, and nothing shows how long it will take.
>
> - **How long it takes.** On the A10G of this chapter, each of our four Jobs started within 16 seconds. On the cheaper L4 we waited between 4 seconds and 29 minutes with one or two Jobs, and up to two hours with six at once. That is why this chapter uses the A10G. Note 3 lists every wait.
> - **What it costs.** Nothing. According to the [pricing page for Jobs](https://huggingface.co/docs/hub/jobs-pricing), a Job costs money only while it is starting or running.
> - **How to watch it.** `hf jobs ps` lists your waiting and running Jobs. The page of each Job shows the same status. Afterwards `hf jobs inspect JOB_ID --no-truncate` shows how long the Job waited, in the column DURATIONS.
> - **How to use the time.** Go on with section 3. A Job started with `--detach` needs neither your terminal nor your laptop.
> - **The time limit is safe.** The wait does not count against `--timeout`. One of our Jobs waited 29 minutes with a limit of 30 and still ran to the end.
> - **If the wait gets too long.** After ten minutes, cancel the Job with `hf jobs cancel JOB_ID` and start it again with `--flavor l4x1` in place of `--flavor a10g-small`. Both Jobs give the same results on an L4, see Note 4.
> - **What does not help.** We found no plan and no setting that buys a faster queue for Jobs, and the list of hardware does not show which flavour is free.

## 3. While the Jobs run: ask the LLM

The LLM does not run on a GPU of yours. [Inference Providers](https://huggingface.co/docs/inference-providers/index) routes each request to a company that serves the model, and Hugging Face bills you per token. The script sends the same 100 court cases and asks for the answers as JSON.

```bash
uv run scripts/teaser_llm.py
```

The 100 court cases are about 128,000 tokens. That costs between 1 and 10 cents, depending on the provider. Every account has monthly credits for Inference Providers, 10 cents for a free account and 2 dollars with PRO, according to the [pricing page](https://huggingface.co/docs/inference-providers/pricing).

If the script stops with an error 403, your token may not call Inference Providers. Step 4 of the setup fixes that.

The lines to look for, from one of our runs. One line with the total time is left out:

```
One of the court cases: "Sachverhalt: A. A._ überschritt am 17. August 2014 in Piotta als Führer eines Motorfahrzeugs bei einem Überholmanöver die zugelassene Geschwindigkeit von 80 km/h nach Abzug der Sicherheitsmarge um 44 km/h."
    reply             {"law_area": {"answer": "public_law", "confidence": 1.0}, "approved": {"answer": false, "confidence": 0.9}}
    correct           law_area public_law, approved no

===== TEASER RESULT =====
google/gemma-4-31B-it, hosted
                      right         always the same answer
    area of law       92 of 100     52 of 100 (social_law)
    appeal approved   76 of 100     77 of 100 (no)
    128,620 tokens in, 3,795 tokens out
===== END =====
```

The script saves all replies to `build/teaser/llm.json`.

## 4. Read the results

Check whether the Jobs are done, then read their logs. Put the id of each Job in the place of `JOB_ID`:

```bash
hf jobs ps -a
hf jobs logs JOB_ID
```

A log starts with more than 50 lines of package downloads. Then come warnings, among them one that no token is set. That is intended here, see Note 2. The result is at the end.

The end of the log of Job 1, the small model as it is:

```
One of the court cases: "Sachverhalt: A. A._ überschritt am 17. August 2014 in Piotta als Führer eines Motorfahrzeugs bei einem Überholmanöver die zugelassene Geschwindigkeit von 80 km/h nach Abzug der Sicherheitsmarge um 44 km/h."
    area of law       penal_law 0.91 | public_law 0.05 | civil_law 0.04 | social_law 0.00  ->  penal_law   (correct: public_law)
    appeal approved   no 0.99 | yes 0.01  ->  no   (correct: no)

===== TEASER RESULT =====
unsloth/Qwen3.5-0.8B, untrained, on NVIDIA A10G
                      right         always the same answer
    area of law       63 of 100     52 of 100 (social_law)
    appeal approved   77 of 100     77 of 100 (no)
    0.53 seconds per court case
    2.0 GB of GPU memory at the peak
===== END =====
```

Job 2 first prints the training, one line every 25 steps:

```
Training: 100 steps of 8 court cases, 800 cases from the split train
    38 million of 891 million parameters are trained
    step  25 of 100, loss 0.717, 2.1 minutes
    step  50 of 100, loss 0.500, 2.7 minutes
    step  75 of 100, loss 0.452, 3.3 minutes
    step 100 of 100, loss 0.384, 3.9 minutes
```

The loss says how far the answers of the model are from the correct ones on the cases it is training on. It falls, so the model is learning. Between these lines the log also shows a banner of Unsloth, left out here.

The end of the log of Job 2, the same model after the training:

```
One of the court cases: "Sachverhalt: A. A._ überschritt am 17. August 2014 in Piotta als Führer eines Motorfahrzeugs bei einem Überholmanöver die zugelassene Geschwindigkeit von 80 km/h nach Abzug der Sicherheitsmarge um 44 km/h."
    area of law       public_law 0.99 | penal_law 0.01 | civil_law 0.00 | social_law 0.00  ->  public_law   (correct: public_law)
    appeal approved   no 0.71 | yes 0.29  ->  no   (correct: no)

===== TEASER RESULT =====
unsloth/Qwen3.5-0.8B after 100 steps of training on 800 court cases, on NVIDIA A10G
                      right         always the same answer
    area of law       93 of 100     52 of 100 (social_law)
    appeal approved   77 of 100     77 of 100 (no)
    training took 3.9 minutes, 2.35 seconds per step
    loss 0.717 at the first report, 0.384 at the last
    0.25 seconds per court case
    3.2 GB of GPU memory at the peak
===== END =====
```

Side by side:

| System | Area of law right | The court case shown, correct: `public_law` |
| --- | --- | --- |
| The LLM, 31 billion parameters | 92 of 100 | `public_law`, and it writes a confidence of 1.0 |
| The small model as it is | 63 of 100 | `penal_law` with a probability of 0.91 |
| The small model after four minutes of training | 93 of 100 | `public_law` with a probability of 0.99 |
| Always the most frequent answer, `social_law` | 52 of 100 | |

Your counts can differ by a case or two. In our three runs the trained model had 93, 92 and 93 right. The LLM had 90 and 92 in two runs.

### The court case that is shown

A driver overtakes at 44 km/h above the limit. Which area of law? Many readers would say criminal law, and so does the untrained model, with 0.91 for `penal_law`.

The text goes on. The driver was already convicted for the speeding, and that was criminal law. This appeal is about something else: the road traffic office withdrew his licence, and he fights that decision. A dispute with an authority about its decision is public law. One act led to two proceedings.

After four minutes of training the small model gives 0.99 to `public_law`.

### How to read one line

```
    area of law       penal_law 0.91 | public_law 0.05 | civil_law 0.04 | social_law 0.00  ->  penal_law   (correct: public_law)
```

Every allowed answer has a probability, and together they are 1. The answer of the model, after the arrow, is the one with the highest probability. The LLM returns something else: one answer as text, and next to it a confidence that it writes itself.

## 5. What you have seen

- **A small model reaches a large one.** After four minutes of training on 800 court cases, the model with 0.8 billion parameters is level with the LLM with 31 billion, on this question and these 100 cases: 93 and 92 right. On 500 cases, measured before this chapter was written, the LLM had 460 right and three training runs 459 to 461.
- **The training is small.** It ran for four minutes on one GPU, used 3.2 GB of GPU memory and trained 38 million of 891 million parameters. Job 2 ran for five and a half minutes in all, which is about 9 cents.
- **What it taught.** Before the training the small model almost never answers `public_law`: 13 times in 500 cases, where 161 would be right. After the training it gives that answer about 160 times. The model already read German. What it mainly learned is where public law begins.

## 6. What you have not seen

The result holds for one question and 100 cases. Each of the following points is the subject of a later chapter.

- **The second question.** On "does the court approve the appeal" all three systems have 76 or 77 of 100 right. That is what always answering "no" gives, because 77 of the 100 appeals were dismissed. The training changed nothing here. A count means something only next to such a baseline. Chapter 4 measures both questions against it.
- **100 cases are few.** One case is one point, and the counts move from run to run. Chapter 4 measures on 1,000 cases and says how far a count can be trusted.
- **What a probability is worth.** The trained model gave 0.99 to its answer and was right. Whether its answers with 0.99 are right 99 times out of 100 is a separate question, called calibration. The LLM wrote 1.0, and that number is text like the rest of its reply. Chapters 3 and 4.
- **How a model decides without training.** 63 of 100 is not guessing. Chapters 1 and 3 show how a plain chat model is read as a decision model.
- **One question against any question.** The small model was trained for these two questions. The LLM can be asked anything. Chapter 5, which is not written yet, will look at what a trained model can still do with other questions.
- **The cost at scale.** A GPU is paid per minute, an LLM per token. Which one is cheaper depends on how many cases you have. Chapters 3 and 4.
- **The trained model is gone.** The machine of Job 2 was stopped, and its files with it. Chapter 5 will train the model for longer and publish it.

## Done when

- [ ] Both Jobs ended with a block `TEASER RESULT`.
- [ ] `build/teaser/llm.json` exists.
- [ ] You can say what the three counts on the area of law are, and what the fourth number next to them means.
- [ ] You can explain why the speeding case is public law.
- [ ] You can name two things that this chapter does not show.

## Extend it

- Train for half as long or twice as long: add `--steps 50` or `--steps 200` to the command of Job 2. In our tests on 500 cases, 50 steps gave 86.0% and 200 steps 93.6%, against 92.0% for 100 steps.
- Run `scripts/teaser_llm.py` a second time. Do the counts move?
- Start the two Jobs on the cheaper GPU, with `--flavor l4x1`. Do the counts change, and how long do the Jobs wait? `hf jobs inspect JOB_ID --no-truncate` shows the wait.
- Open `build/teaser/llm.json` and look at the confidence that the LLM writes for the second question. Which values does it use?

## Notes

Observations that depend on the software version. They may no longer apply when you read this.

### Note 1: Job 1 and Job 2 read the model in two ways

Job 1 reads the plain model through the `decision` pipeline of Transformers, which compares how strongly the model leans toward each option. Job 2 uses Unsloth. Unsloth gives the model a decision head, a small new output layer, and trains it together with an adapter.

The new head knows nothing before the training. In a probe on 26 November 2026 the model had 12 of 100 areas of law right when it was read through that head before the training, on 100 other court cases. We read this as the effect of the untrained head and have not tested it further. It is the reason why "before" is measured in Job 1 and not at the start of Job 2.

### Note 2: Warnings in the logs

- **"You are sending unauthenticated requests to the HF Hub."** Intended. The Jobs carry no token.
- **"`causal_conv1d_fn` is falling back to its reference PyTorch implementation."** A faster kernel is not installed. The message itself says that the result is correct and only slower.
- **"You seem to be using the pipelines sequentially on GPU."** Job 1 decides one court case after the other. That is slower than batches and simpler to read.

Observed on 29 November 2026. Job 2 ran with Unsloth 2026.11.12 and Transformers 5.17.0.

### Note 3: The waits we measured

Hugging Face records for every Job how long it had the status Scheduling. These are the waits of all 30 Jobs that were run for this tutorial, read on 29 November 2026.

| When, in UTC | Jobs started together | Flavour | Wait in Scheduling |
| --- | --- | --- | --- |
| 24 November, 08:38 | 1 | `l4x1` | Cancelled after about 15 minutes without a start |
| 24 November, 08:56 | 1 | `a10g-large` | 4 seconds |
| 24 and 25 November | 1 at a time, 7 Jobs | `l4x1` | 4 seconds to 9 minutes |
| 26 November, 07:41 | 6 | `l4x1` | 17 seconds, then 20, 30, 67, 103 and 114 minutes |
| 27 November, 17:13 | 6 | `l4x1` | 3 to 15 minutes |
| 29 November, 09:31 | 2 | `l4x1` | 1 and 8 minutes |
| 29 November, 10:16 | 2 | `l4x1` | 10 and 29 minutes |
| 29 November, 10:43 | 1 of each | `t4-small`, `a10g-small`, `l4x1` | 16 seconds, 16 seconds, 1 minute 53 seconds |
| 29 November, 11:54 | 2 | `a10g-small` | 4 and 11 seconds |

The row of 10:43 is a probe: three tiny Jobs that only print the time, started while the Job with the wait of 29 minutes was still waiting. The last row is the two Jobs of this chapter on the A10G.

Two things stand out. Many Jobs at once wait longer. And each of the five Jobs that did not ask for an L4 started within 16 seconds, twice while an L4 Job was stuck. Five samples on two days are an indication and no more.

### Note 4: The GPUs of this chapter

| Flavour | GPU | On the market since | GPU memory | Price per hour |
| --- | --- | --- | --- | --- |
| `t4-small` | Nvidia T4 | 2018 | 16 GB | $0.40 |
| `l4x1` | Nvidia L4 | 2023 | 24 GB | $0.80 |
| `a10g-small` | Nvidia A10G | 2021 | 24 GB | $1.00 |
| `a10g-large` | Nvidia A10G | 2021 | 24 GB | $1.50 |

The T4 and the L4 are small cards that need little power and were built for running models. The L4 is the successor of the T4. The A10G is a larger card of the generation in between, a variant of the Nvidia A10 that was made for Amazon's cloud. All three are far below the GPUs that large models are trained on. For this chapter that does not matter: the training peaks at 3.2 GB of GPU memory.

`a10g-large` is the same GPU in a machine with more processor cores and 46 GB of main memory in place of 15. Chapters 3 and 4 use it, because their models are ten times larger.

Prices as `hf jobs hardware` listed them on 29 November 2026.

This chapter starts its Jobs on the A10G. They also ran on the L4, with the same results. The T4 was only used for the probe in Note 3.

| | `l4x1` | `a10g-small` |
| --- | --- | --- |
| Job 1, area of law right | 63 of 100, twice | 63 of 100 |
| Job 2, area of law right | 93 and 92 of 100 | 93 of 100 |
| The speeding case before and after | `penal_law` 0.90, `public_law` 0.99 | `penal_law` 0.91, `public_law` 0.99 |
| Training, seconds per step | 2.46 | 2.35 |
| Job 1, seconds per court case | 0.45 | 0.53 |
| Both Jobs, run time | 7 minutes | 7.5 minutes |
| Both Jobs, cost | about 9 cents | about 12 cents |

The A10G is not faster here. One reason may be that its flavour comes with 4 processor cores where `l4x1` has 8.

## Tested

| Step | Status | Date |
| --- | --- | --- |
| `scripts/teaser_before.py` as a Job on `a10g-small` | Run once. 63 of 100 | 29 Nov 2026 |
| `scripts/teaser_train.py` as a Job on `a10g-small` | Run once. 93 of 100 | 29 Nov 2026 |
| Both Jobs on `l4x1` | Run twice. 63 of 100 both times, then 93 and 92 of 100 | 29 Nov 2026 |
| `scripts/teaser_llm.py` | Run twice, with the provider chosen automatically. 90 and 92 of 100 | 29 Nov 2026 |
| The output blocks of the two Jobs in section 4 | Copied from the logs of the run on `a10g-small` | 29 Nov 2026 |
| The output block of the LLM in section 3 | Rebuilt from the saved replies of the second run. The terminal output was not kept, so the line with the total time is missing | 29 Nov 2026 |
| `hf jobs logs JOB_ID` | Run for all six Jobs | 29 Nov 2026 |
| `hf jobs ps -a` and `hf jobs cancel JOB_ID` | Not confirmed for this chapter. Taken from the help of the tool, version 2.4.0 | |
| Cancelling a waiting Job and starting it again on the other flavour | Not run as one sequence. Both Jobs were started on each flavour directly | 29 Nov 2026 |
| The setup in section 1 | The installation and the login were confirmed in the first walkthrough of chapter 1, where these steps stood before. Adding credits and the token permission were not run as a new user | 22 Nov 2026 |
| The hint for a token without access to Inference Providers | Not yet run | |
| The cost of about 20 cents | Computed: about 12 cents for the two Jobs, from the recorded run times on `a10g-small` and the listed price, plus 1 to 10 cents for the LLM. Not read from the billing page | 29 Nov 2026 |
| `--steps 50` and `--steps 200` | Not run with this script. The numbers come from test runs with the same settings on 27 November | 27 Nov 2026 |
| The waits in Note 3 | Read from the record that Hugging Face keeps for every Job, with the Python library, for all 30 Jobs | 29 Nov 2026 |
| `hf jobs inspect JOB_ID --no-truncate` | Not confirmed in this form. `hf jobs inspect JOB_ID` was run and showed the column DURATIONS cut off, with a hint to this option | 29 Nov 2026 |
| The wait does not count against `--timeout` | Seen once: a Job with a limit of 30 minutes waited 29 minutes, ran for 5.5 minutes and completed | 29 Nov 2026 |
