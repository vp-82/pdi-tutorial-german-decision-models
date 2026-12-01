# Chapter 0: A decision model, trained in four minutes

> [!NOTE]
> **At the end of this chapter**
> - You have trained a small decision model on a rented GPU, in about four minutes.
> - Three systems have decided the same 100 court cases: the hosted LLM, and the small decision
>   model before and after its training.
> - You have three counts for the area of law and the baseline next to them.
> - You can explain why the speeding case is public law.

## What this is about

This chapter comes before the explanations. You run three commands and get one result: a
decision model with 0.8 billion parameters, trained for four minutes, decides Swiss court cases
as well as an LLM that is about 35 times larger.

That result is the idea of this tutorial: decision models work, and in certain scenarios they
make more sense than a full LLM. The later chapters explain each part of the result and show
where it holds.

A decision model does not write an answer. It gives a probability to every allowed answer.

Three systems decide the same 100 court cases:

| System | What it returns | Size | Where it runs |
| --- | --- | --- | --- |
| The hosted LLM, Gemma 4 31B | Text. It is an LLM and writes its answer | 31 billion parameters | At an inference provider |
| The small decision model, Qwen3.5 0.8B, untrained | A probability for every allowed answer | 0.8 billion parameters | On a rented GPU, in Job 1 |
| The small decision model after four minutes of training | A probability for every allowed answer | 0.8 billion parameters | On a rented GPU, in Job 2 |

If Hugging Face is new to you, [Hugging Face in brief](hugging-face-in-brief.md) shows on one
page what the platform is and where Jobs and Inference Providers belong in it.

## The case

A court case is the facts section of a Swiss court decision, in German. Every court case gets
two questions:

| Question | Name in the data | Allowed answers |
| --- | --- | --- |
| Which area of law does the court case belong to? | `law_area` | `public_law`, `civil_law`, `penal_law`, `social_law` |
| Does the court approve the appeal? | `approved` | yes or no |

The steps of this chapter follow the first question. The second question shows whether the
result carries over to another question. Every script prints a count for both questions, in the
lines `area of law` and `appeal approved`. The last section comes back to the second one.

The scripts print one of the 100 court cases as an example:

| | |
| --- | --- |
| The text starts with | "Sachverhalt: A. A._ überschritt am 17. August 2014 in Piotta als Führer eines Motorfahrzeugs bei einem Überholmanöver die zugelassene Geschwindigkeit von 80 km/h nach Abzug der Sicherheitsmarge um 44 km/h." |
| In English | A driver overtakes in Piotta and exceeds the limit of 80 km/h by 44 km/h |
| Correct answers | `law_area`: `public_law`. `approved`: no |

Decide for yourself which area of law you would have picked. Step 6 comes back to this court
case.

The court cases come from a public dataset,
[vaclavpechtor/swiss-german-decisions](https://huggingface.co/datasets/vaclavpechtor/swiss-german-decisions).
Chapter 2 shows how it was built. None of the 100 court cases is used for the training.

## What runs when

| Step | You | Job 1: the small decision model, untrained | Job 2: the small decision model, trained |
| --- | --- | --- | --- |
| 2 | start both Jobs | waits for a GPU, then decides the 100 court cases | waits for a GPU, then trains for four minutes and decides the 100 court cases |
| 3 | send the 100 court cases to the hosted LLM, which writes text and is not a decision model | runs, under 2 minutes in all | runs, under 6 minutes in all |
| 4 and 5 | read the two logs | is finished | is finished |
| 6 | put the three counts side by side | | |

## The map

```mermaid
flowchart LR
    D[("swiss-german-decisions<br/>dataset on the Hub")]
    D -->|"100 court cases"| J1["Job 1, step 2<br/>teaser_before.py"]
    D -->|"800 and 100 court cases"| J2["Job 2, step 2<br/>teaser_train.py"]
    D -->|"100 court cases"| S["teaser_llm.py, step 3<br/>on your computer"]
    S -->|"100 requests"| L["hosted LLM<br/>Gemma 4 31B"]
    J1 -->|"prints"| L1["log of Job 1<br/>read in step 4"]
    J2 -->|"prints"| L2["log of Job 2<br/>read in step 5"]
    S -->|"saves"| F["build/teaser/llm.json<br/>step 3"]
```

## Before you start

| | |
| --- | --- |
| **You need** | A Hugging Face account, [uv](https://docs.astral.sh/uv/) and this repository on your computer. Step 1 gets it |
| **Cost** | About 20 cents of credits |
| **Waits** | In our runs each Job started within 16 seconds. Job 1 then ran for under 2 minutes, Job 2 for under 6 |
| **Downloads** | None on your computer |
| **Scripts** | [`scripts/teaser_before.py`](scripts/teaser_before.py) and [`scripts/teaser_train.py`](scripts/teaser_train.py) run on the rented GPU. [`scripts/teaser_llm.py`](scripts/teaser_llm.py) runs on your computer |
| **Hugging Face service** | Jobs, Inference Providers |
| **Decision-model essential** | A probability for every allowed answer, and what a few minutes of training change |

Run every command from the root of this repository. That is the folder that step 1 creates.

## 1. Set up the account and the command line tool

> [!NOTE]
> **In this step**
> - **Goal:** this repository is on your computer, and your computer can start Jobs and call
>   Inference Providers under your account.
> - **You do:** create an account, add credits and create an access token. Then get this
>   repository and log in.

**In the browser**

1. Create an account at [huggingface.co/join](https://huggingface.co/join) if you do not have
   one.
2. Add credits at [huggingface.co/settings/billing](https://huggingface.co/settings/billing).
   Jobs are paid from them. This chapter needs about 20 cents.
3. Create an access token at
   [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). Give it write
   access to your own repos, which chapter 2 needs, and tick "Make calls to Inference
   Providers".

**Commands**

Get this repository and change into its folder. Every command of this tutorial is typed there:

```bash
git clone https://github.com/vp-82/pdi-tutorial-german-decision-models.git
cd pdi-tutorial-german-decision-models
```

Install the command line tool:

```bash
uv tool install huggingface_hub
hf --version
```

Log in with the access token and check:

```bash
hf auth login
hf auth whoami
```

**In the output**

- **Must appear:** the line `Cloning into 'pdi-tutorial-german-decision-models'...` after
  `git clone`, a version number after `hf --version`, and your user name after `hf auth whoami`.
- **May differ:** the version number. It was `2.4.0` when this chapter was written.
- **Stop if:** `hf auth whoami` prints `Error: Not logged in.` Then run `hf auth login` again.

> [!IMPORTANT]
> **Check yourself**
> - [ ] [huggingface.co/settings/billing](https://huggingface.co/settings/billing) → your
>   balance is above zero.
> - [ ] [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) → your access
>   token → "Make calls to Inference Providers" is ticked.
> - [ ] The terminal → `hf auth whoami` prints your user name.
> - [ ] The terminal → `ls` lists `README.md` and the folder `scripts`.

**What it means**

The access token is stored on your computer. Never commit it to a repository. The later chapters
build on this setup.

## 2. Start the two Jobs

> [!NOTE]
> **In this step**
> - **Goal:** two Jobs run on a rented GPU. Job 1 decides the 100 court cases with the untrained
>   small decision model. **Job 2 trains the small decision model and decides the same 100 court
>   cases.**
> - **You do:** run two commands and keep the id that each of them prints.
> - **Wait:** none for the commands. In our runs the Jobs started within 16 seconds and were
>   finished after 2 and 6 minutes.

**Commands**

Type both commands in the folder of this repository:

```bash
hf jobs uv run --detach --flavor a10g-small --timeout 30m scripts/teaser_before.py
hf jobs uv run --detach --flavor a10g-small --timeout 30m scripts/teaser_train.py
```

> [!WARNING]
> **Waiting for a GPU**
>
> A Job does not start at once. Its first status is Scheduling: the Job is accepted and waits
> for a free machine of the flavor that you asked for.
>
> | Question | Answer |
> | --- | --- |
> | How long does it take? | On the A10G of this chapter each of our four Jobs started within 16 seconds. On the cheaper L4 we waited between 4 seconds and 29 minutes with one or two Jobs, and up to two hours with six at once |
> | What does it cost? | Nothing. A Job costs money only while it is starting or running, according to the [pricing page for Jobs](https://huggingface.co/docs/hub/jobs-pricing) |
> | Where do you see it? | `hf jobs ps` lists your waiting and running Jobs. In the browser, [huggingface.co/settings/jobs](https://huggingface.co/settings/jobs) lists them too, and the page of each Job shows the same status |
> | Does the wait use up the time limit? | No. One of our Jobs waited 29 minutes with a limit of 30 and still ran to the end |
> | What if it takes too long? | After ten minutes, cancel the Job with `hf jobs cancel JOB_ID`. Start it again with `--flavor l4x1` in place of `--flavor a10g-small` |
> | Can you pay for a faster start? | We found no plan and no setting for that. The list of hardware does not show which flavor is free |

**While you wait**

Go on with step 3. A Job that was started with `--detach` needs neither your terminal nor your
computer.

**In the output**

- **Must appear:** each command prints the id of its Job and a link to the page of the Job.
- **May differ:** the ids.
- **Stop if:** a Job still has the status Scheduling after ten minutes. The box above says what
  to do then.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → two ids, one per command. Note which id belongs to Job 1.
> - [ ] The page of each Job, at the link that its command printed → a status: Scheduling at
>   first, then Running. The link has the form `https://huggingface.co/jobs/YOUR_NAME/JOB_ID`.
> - [ ] [huggingface.co/settings/jobs](https://huggingface.co/settings/jobs) → both Jobs stand
>   in the list.

**What it means**

A [Job](https://huggingface.co/docs/huggingface_hub/guides/jobs) is a script, a flavor and a
time limit. Hugging Face starts a machine, runs the script and stops the machine.

| Part of the command | What it does |
| --- | --- |
| `--flavor a10g-small` | Picks the hardware: one Nvidia A10G with 24 GB of GPU memory, at $1.00 per hour |
| `--timeout 30m` | Stops a Job after 30 minutes of running, whatever happens. That caps the cost of one Job at 50 cents |
| `--detach` | Returns at once. Without it the command stays open and prints the log as it grows |
| no `--secrets` | The Jobs get no access token. Everything they read is public, and they upload nothing |

| Job | Script | What it does |
| --- | --- | --- |
| Job 1 | [`teaser_before.py`](scripts/teaser_before.py) | Loads the small decision model as it is and lets it decide the 100 court cases. It trains nothing |
| Job 2 | [`teaser_train.py`](scripts/teaser_train.py) | Trains the same model on 800 other court cases with their correct answers, in 100 training steps of 8 court cases. Then it decides the same 100 court cases |

The training of Job 2 is called fine-tuning: the model keeps its weights, and a small set of
added parameters is trained for the task.

<details>
<summary>What are these GPUs?</summary>

| Flavor | GPU | On the market since | GPU memory | Price per hour |
| --- | --- | --- | --- | --- |
| `t4-small` | Nvidia T4 | 2018 | 16 GB | $0.40 |
| `l4x1` | Nvidia L4 | 2023 | 24 GB | $0.80 |
| `a10g-small` | Nvidia A10G | 2021 | 24 GB | $1.00 |
| `a10g-large` | Nvidia A10G | 2021 | 24 GB | $1.50 |

The T4 and the L4 are small cards that need little power and were built for running models. The
L4 is the successor of the T4. The A10G is a larger card of the generation in between, a variant
of the Nvidia A10 that was made for Amazon's cloud. All three are far below the GPUs that large
models are trained on. For this chapter that does not matter, because the training peaks at 3.2
GB of GPU memory.

`a10g-large` is the same GPU in a machine with more processor cores and 46 GB of main memory in
place of 15. Chapters 3 and 4 use it, because their models are ten times larger.

The prices are those that `hf jobs hardware` listed on 29 November 2026.

</details>

<details>
<summary>Which waits did we record?</summary>

Hugging Face records for every Job how long it had the status Scheduling. The table shows the
waits of all 30 Jobs that were run for this tutorial up to chapter 0, read on 29 November 2026.

| When, in UTC | Jobs started together | Flavor | Wait in Scheduling |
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

The row of 10:43 is a probe: three tiny Jobs that only print the time, started while the Job
with the wait of 29 minutes was still waiting. The last row shows the two Jobs of this chapter
on the A10G.

Many Jobs at once wait longer. Each of the five Jobs that did not ask for an L4 started within
16 seconds, twice while an L4 Job was still waiting. Five samples on two days are an indication
and no more.

</details>

## 3. Ask the hosted LLM

> [!NOTE]
> **In this step**
> - **Goal:** the hosted LLM has decided the same 100 court cases, and its replies are in a
>   file.
> - **You do:** run one script on your computer while the Jobs run.
> - **Wait:** about 2 minutes.

**Commands**

[`scripts/teaser_llm.py`](scripts/teaser_llm.py) runs on your computer:

```bash
uv run scripts/teaser_llm.py
```

**In the output**

The lines to look for, from our second run. One line with the total time is missing, because the
terminal output of that run was not kept.

```text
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

- **Must appear:** the line `===== TEASER RESULT =====`, the line
  `google/gemma-4-31B-it, hosted` and a count for `area of law`.
- **May differ:** the count for `area of law`. It was 90 in our first run and 92 in the second.
- **Stop if:** the script stops with an error 403. Your access token may then not call Inference
  Providers. The table "If something goes wrong" says what to do.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → the block `TEASER RESULT` → your count for `area of law`. Write it down.
> - [ ] `build/teaser/llm.json` exists on your computer.

**What it means**

The hosted LLM does not run on a GPU of yours. [Inference
Providers](https://huggingface.co/docs/inference-providers/index) routes each request to a
company that serves the model, and Hugging Face bills you per token. The script sends the same
100 court cases and asks for the answers as JSON.

The 100 court cases are about 128,000 tokens. That costs between 1 and 10 cents, depending on
the provider, and is paid from your credits. What an account includes changes often, and the
[pricing page](https://huggingface.co/docs/inference-providers/pricing) has the current state.

## 4. Read the log of Job 1

> [!NOTE]
> **In this step**
> - **Goal:** you know how many of the 100 court cases the untrained small decision model
>   decides right.
> - **You do:** check that Job 1 is finished and read the end of its log.

**Commands**

Put the id of Job 1 in the place of `JOB_ID`:

```bash
hf jobs ps -a
hf jobs logs JOB_ID
```

**In the output**

The result is at the end of the log, after more than 50 lines of package downloads and a few
warnings. The end of the log of Job 1, from our run on `a10g-small`:

```text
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

- **Must appear:** the line `===== TEASER RESULT =====`, the line
  `unsloth/Qwen3.5-0.8B, untrained, on NVIDIA A10G` and the line `===== END =====`.
- **May differ:** the seconds per court case, and a probability in its last digit. The count for
  `area of law` was 63 in each of our three runs.
- **Stop if:** the log ends without `===== END =====`. Then the Job has failed or has reached
  its time limit. Read its last lines.

> [!IMPORTANT]
> **Check yourself**
> - [ ] `hf jobs ps -a` → the row of Job 1 shows that it has ended.
> - [ ] The log → the block `TEASER RESULT` → your count for `area of law`. Write it down.
> - [ ] The log → the example → which answer has the highest probability?

**What it means**

```text
    area of law       penal_law 0.91 | public_law 0.05 | civil_law 0.04 | social_law 0.00  ->  penal_law   (correct: public_law)
```

Every allowed answer has a probability, and together the probabilities are 1. The answer of the
model stands after the arrow. It is the allowed answer with the highest probability. The hosted
LLM returns something else: one answer as text, and next to it a confidence that it writes
itself.

<details>
<summary>Why is the untrained model measured in a Job of its own?</summary>

Job 1 and Job 2 read the small decision model in two ways. Job 1 reads it through the `decision`
pipeline of Transformers, which compares how strongly the model leans toward each allowed
answer. Job 2 uses Unsloth. Unsloth gives the model a decision head, a small new output layer,
and trains it together with an adapter.

The new head knows nothing before the training. In a probe on 26 November 2026 the model had 12
of 100 areas of law right when it was read through that head before the training, on 100 other
court cases. We read this as the effect of the untrained head and have not tested it further.
For this reason Job 1 measures the untrained model, and Job 2 does not measure it at its start.

</details>

## 5. Read the log of Job 2

> [!NOTE]
> **In this step**
> - **Goal:** you know what four minutes of training changed.
> - **You do:** read the log of Job 2: first the training, then the result.

**Commands**

Put the id of Job 2 in the place of `JOB_ID`:

```bash
hf jobs logs JOB_ID
```

**In the output**

Job 2 first prints the training, one line every 25 training steps. Between these lines the log
also shows a banner of Unsloth, which is left out here.

```text
Training: 100 steps of 8 court cases, 800 cases from the split train
    38 million of 891 million parameters are trained
    step  25 of 100, loss 0.717, 2.1 minutes
    step  50 of 100, loss 0.500, 2.7 minutes
    step  75 of 100, loss 0.452, 3.3 minutes
    step 100 of 100, loss 0.384, 3.9 minutes
```

The end of the log of Job 2:

```text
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

- **Must appear:** the line `38 million of 891 million parameters are trained`, four lines that
  start with `step`, and the block `TEASER RESULT`.
- **May differ:** the count for `area of law`. It was 93, 92 and 93 in our three runs. The
  minutes differ too.
- **Stop if:** the log ends without `===== END =====`. Read its last lines, as in step 4.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The log → the four lines that start with `step` → the loss falls from line to line.
> - [ ] The log → the block `TEASER RESULT` → your count for `area of law`. Write it down.
> - [ ] The log → the example → the probability of `public_law`, next to the one from step 4.

**What it means**

The loss says how far the answers of the model are from the correct answers, on the court cases
that it is training on. The loss falls, so the model is learning. The training changes 38
million of 891 million parameters and takes four minutes on one GPU. Job 2 ran for under six
minutes in all, which is about 9 cents.

## 6. Compare the three systems

> [!NOTE]
> **In this step**
> - **Goal:** your three counts stand next to each other and next to the baseline.
> - **You do:** fill in the counts from steps 3, 4 and 5 and read the example again.

**Starting point**

The counts of our runs. The last row is the baseline: a system that always answers `social_law`
is right in 52 of the 100 court cases.

| System | Area of law right | The speeding case, correct: `public_law` |
| --- | --- | --- |
| The hosted LLM, 31 billion parameters | 92 of 100 | `public_law`, and it writes a confidence of 1.0 |
| The small decision model, untrained | 63 of 100 | `penal_law` with a probability of 0.91 |
| The small decision model after four minutes of training | 93 of 100 | `public_law` with a probability of 0.99 |
| Always the same answer, `social_law` | 52 of 100 | |

Your counts can differ by a court case or two. In our three runs the trained small decision
model had 93, 92 and 93 right. The hosted LLM had 90 and 92 in two runs.

> [!IMPORTANT]
> **Check yourself**
> - [ ] Your three counts for `area of law` stand next to ours.
> - [ ] Each count is compared with the baseline of 52.
> - [ ] You have an explanation for why the speeding case is public law. The answer is below.

**What it means**

> [!TIP]
> **The result**
>
> After four minutes of training on 800 court cases, the small decision model with 0.8 billion
> parameters is level with the hosted LLM with 31 billion parameters.

That holds for this question and these 100 court cases. On 500 court cases, measured before this
chapter was written, the hosted LLM had 460 right and three training runs had 459 to 461.

<details>
<summary>Why is the speeding case public law?</summary>

A driver overtakes at 44 km/h above the limit. Many readers would say criminal law, and so does
the untrained small decision model, with 0.91 for `penal_law`.

The text goes on. The driver was already convicted for the speeding, and that conviction was
criminal law. This appeal is about something else: the road traffic office withdrew his licence,
and he contests that decision. A dispute with an authority about its decision is public law. One
act led to two proceedings.

After four minutes of training the small decision model gives 0.99 to `public_law`.

</details>

<details>
<summary>What did the training teach the small decision model?</summary>

Before the training the small decision model almost never answers `public_law`: 13 times in 500
court cases, where 161 would be right. After the training it gives that answer about 160 times.
The model already read German before the training. The training mainly taught it where public
law begins.

</details>

## What you have now

| Thing | Where | State |
| --- | --- | --- |
| Job 1 and Job 2 | Their pages on the Hub | Finished. Each log ends with a block `TEASER RESULT` |
| The trained small decision model | The machine of Job 2 | Gone. The machine was stopped, and its files with it. Chapter 5 will train the model for longer and publish it |
| The replies of the hosted LLM | `build/teaser/llm.json` on your computer | 100 replies |
| Your credits | [huggingface.co/settings/billing](https://huggingface.co/settings/billing) | About 20 cents less |

## What the result depends on

The result holds for one question and 100 court cases. The later chapters look at what it
depends on.

| It depends on | What this chapter leaves open | Chapter |
| --- | --- | --- |
| The question | On the second question, in the line `appeal approved`, all three systems have 76 or 77 of 100 right. That is the baseline, because 77 of the 100 appeals were dismissed. The result does not carry over to this question, and the training changed nothing here | 4 |
| The number of cases in the test | One court case is one point of 100, and the counts move from run to run | 4 |
| What a probability is worth | The trained small decision model gave 0.99 to its answer and was right. Whether its answers with 0.99 are right 99 times out of 100 is a separate question, called calibration. The hosted LLM wrote 1.0, and that number is text like the rest of its reply | 3 and 4 |
| How a model decides without training | The untrained small decision model has 63 of 100 right. Always the same answer has 52. This chapter does not show how a model gets above the baseline without any training | 1 and 3 |
| What else the system has to do | The small decision model was trained for these two questions. The hosted LLM can be asked anything | 5, not written yet |
| How many cases you have | A GPU is paid per minute, an LLM per token | 3 and 4 |

## Exercises

**Exercise 1: train for half as long or twice as long**

Add `--steps 50` or `--steps 200` to the command of Job 2. How does the count for the area of
law change?

<details>
<summary>What we measured</summary>

In test runs with the same settings on 500 court cases, 50 training steps gave 86.0%, 100
training steps gave 92.0% and 200 training steps gave 93.6%.

</details>

**Exercise 2: ask the hosted LLM again**

Run `scripts/teaser_llm.py` a second time. Do the counts move?

<details>
<summary>What we measured</summary>

In our two runs the count for the area of law was 90 and then 92 of 100.

</details>

**Exercise 3: the cheaper GPU**

Start the two Jobs with `--flavor l4x1`. Do the counts change, and how long do the Jobs wait?
`hf jobs inspect JOB_ID --no-truncate` shows the wait, in the column DURATIONS.

<details>
<summary>What we measured</summary>

| | `l4x1` | `a10g-small` |
| --- | --- | --- |
| Job 1, area of law right | 63 of 100, twice | 63 of 100 |
| Job 2, area of law right | 93 and 92 of 100 | 93 of 100 |
| The speeding case before and after | `penal_law` 0.90, `public_law` 0.99 | `penal_law` 0.91, `public_law` 0.99 |
| Training, seconds per training step | 2.46 | 2.35 |
| Job 1, seconds per court case | 0.45 | 0.53 |
| Both Jobs, run time | 7 minutes | 7.5 minutes |
| Both Jobs, cost | about 9 cents | about 12 cents |
| Wait in Scheduling | 1 to 29 minutes | 4 and 11 seconds |

The A10G is not faster here. One reason may be that its flavor comes with 4 processor cores
where `l4x1` has 8.

</details>

**Exercise 4: the confidence that the hosted LLM writes**

Open `build/teaser/llm.json` and look at the confidence that the hosted LLM writes for the
question `approved`. Which values does it use?

<details>
<summary>What we measured</summary>

In our second run the hosted LLM answered "no" in 99 of the 100 replies. Next to its answer it
wrote 0.0 in 39 replies, 0.8 in 27, 0.5 in 16, 1.0 in 9, 0.9 in 6 and 0.7 in 3.

</details>

## If something goes wrong

| Step | Symptom | Cause | What to do |
| --- | --- | --- | --- |
| 1 | `hf auth whoami` prints `Error: Not logged in.` | No access token is stored on your computer | Run `hf auth login` again |
| 2 | A Job still has the status Scheduling after ten minutes | No machine of the flavor is free | `hf jobs cancel JOB_ID`, then start the Job again with `--flavor l4x1` |
| 3 | The script stops with an error 403 | Your access token may not call Inference Providers | Open [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), edit the access token and tick "Make calls to Inference Providers" |
| 4, 5 | The log says "You are sending unauthenticated requests to the HF Hub." | Intended. The Jobs carry no access token | Nothing |
| 4, 5 | The log says "`causal_conv1d_fn` is falling back to its reference PyTorch implementation." | A faster kernel is not installed. The message itself says that the result is correct and only slower | Nothing |
| 4 | The log says "You seem to be using the pipelines sequentially on GPU." | Job 1 decides one court case after the other. That is slower than batches and simpler to read | Nothing |
| 4, 5 | The log ends without `===== END =====` | The Job has failed or has reached its time limit | Read the last lines of the log. Start the Job again |

The warnings were observed on 29 November 2026. Job 2 ran with Unsloth 2026.11.12 and
Transformers 5.17.0.

## Tested

| Step | Status | Date |
| --- | --- | --- |
| `scripts/teaser_before.py` as a Job on `a10g-small` | Run once. 63 of 100 | 29 Nov 2026 |
| `scripts/teaser_train.py` as a Job on `a10g-small` | Run once. 93 of 100 | 29 Nov 2026 |
| Both Jobs on `l4x1` | Run twice. 63 of 100 both times, then 93 and 92 of 100 | 29 Nov 2026 |
| `scripts/teaser_llm.py` | Run twice, with the provider chosen automatically. 90 and 92 of 100 | 29 Nov 2026 |
| The output blocks of the two Jobs in steps 4 and 5 | Copied from the logs of the run on `a10g-small` | 29 Nov 2026 |
| The output block of the hosted LLM in step 3 | Rebuilt from the saved replies of the second run. The terminal output was not kept, so the line with the total time is missing | 29 Nov 2026 |
| The wait of about 2 minutes in step 3 | Not measured as a whole. The 100 requests of the second run took 93 seconds together | 29 Nov 2026 |
| `hf jobs logs JOB_ID` | Run for all six Jobs | 29 Nov 2026 |
| `hf jobs ps`, `hf jobs ps -a` and `hf jobs cancel JOB_ID` | Not confirmed for this chapter. Taken from the help of the tool, version 2.4.0 | |
| The status names on the page of a Job | Scheduling was seen on the page. Running is taken from the record that Hugging Face keeps for a Job | 29 Nov 2026 |
| Cancelling a waiting Job and starting it again on the other flavor | Not run as one sequence. Both Jobs were started on each flavor directly | 29 Nov 2026 |
| `git clone` and `cd` in step 1 | Run once on the test machine, in a session with access to the repository, which is private for now. `ls` then listed `README.md` and `scripts` | 30 Nov 2026 |
| The list of Jobs at `huggingface.co/settings/jobs` | Opened by Václav while logged in. The address works | 1 Dec 2026 |
| The form of the link to a Job | Taken from the documentation of `hf jobs inspect` | 30 Nov 2026 |
| The setup in step 1 | The installation and the login were confirmed in the first walkthrough of chapter 1, where these steps stood before. Adding credits and the permission of the access token were not run as a new user | 22 Nov 2026 |
| The checks on the billing page and on the page of the access token | Not yet run | |
| The hint for an access token without the permission for Inference Providers | Not yet run | |
| The cost of about 20 cents | Computed: about 12 cents for the two Jobs, from the recorded run times on `a10g-small` and the listed price, plus 1 to 10 cents for the hosted LLM. Not read from the billing page | 29 Nov 2026 |
| `--steps 50` and `--steps 200` | Not run with this script. The numbers come from test runs with the same settings on 27 November | 27 Nov 2026 |
| The written confidences in exercise 4 | Counted in the saved replies of the second run | 29 Nov 2026 |
| The recorded waits | Read from the record that Hugging Face keeps for every Job, with the Python library, for all 30 Jobs | 29 Nov 2026 |
| `hf jobs inspect JOB_ID --no-truncate` | Not confirmed in this form. `hf jobs inspect JOB_ID` was run and showed the column DURATIONS cut off, with a hint to this option | 29 Nov 2026 |
| The wait does not count against `--timeout` | Seen once: a Job with a limit of 30 minutes waited 29 minutes, ran for 5.5 minutes and completed | 29 Nov 2026 |
