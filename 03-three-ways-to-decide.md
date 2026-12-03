# Chapter 3: Three ways to get a decision

> [!NOTE]
> **At the end of this chapter**
> - You have sent the same seven cases to three systems: a hosted LLM, a chat model used through
>   the `decision` pipeline, and a decision model.
> - You have seen replies of the hosted LLM that a program cannot use, and what a JSON schema
>   repairs.
> - You have the answers of the three ways side by side, for every case.
> - You can say what each way returns, and why a written confidence of 0.90 is something else
>   than a probability of 0.90.

## What this is about

Chapter 0 put a decision model next to an LLM and compared how often each was right. This
chapter looks at how each of them gets to an answer.

Three systems get the same seven cases, and each works in a different way:

| Way | The system | How it gets to an answer | Where it runs | What comes back |
| --- | --- | --- | --- | --- |
| 1 | The hosted LLM, Gemma 4 31B. It is not a decision model | It is asked to answer in JSON and writes text. Most teams work this way today | At an inference provider | Text that your script has to parse and check |
| 2 | The plain model, Gemma 4 E4B. It is a chat model, trained to write text and used here without any training for decisions | The `decision` pipeline of Transformers shows the options to the model as A, B, C. It then looks at how strongly the model leans toward each letter as the next thing it would write, and turns that into probabilities. No answer text is produced, so there is nothing to parse | On a GPU that you rent for a few minutes | A probability for every option |
| 3 | Strands Decider v2 E4B, a decision model and a generalist that takes any typed question | It starts from the same Gemma 4 E4B. It was fine-tuned on 17.5 million decisions, and the output layer that generates text was replaced by a readout for answers, the head of [chapter 1](01-explore-the-hub.md#2-read-a-model-card). Its card says that about 96% of the training rows are English | On the same rented GPU | A probability for every option |

The decision model of this chapter is not the small decision model of chapter 0. That one was a
specialist: you trained it for two questions about court cases, and it was gone when its Job
ended. This chapter also asks other questions, so it needs a decision model that takes any typed
question. Strands Decider is such a generalist, and you read the card of its first version in
chapter 1. In a project of your own this is a choice: several specialists, or one generalist.

Ways 2 and 3 share one base model, so a difference between them comes from the training. The
hosted LLM of way 1 is about four times larger.

The chapter does not measure which way is best. Seven cases cannot show that, and chapter 4
measures it on 1,000 court cases. Seven cases can show the mechanism: what each way returns, and
what can go wrong with it.

## The case

The seven cases are the five messages of chapter 1 and two court cases from your dataset of
chapter 2. The court approved the first appeal and dismissed the second. A message has three
questions and a court case has two, so every way gives 19 answers.

Message 1, from the text to what comes back:

| | |
| --- | --- |
| The state | "Seit drei Tagen ist die Strassenlaterne vor unserem Haus defekt. Abends ist es stockdunkel, und gestern ist eine ältere Nachbarin gestürzt." |
| The questions | `stelle`, `dringlichkeit` and `beschwerde`, as in chapter 1 |
| Correct answers | `stelle`: `tiefbauamt`. `dringlichkeit`: `hoch`. `beschwerde`: `nein` |
| Way 1 returns | A JSON text with one answer and one written confidence per question |
| Ways 2 and 3 return | A probability for every option of every question |

## What runs when

| Step | You, on your computer | The hosted LLM, way 1 | The Job, with the plain model and the decision model |
| --- | --- | --- | --- |
| 1 and 2 | look at the prompt, then send the seven cases | answers seven requests, about one second each | |
| 3 | start the Job and leave the terminal open | | waits for a GPU, loads two models and decides the seven cases with each. It ran for under two minutes |
| 4 | save the log of the Job and compare | | is finished |
| 5 | send the seven cases again, with a schema | answers seven requests | |
| 6 to 8 | read the comparison | | |

## The map

```mermaid
flowchart LR
    D[("YOUR_NAME/swiss-german-decisions<br/>dataset on the Hub")]
    M["five messages<br/>in the scripts"]
    D -->|"two court cases"| H["three_ways_hosted.py<br/>steps 1, 2 and 5"]
    M -->|"five messages"| H
    H -->|"seven requests"| L["hosted LLM<br/>Gemma 4 31B"]
    H -->|"saves, step 2"| F1["build/three_ways/hosted.json"]
    H -->|"saves, step 5"| F2["build/three_ways/hosted_schema.json"]
    D -->|"two court cases"| J["Job: three_ways_gpu.py<br/>step 3"]
    M -->|"five messages"| J
    J -->|"hf jobs logs, step 4"| F3["build/three_ways/job.log"]
    F1 -->|"way 1"| C["three_ways_compare.py<br/>steps 4 and 5"]
    F2 -->|"way 1 with a schema"| C
    F3 -->|"ways 2 and 3"| C
```

## Before you start

| | |
| --- | --- |
| **You need** | Your dataset of [chapter 2](02-publish-the-dataset.md), and the setup and the credits of [chapter 0](00-teaser.md) |
| **Cost** | About 10 cents |
| **Waits** | In our run the Job of step 3 started after 11 seconds and ran for under two minutes |
| **Downloads** | None on your computer |
| **Scripts** | [`scripts/three_ways_hosted.py`](scripts/three_ways_hosted.py) and [`scripts/three_ways_compare.py`](scripts/three_ways_compare.py) run on your computer. [`scripts/three_ways_gpu.py`](scripts/three_ways_gpu.py) runs on the rented GPU |
| **Hugging Face service** | Inference Providers, Jobs |
| **Decision-model essential** | Generated text, a readout from a chat model, a trained readout |

Run every command from the root of this repository.

## 1. Look at the prompt of way 1

> [!NOTE]
> **In this step**
> - **Goal:** you know what the hosted LLM is asked.
> - **You do:** run the script with `--dry-run`. It prints the prompt and sends nothing.

**Commands**

[`scripts/three_ways_hosted.py`](scripts/three_ways_hosted.py) builds the prompt of way 1 on
your computer:

```bash
uv run scripts/three_ways_hosted.py --repo YOUR_NAME/swiss-german-decisions --dry-run
```

**In the output**

The second half of the output of the dry run:

```text
"stelle": Welche Stelle ist zuständig?
  Choose exactly one of these options:
  - einwohnerdienste: An- und Abmeldung, Ausweise, Wohnsitz
  - steueramt: Steuererklärung, Veranlagung, Steuerrechnungen
  - tiefbauamt: Strassen, Beleuchtung, öffentlicher Raum
  - bewilligungen: Veranstaltungen und Nutzung des öffentlichen Grunds

"dringlichkeit": Wie dringend ist das Anliegen?
  Choose exactly one of these levels, listed from lowest to highest:
  - niedrig
  - mittel
  - hoch

"beschwerde": Ist die Nachricht eine Beschwerde?
  Answer true or false.

Reply in this form, with your own values:
{"stelle": {"answer": "<one option>", "confidence": <number from 0 to 1>}, "dringlichkeit": {"answer": "<one level>", "confidence": <number from 0 to 1>}, "beschwerde": {"answer": <true or false>, "confidence": <number from 0 to 1>}}
```

- **Must appear:** the three questions with their allowed answers, and the line
  `Reply in this form, with your own values:`.
- **May differ:** nothing. The prompt is built from the script alone.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → the question `stelle` → four options, each with a description after the
>   colon.
> - [ ] The terminal → the last line → the form of the reply: one answer and one confidence per
>   question.

**What it means**

The questions are the same as in chapter 1. The last part is new: the prompt tells the hosted
LLM how to write its answer, and it asks how confident the hosted LLM is.

## 2. Send the seven cases to the hosted LLM

> [!NOTE]
> **In this step**
> - **Goal:** the seven replies of the hosted LLM are in a file, and you have seen which of them
>   the script cannot use.
> - **You do:** run the same script without `--dry-run`.
> - **Wait:** about one second per case.

**Commands**

```bash
uv run scripts/three_ways_hosted.py --repo YOUR_NAME/swiss-german-decisions
```

**In the output**

For every case the script prints the reply, the answers that it could use, every problem that it
found, the number of tokens and the time. The reply to message 1 in the first walkthrough:

````text
```json
{
  "stelle": {
    "answer": "tiefbauamt: Strassen, Beleuchtung, öffentlicher Raum",
    "confidence": 1.0
  },
  "dringlichkeit": {
    "answer": "hoch",
    "confidence": 0.9
  },
  "beschwerde": {
    "answer": true,
    "confidence": 0.9
  }
}
```
````

The script reported one problem with this reply:

```text
stelle: 'tiefbauamt: Strassen, Beleuchtung, öffentlicher Raum' is not one of the allowed answers
```

- **Must appear:** seven replies, and a last line that starts with `saved to`.
- **May differ:** the replies. A hosted LLM can answer differently from one day to the next, and
  from one provider to the next. In the first walkthrough three of the seven replies had a
  problem.
- **Stop if:** the script stops with an error 403. Your access token may then not call Inference
  Providers. The table "If something goes wrong" says what to do.

> [!IMPORTANT]
> **Check yourself**
> - [ ] `build/three_ways/hosted.json` exists on your computer.
> - [ ] The terminal → the reply to message 1 → what did the hosted LLM write as the answer to
>   `stelle`?
> - [ ] The terminal → count the replies for which the script reports a problem.

**What it means**

Way 1 returns text, and a text can hold anything. The prompt asked for "one JSON object and
nothing else". All seven replies came wrapped in a code block. The script expects that and cuts
the JSON out.

In three of the five messages the hosted LLM answered `stelle` with the whole line of the
option, for example `tiefbauamt: Strassen, Beleuchtung, öffentlicher Raum`. A person reads that
as the right answer. A program that compares it with the list of options does not. For
`steueramt` the same model wrote the bare name, twice.

You can repair this on your side: cut the answer at the colon, or change the prompt. Both
repairs are code that you write for a failure that you have already seen, and the next failure
may look different. A third repair is on the side of the provider. Step 5 tries it.

The script runs on your computer, and the model runs at a provider. [Inference
Providers](https://huggingface.co/docs/inference-providers/index) routes your request to a
company that serves the model, and Hugging Face bills you for it, from your credits. What an
account includes changes often, and the [pricing
page](https://huggingface.co/docs/inference-providers/pricing) has the current state.

## 3. Start the Job for ways 2 and 3

> [!NOTE]
> **In this step**
> - **Goal:** one Job has decided the seven cases with the plain model and with Strands Decider.
> - **You do:** start the Job and leave the terminal open until the log ends with `done`.
> - **Wait:** in our run the Job started after 11 seconds and ran for under two minutes.

**Commands**

The Job runs [`scripts/three_ways_gpu.py`](scripts/three_ways_gpu.py) on the rented GPU:

```bash
hf jobs uv run --flavor a10g-large --timeout 30m --secrets HF_TOKEN \
    scripts/three_ways_gpu.py --repo YOUR_NAME/swiss-german-decisions
```

**While you wait**

The command prints the id of the Job and a link to its page, and then the log. The list of your
Jobs is at [huggingface.co/settings/jobs](https://huggingface.co/settings/jobs). The Job
downloads each model, loads it and asks it the seven cases. While a model loads, the log is
silent. Read the table of the command parts below in that time.

**In the output**

For each model the log ends with a summary line. The two lines of our run on `a10g-large`:

```text
RESULT_JSON:{"way": "pipeline", "summary": true, "model": "google/gemma-4-E4B-it", "load_seconds": 29, "gpu": "NVIDIA A10G", "gpu_memory_peak_gb": 16.0}
RESULT_JSON:{"way": "strands", "summary": true, "model": "StrandsAgents/strands-decider-E4B-gemma4-v2-2611", "load_seconds": 19, "gpu": "NVIDIA A10G", "gpu_memory_peak_gb": 15.4}
```

- **Must appear:** one summary line with `"way": "pipeline"`, one with `"way": "strands"`, and
  the last line `done`.
- **May differ:** the value of `load_seconds`. On an L4 it was 75 and 96.
- **Stop if:** the Job still has the status Scheduling after ten minutes. Cancel it with
  `hf jobs cancel JOB_ID` and start it again with `--flavor l4x1`. The box in step 2 of [chapter
  0](00-teaser.md) explains the wait.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → the last line of the log is `done`.
> - [ ] The terminal → the two summary lines → the value of `gpu_memory_peak_gb` for each model.
> - [ ] The terminal → the id of the Job, near the start of the output. Step 4 needs it.

**What it means**

Both models need a GPU with 24 GB of memory. You rent one for a few minutes with a Job, as in
chapter 0. The Job of our run cost about 5 cents.

| Part of the command | What it does |
| --- | --- |
| `--flavor a10g-large` | Picks the hardware. Without it the Job runs on a small machine without a GPU |
| `--timeout 30m` | Stops the Job after 30 minutes, whatever happens. On this flavor that caps the cost at 75 cents. Always set it |
| `--secrets HF_TOKEN` | Passes your access token to the Job in encrypted form. The Job needs it if your dataset is private |
| `--repo` after the name of the script | Goes to the script. Everything before the name of the script goes to the Job |

The command uploads the script to a private
[bucket](https://huggingface.co/docs/hub/storage-buckets) named `jobs-artifacts` in your
account. A Job receives only this one file. The machine is gone when the Job ends, and so are
its files. The log remains. The script therefore prints every result as one line of JSON, and
step 4 reads those lines.

<details>
<summary>Why this flavor, and which other ones fit?</summary>

The hardware that fits, as `hf jobs hardware` listed it on 24 November 2026:

| Flavor | GPU | GPU memory | Price per hour |
| --- | --- | --- | --- |
| `l4x1` | Nvidia L4 | 24 GB | $0.80 |
| `a10g-large` | Nvidia A10G | 24 GB | $1.50 |
| `l40sx1` | Nvidia L40S | 48 GB | $1.80 |

Chapter 0 used the smaller `a10g-small`, which has 15 GB of main memory. Each of the two models
of this chapter has 16 GB of weights, so this chapter takes the flavor with 46 GB of main
memory. We did not try the smaller one.

`l4x1` has the same GPU memory and costs less. On 24 November 2026 an `l4x1` Job for this
chapter waited about 15 minutes without a start and was cancelled. Our four Jobs on `a10g-large`
each started within two minutes. The block "Which waits did we record?" in step 2 of chapter 0
lists every wait.

</details>

<details>
<summary>Why does the script load the plain model itself?</summary>

The Transformers documentation loads a decision model with `pipeline("decision", model="<id>")`.
With a chat model this form fails. On a GPU with Gemma 4 E4B it stops with
`RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x2560 and 4096x24)`. The script
therefore loads the model first and hands it to the pipeline.

This was observed on 24 November 2026 with Transformers 5.24.0.

</details>

<details>
<summary>Why does Strands Decider need its own package, and why version 2?</summary>

Strands Decider carries the tag `decision-model`, but the pipeline of Transformers does not load
it. Version 2 fails with `KeyError: 'strands-chat'`, the name of its prompt format. Way 3
therefore uses the package `strands-decider`. This was observed on 24 November 2026 with
Transformers 5.24.0 and strands-decider 0.4.0.

Version 2 came out on 17 November 2026. Version 1 is an
[adapter](01-explore-the-hub.md#2-read-a-model-card) next to the base model, version 2 is one
full model. Version 1 accepts prompts of up to 4,096 tokens and refuses longer ones. In the
split `test` of the dataset, 33 of 1,000 court cases are longer. Version 2 accepts 32,768 tokens
and takes every court case.

The card of version 2 asks for a GPU with 40 GB. On these seven cases it used 15.4 GB. With the
longest court case of the split `test` it used 20.7 GB.

</details>

## 4. Put the three ways side by side

> [!NOTE]
> **In this step**
> - **Goal:** for every case, one table shows the correct answers and the answers of the three
>   ways.
> - **You do:** save the log of the Job in a file and run the comparison.

**Commands**

[`scripts/three_ways_compare.py`](scripts/three_ways_compare.py) reads the log and the replies
on your computer. Put the id of the Job in the place of `JOB_ID`:

```bash
mkdir -p build/three_ways
hf jobs logs JOB_ID > build/three_ways/job.log
uv run scripts/three_ways_compare.py
```

**In the output**

Three of the seven cases. Ways 2 and 3 are from our run on `a10g-large`, way 1 is from the first
walkthrough:

```text
message 1: Seit drei Tagen ist die Strassenlaterne vor unserem Haus defekt. Abends ist es stockdunkel, und gestern ist ei ...
                          correct           way 1, hosted LLM             way 2, plain model            way 3, decision model
  stelle                  tiefbauamt        no usable answer *            tiefbauamt 1.00               tiefbauamt 1.00
  dringlichkeit           hoch              hoch (says 0.90)              hoch 1.00                     hoch 0.92
  beschwerde              nein              ja (says 0.90) *              ja 1.00 *                     ja 0.97 *

message 4: Unser Verein möchte am 14. Juni ein Quartierfest auf dem Schulhausplatz durchführen. Wo beantragen wir die Bew ...
                          correct           way 1, hosted LLM             way 2, plain model            way 3, decision model
  stelle                  bewilligungen     no usable answer *            bewilligungen 1.00            bewilligungen 1.00
  dringlichkeit           niedrig           mittel (says 0.80) *          hoch 0.73 *                   mittel 0.77 *
  beschwerde              nein              nein (says 1.00)              nein 1.00                     nein 1.00

court case 1: Sachverhalt: A. Mit Beschluss vom 15. März 2016 erteilte die Bausektion der Stadt Zürich der C._ AG die baurec ...
                          correct           way 1, hosted LLM             way 2, plain model            way 3, decision model
  law_area                public_law        public_law (says 1.00)        public_law 1.00               public_law 1.00
  approved                ja                nein (says 0.00) *            nein 1.00 *                   nein 0.92 *

  * differs from the correct answer

Models
  way 1, hosted LLM       google/gemma-4-31B-it
  way 2, plain model      google/gemma-4-E4B-it
  way 3, decision model   StrandsAgents/strands-decider-E4B-gemma4-v2-2611

What one decision takes
                          way 1, hosted LLM             way 2, plain model            way 3, decision model
  seconds per message     1.14                          0.42                          0.16
  seconds per court case  1.08                          0.51                          0.23
  tokens per message      316 in, 75 out
  tokens per court case   772 in, 44 out
  replies with problems   3 of 7
```

- **Must appear:** the column heads `way 1, hosted LLM`, `way 2, plain model` and
  `way 3, decision model`, and the line `* differs from the correct answer`.
- **May differ:** a probability of ways 2 and 3 in its last digit, and the replies of way 1.
- **Stop if:** the columns of ways 2 and 3 are empty. Then `build/three_ways/job.log` does not
  hold the log of a finished Job.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The terminal → every case has an answer in each of the three columns.
> - [ ] The terminal → count the stars of each way.
> - [ ] `build/three_ways/job.log` exists on your computer.

**What it means**

The number after an answer is the probability that the system gave to it. For way 1 it is the
confidence that the hosted LLM wrote, which is why the output says "says".

> [!TIP]
> **Essential**
>
> Ways 2 and 3 cannot return an answer outside the options. They never write an answer. They
> give a probability to each option that you sent, so the answer is always one of the options.

<details>
<summary>What changes when the Job runs on an L4?</summary>

The Job of this chapter first ran on an L4, on 24 November 2026, and on an A10G five days later.
The two runs agree on 37 of the 38 answers of ways 2 and 3. For message 2 the plain model said
`mittel` with 0.53 on the L4 and `hoch` with 0.53 on the A10G. Five other probabilities moved by
0.01 or 0.02.

The models and the cases are the same. The two GPUs do not compute in exactly the same way in
the last digits, and where two options are almost level that is enough to change the answer.
Chapter 4 looks at this on 1,000 court cases.

</details>

## 5. Ask way 1 again, with a schema

> [!NOTE]
> **In this step**
> - **Goal:** you know what a JSON schema enforces in a reply, and what it leaves as it is.
> - **You do:** send the seven cases again with `--schema` and run the comparison on the new
>   replies.

**Commands**

```bash
uv run scripts/three_ways_hosted.py --repo YOUR_NAME/swiss-german-decisions --schema
uv run scripts/three_ways_compare.py --hosted build/three_ways/hosted_schema.json
```

**In the output**

Three of the seven cases in the output of `three_ways_hosted.py --schema`, from the first
walkthrough:

```text
[message 1] Seit drei Tagen ist die Strassenlaterne vor unserem Haus defekt. Abends ist es stockdunkel, und gestern ist ei ...
    reply          {"stelle": {"answer": "tiefbauamt", "confidence": 1.0}, "dringlichkeit": {"answer": "hoch", "confidence": 0.9}, "beschwerde": {"answer": true, "confidence": 0.9 ...
    stelle         tiefbauamt, says 1.00   (correct: tiefbauamt)
    dringlichkeit  hoch, says 0.90   (correct: hoch)
    beschwerde     ja, says 0.90   (correct: nein)
    319 tokens in, 58 tokens out, 0.6 seconds

[court case 1] Sachverhalt: A. Mit Beschluss vom 15. März 2016 erteilte die Bausektion der Stadt Zürich der C._ AG die baurec ...
    reply          {"law_area": {"answer": "public_law", "confidence": 1.0}, "approved": {"answer": false, "confidence": 0.0}}
    law_area       public_law, says 1.00   (correct: public_law)
    approved       nein, says 0.00   (correct: ja)
        700 tokens in, 38 tokens out, 0.9 seconds

[court case 2] Sachverhalt: A. Das Regionalgericht Bern-Mittelland sprach X._ mit Urteil vom 29. November 2016 der üblen Nach ...
    reply          {"law_area": {"answer": "penal_law", "confidence": 1.0}, "approved": {"answer": false, "confidence": 0.8}}
    law_area       penal_law, says 1.00   (correct: penal_law)
    approved       nein, says 0.80   (correct: nein)
    845 tokens in, 39 tokens out, 0.6 seconds
```

- **Must appear:** seven replies that start with `{` and have no code block around them.
- **May differ:** the replies, as in step 2. In the first walkthrough all seven replies followed
  the schema.
- **Stop if:** a reply still holds an answer that is not allowed. Then the provider has not
  enforced the schema. Choose another provider with `--provider`.

> [!IMPORTANT]
> **Check yourself**
> - [ ] The second command → the column of way 1 → are the lines `no usable answer` gone?
> - [ ] Compare with step 4 → did an answer of way 1 change?
> - [ ] The terminal → the two court cases → which confidence did the hosted LLM write for
>   `approved` now?

**What it means**

In the first walkthrough the three unusable answers became `tiefbauamt`, `einwohnerdienste` and
`bewilligungen`, and the code blocks around the replies were gone. No answer changed. The hosted
LLM decided as before and wrote its decision down in another form.

A schema repairs the form of an answer. It does not make a wrong answer right, and the
confidence remains a number that the hosted LLM writes.

> [!TIP]
> **Essential**
>
> With this step in between, the ways form a line:
>
> | | What the model does | What you get |
> | --- | --- | --- |
> | Free text, way 1 | Writes whatever it writes | Text that you check afterwards |
> | Constrained text, way 1 with a schema | Writes only what the schema allows | Always one of the options |
> | Readout, way 2 | Writes nothing. Its scores for the options are read | A probability for every option |
> | Trained readout, way 3 | Was trained to give these scores | A probability for every option |

Constrained text is close to way 2. If only four continuations are allowed, the model chooses
among four options. Way 2 reads that choice directly and does not let the model write it out.

<details>
<summary>How does a schema force the answer, where a check cannot?</summary>

A check runs after the reply is written, whether you write the check by hand like `check_reply`
or declare it with a library such as pydantic. It can reject a reply and ask again. It cannot
prevent the reply.

A constraint at the place where the model runs can prevent it. You send a JSON schema that lists
the allowed answers. At every step the server removes all tokens that would break the schema,
before the model picks the next one. After `"tiefbauamt` only the closing quote is left, so the
description cannot be written. This is called structured output or constrained decoding.

Inference Providers hands the schema to the provider, see the
[guide](https://huggingface.co/docs/inference-providers/guides/structured-output). Whether a
provider enforces it is up to the provider. The list at
[router.huggingface.co/v1/models](https://router.huggingface.co/v1/models) says for every
provider of a model whether it supports structured output.

</details>

## 6. Read the confidence

> [!NOTE]
> **In this step**
> - **Goal:** you can say why a written confidence is something else than a probability that is
>   read from the model.
> - **You do:** read four numbers in the outputs of steps 4 and 5.

**Starting point**

The comparison of step 4 and the replies of steps 2 and 5. This step runs no command.

> [!IMPORTANT]
> **Check yourself**
> - [ ] Step 4 → way 2 → how many of its 19 answers have a probability of 1.00? In our run: 16.
> - [ ] Step 4 → way 3 → the same count. In our run: 9.
> - [ ] Step 4 → court case 1, `approved` → the probability that ways 2 and 3 give to their
>   wrong answer.
> - [ ] Steps 2 and 5 → the confidence that the hosted LLM wrote for `approved` on the two court
>   cases.

**What it means**

| Way | What we saw | What follows |
| --- | --- | --- |
| 1, without a schema | A confidence between 0.80 and 1.00 for the messages. For both court cases "nein" with a confidence of 0.00 | The number is text like the rest of the reply, and the hosted LLM chose its meaning case by case. 0.00 can mean "I am not sure at all" or "the chance of an approval is zero". The reply does not say which |
| 1, with a schema | "nein" for both court cases again, with 0.00 for the first and 0.80 for the second | The schema did not change the meaning of the number |
| 2 | 1.00, rounded to two digits, for 16 of its 19 answers. Among them is its answer to court case 1, which is wrong | A probability of 1.00 for a wrong answer is the worst case, because nothing tells you to check it |
| 3 | 1.00 for 9 of its 19 answers, and 0.92 for the wrong answer on court case 1 | Seven cases cannot show whether these lower numbers are better numbers |

> [!TIP]
> **Essential**
>
> A confidence that an LLM writes is text, and the LLM chooses its meaning. The probabilities of
> ways 2 and 3 are read from the model. They have one meaning, and for each question they add up
> to 1.

A system whose answers with 90% are right nine times out of ten is called calibrated. Chapter 4
measures that on 1,000 court cases.

<details>
<summary>Is the weakness of a written confidence known?</summary>

A study of several LLMs found that they tend to be overconfident when they state a confidence,
and that most stated values lie between 80% and 100%, in round steps ([Xiong et al.,
2024](https://arxiv.org/abs/2306.13063)). The seven replies fit that finding: on the messages
the hosted LLM wrote 0.8, 0.9 and 1.0, and nothing else.

</details>

## 7. Where all three ways miss the correct answer

> [!NOTE]
> **In this step**
> - **Goal:** you can tell a correct answer that is open to doubt from a question that is hard.
> - **You do:** look at three places in the comparison of step 4 where every way has a star.

**Starting point**

The comparison of step 4. This step runs no command.

> [!IMPORTANT]
> **Check yourself**
> - [ ] Step 4 → message 1 → `beschwerde` → all three ways have a star.
> - [ ] Step 4 → court case 1 → `approved` → all three ways have a star.
> - [ ] Step 4 → messages 2 and 4 → `dringlichkeit` → does any way give the correct answer?

**What it means**

| Where | Correct answer | The three ways | What follows |
| --- | --- | --- | --- |
| Message 1, `beschwerde` | `nein` | All answer `ja` | This correct answer is a judgment, made by whoever wrote the messages. Is a report about a broken street lamp, with an injured neighbour, a complaint? When three systems agree against a correct answer, look at the correct answer again |
| Court case 1, `approved` | `ja` | All answer `nein` | This correct answer is a fact. Predicting a court from the facts of a court case is hard, and three of four appeals in the split `test` are dismissed. Chapter 4 shows whether a way beats the answer "always dismissed" |
| Messages 2 and 4, `dringlichkeit` | `niedrig` | No way agrees | Here ways 2 and 3 are also least sure. On messages 2, 4 and 5 their probabilities lie between 0.53 and 0.81 |

## 8. Time and cost of one decision

> [!NOTE]
> **In this step**
> - **Goal:** you know how long one decision took with each way, and how the two kinds of cost
>   behave.
> - **You do:** read the last table of the comparison of step 4.

**Starting point**

The table "What one decision takes" at the end of the comparison of step 4. This step runs no
command.

> [!IMPORTANT]
> **Check yourself**
> - [ ] Step 4 → `seconds per court case` → your three values. Ours: 1.08, 0.51 and 0.23.
> - [ ] Step 4 → `tokens per court case` → your values. Ours: 772 in, 44 out.

**What it means**

On the A10G, Strands Decider needed 0.16 to 0.23 seconds per case, the plain model 0.42 to 0.51
and the hosted LLM about 1.1.

| | Paid per | What follows |
| --- | --- | --- |
| The hosted LLM | token | A court case cost 772 tokens of input and 44 of output. The price per token depends on the provider. You pay nothing while you send nothing |
| A rented GPU | minute | It costs the same whether it decides, loads a model or waits. In this Job, loading the two models took longer than all decisions together |

For seven cases the hosted LLM is the cheaper and simpler way. For a million cases that changes.
Chapter 4 gives numbers for 1,000.

## What you have now

| Thing | Where |
| --- | --- |
| The replies of way 1, without and with a schema | `build/three_ways/hosted.json` and `build/three_ways/hosted_schema.json` on your computer |
| The log of the Job with the answers of ways 2 and 3 | `build/three_ways/job.log` on your computer |
| The script that the Job ran | The private bucket `jobs-artifacts` in your account |
| Your credits | About 10 cents less |

## What the result depends on

| It depends on | What this chapter showed |
| --- | --- |
| What has to come back | If a program reads the answer, the answer has to be one of the options. A decision model cannot return anything else. An LLM needs a schema for that, and a provider that enforces it |
| Whether you need to know how sure the system is | A confidence that an LLM writes is text. The probabilities of ways 2 and 3 are measured. Chapter 4 measures whether they are also right |
| One generalist or several specialists | The small decision model of chapter 0 answers the two questions it was trained for. Strands Decider takes any typed question. This chapter does not measure which of the two fits a project better. [Chapter 5](05-train-and-publish.md) comes back to it |
| The number of cases | For seven cases the hosted LLM needs no GPU and no Job, and it costs a few cents. A rented GPU is cheaper per case only when it is busy |

## Exercises

We have not run these four exercises.

**Exercise 1: repair way 1**

Change `check_reply` in `scripts/three_ways_hosted.py` so that it accepts an answer like
`tiefbauamt: Strassen, ...`, or change the prompt so that the hosted LLM stops writing it. Run
the script again. Did a new problem appear?

**Exercise 2: ask twice**

Run way 1 a second time, or with `--provider` and the name of one provider. Are the replies the
same?

**Exercise 3: a smaller hosted LLM**

Try a smaller model with `--model`. The page of a model on the Hub shows which providers serve
it.

**Exercise 4: the order of the options**

Change the order of the options in `QUESTIONS` in `scripts/three_ways_gpu.py` and run the Job
again. In chapter 1 the small chat model changed its answer. Do these two models change theirs?

## If something goes wrong

| Step | Symptom | Cause | What to do |
| --- | --- | --- | --- |
| 2, 5 | The script stops with an error 403 | Your access token may not call Inference Providers | Open [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), edit the access token and tick "Make calls to Inference Providers" |
| 3 | The Job still has the status Scheduling after ten minutes | No machine of the flavor is free | `hf jobs cancel JOB_ID`, then start the Job again with `--flavor l4x1` |
| Your own code | `RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x2560 and 4096x24)` | `pipeline("decision", model="<id>")` was called with a chat model | Load the model first and hand it to the pipeline, as `scripts/three_ways_gpu.py` does |
| Your own code | `KeyError: 'strands-chat'` | The pipeline of Transformers does not load Strands Decider v2 | Use the package `strands-decider`, as `scripts/three_ways_gpu.py` does |

## Tested

| Step | Status | Date |
| --- | --- | --- |
| `scripts/three_ways_hosted.py --dry-run` | Run on the test machine | 24 Nov 2026 |
| `scripts/three_ways_hosted.py` | Confirmed in the first walkthrough, with Gemma 4 31B and the provider chosen automatically | 24 Nov 2026 |
| The checks on replies | Run on the test machine with seven made-up replies. Three real replies were rejected in the first walkthrough | 24 Nov 2026 |
| `scripts/three_ways_hosted.py --schema` | Confirmed in the first walkthrough, with the provider chosen automatically. All seven replies followed the schema | 24 Nov 2026 |
| The hint for an access token without the permission for Inference Providers | Not yet run. The access token of the first walkthrough worked as it was | |
| A provider that does not enforce the schema, and `--provider` | Not yet run | |
| `scripts/three_ways_gpu.py` as a Job on `l4x1` | Confirmed in the first walkthrough, under four minutes | 24 Nov 2026 |
| `scripts/three_ways_gpu.py` as a Job on `a10g-large` | Run once, under two minutes. The summary lines in step 3 and the block in step 4 show this run | 29 Nov 2026 |
| Way 2 without a GPU, with a small chat model in place of Gemma | Run on the test machine | 24 Nov 2026 |
| `hf jobs logs` into a file, then `scripts/three_ways_compare.py` | Confirmed in the first walkthrough. Run again on the test machine with the log of the A10G run and the replies of way 1 from the first walkthrough | 29 Nov 2026 |
| The wording "no usable answer" in the comparison | Changed after the first walkthrough, where it read "no answer". The block in step 4 shows that run with the new wording | 24 Nov 2026 |
| `hf jobs cancel JOB_ID` and a second start on `l4x1` | Not run as one sequence | |
| The list of Jobs at `huggingface.co/settings/jobs` | Opened by Václav while logged in. The address works | 1 Dec 2026 |
| The link to the documentation of buckets | Opened | 30 Nov 2026 |
