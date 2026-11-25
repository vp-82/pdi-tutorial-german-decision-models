# Chapter 3: Three ways to get a decision

| | |
| --- | --- |
| **Goal** | Send the same seven cases to three kinds of systems and see what comes back |
| **Hugging Face service** | Inference Providers, Jobs |
| **Decision-model essential** | Generated text, a readout from a chat model, a trained readout |
| **Cost** | About 10 cents |
| **Time** | About 30 minutes, of which 10 are waiting |
| **Downloads** | None on your machine |

Chapter 1 made a decision with a small model on your own machine. This chapter asks three stronger systems, and each of them works in a different way. The chapter does not measure which one is best. Seven cases cannot show that, and chapter 4 does it properly. What seven cases can show is the mechanism: what each way returns, and what can go wrong with it.

## 1. The three ways

| Way | The system | Where the model runs | What comes back |
| --- | --- | --- | --- |
| 1 | A large chat model, asked to answer in JSON. Here Gemma 4 31B | At an inference provider. Your script only sends requests | Text. Your script has to parse it and check it |
| 2 | A plain chat model, read through the Transformers `decision` pipeline. Here Gemma 4 E4B | On a GPU that you rent for a few minutes | A probability for every option |
| 3 | A decision model. Here Strands Decider v2 E4B | On the same rented GPU | A probability for every option |

Way 1 is what most teams do today: call a model through an API and ask for JSON.

Way 2 is what you saw in chapter 1. The pipeline shows the options to the model as A, B, C and reads how strongly the model leans toward each letter. The model writes nothing.

Way 3 uses a model that was trained for exactly this. Strands Decider v2 starts from the same Gemma 4 E4B as way 2. It was fine-tuned on 17.5 million decisions, and the output layer that generates text was replaced by a readout for answers. Its card says that about 96% of the training rows are English.

Ways 2 and 3 share one base model, so a difference between them comes from the training. Way 1 is a model several times larger.

All three get the same seven cases: the five messages from chapter 1, and two court cases from your dataset of chapter 2. The first appeal was approved, the second was dismissed.

## 2. Way 1: a hosted LLM writes JSON

The script runs on your machine. The model does not. [Inference Providers](https://huggingface.co/docs/inference-providers/index) routes your request to a company that serves the model, and Hugging Face bills you for it. Every account has monthly credits for this: 10 cents for a free account and 2 dollars with PRO, according to the [pricing page](https://huggingface.co/docs/inference-providers/pricing). This step uses a small part of that.

Look at the prompt first. Nothing is sent:

```bash
uv run scripts/three_ways_hosted.py --repo YOUR_NAME/swiss-german-decisions --dry-run
```

Expected output of the dry run, the second half:

```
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

The questions are the same as in chapter 1. What is new is the last part: the model is told how to write its answer, and it is asked how confident it is.

Now send the seven cases:

```bash
uv run scripts/three_ways_hosted.py --repo YOUR_NAME/swiss-german-decisions
```

For every case the script prints the reply, the answers it could use, every problem it found, the number of tokens and the time. It saves everything to `build/three_ways/hosted.json`.

If the script stops with an error 403, your token may not call Inference Providers. Open [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), edit the token and tick "Make calls to Inference Providers".

In the first walkthrough, the reply to message 1 was this:

````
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

And the script reported one problem with it:

```
stelle: 'tiefbauamt: Strassen, Beleuchtung, öffentlicher Raum' is not one of the allowed answers
```

Your replies can differ from these. A hosted model can answer differently from one day to the next, and from one provider to the next. Section 5 comes back to what this reply shows.

## 3. Ways 2 and 3: your first GPU Job

Both models need a GPU with 24 GB of memory. You rent one for a few minutes with a [Job](https://huggingface.co/docs/huggingface_hub/guides/jobs): a script, a kind of hardware and a time limit. Hugging Face starts a machine, runs the script and stops the machine.

Jobs are paid from the credits on your account. Add some at [huggingface.co/settings/billing](https://huggingface.co/settings/billing) before you start. This chapter needs a few cents.

The hardware that matters here, as `hf jobs hardware` listed it on 24 November 2026:

| Flavour | GPU | GPU memory | Price per hour |
| --- | --- | --- | --- |
| `l4x1` | Nvidia L4 | 24 GB | $0.80 |
| `a10g-large` | Nvidia A10G | 24 GB | $1.50 |
| `l40sx1` | Nvidia L40S | 48 GB | $1.80 |

Start the Job:

```bash
hf jobs uv run --flavor l4x1 --timeout 30m --secrets HF_TOKEN \
    scripts/three_ways_gpu.py --repo YOUR_NAME/swiss-german-decisions
```

What the parts mean:

- **`--flavor l4x1`** picks the hardware. Without it the Job runs on a small CPU machine.
- **`--timeout 30m`** stops the Job after 30 minutes, whatever happens. On an L4 that caps the cost at 40 cents. Always set it.
- **`--secrets HF_TOKEN`** passes your token to the Job in encrypted form. The Job needs it if your dataset is private.
- **`--repo`** after the script name goes to the script, not to the Job.

What happens next:

1. The command uploads the script to a private bucket named `jobs-artifacts` in your account. A Job receives only this one file. Then it prints the id of the Job and a link to its page.
2. The Job shows the status Scheduling until a machine is free. This wait is not billed. According to the [pricing page for Jobs](https://huggingface.co/docs/hub/jobs-pricing), a Job costs money only while it is starting or running.
3. The logs appear in your terminal. Each model is downloaded, loaded and asked the seven cases. Loading takes one to two minutes per model, and for that time the log is silent.
4. The Job ends with the line `done`.

If the Job is still in Scheduling after ten minutes, no L4 is free. Cancel it with `hf jobs cancel JOB_ID` and start it again with `--flavor a10g-large`. See Note 4.

In the first walkthrough the Job ran on an L4 and took under four minutes, which is about 5 cents. For each model it ends with a summary line:

```
RESULT_JSON:{"way": "pipeline", "summary": true, "model": "google/gemma-4-E4B-it", "load_seconds": 75, "gpu": "NVIDIA L4", "gpu_memory_peak_gb": 16.0}
RESULT_JSON:{"way": "strands", "summary": true, "model": "StrandsAgents/strands-decider-E4B-gemma4-v2-2611", "load_seconds": 96, "gpu": "NVIDIA L4", "gpu_memory_peak_gb": 15.4}
```

The machine is gone when the Job ends, and so are its files. What remains is the log. The script therefore prints every result as one line of JSON, and the next step reads those lines.

## 4. Side by side

Save the log of the Job, then compare. The id of the Job is printed when it starts, and it is shown on the page of the Job.

```bash
mkdir -p build/three_ways
hf jobs logs JOB_ID > build/three_ways/job.log
uv run scripts/three_ways_compare.py
```

Expected output of `three_ways_compare.py`, shortened to three of the seven cases:

```
message 1: Seit drei Tagen ist die Strassenlaterne vor unserem Haus defekt. Abends ist es stockdunkel, und gestern ist ei ...
                          correct           way 1, hosted LLM             way 2, plain model            way 3, decision model
  stelle                  tiefbauamt        no usable answer *            tiefbauamt 1.00               tiefbauamt 1.00
  dringlichkeit           hoch              hoch (says 0.90)              hoch 1.00                     hoch 0.93
  beschwerde              nein              ja (says 0.90) *              ja 1.00 *                     ja 0.97 *

message 4: Unser Verein möchte am 14. Juni ein Quartierfest auf dem Schulhausplatz durchführen. Wo beantragen wir die Bew ...
                          correct           way 1, hosted LLM             way 2, plain model            way 3, decision model
  stelle                  bewilligungen     no usable answer *            bewilligungen 1.00            bewilligungen 1.00
  dringlichkeit           niedrig           mittel (says 0.80) *          hoch 0.73 *                   mittel 0.76 *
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
  seconds per message     1.14                          0.36                          0.15
  seconds per court case  1.08                          0.45                          0.23
  tokens per message      316 in, 75 out
  tokens per court case   772 in, 44 out
  replies with problems   3 of 7
```

The number after an answer is the probability that the system gave to it. For way 1 it is the confidence that the model wrote, which is why the output says "says".

## 5. How to read it

### Way 1 returns text, and text can be anything

The prompt asked for "one JSON object and nothing else". All seven replies came wrapped in a code block. The script expects that and cuts the JSON out.

In three of five messages the model answered `stelle` with the whole line of the option, for example `tiefbauamt: Strassen, Beleuchtung, öffentlicher Raum`. A person reads that as the right answer. A program that compares it with the list of options does not. For `steueramt` the same model wrote the bare name, twice.

Two repairs are on your side: cut the answer at the colon, or change the prompt. Both are code that you write for a failure you have already seen, and the next failure may look different. A third repair is on the side of the provider. The next section tries it.

Ways 2 and 3 cannot fail in this way. They never write an answer. They give a probability to each option that you sent, so the answer is always one of them.

### Can the model be forced to answer with an option?

Not by checking. A check runs after the reply is written, whether you write it by hand like `check_reply` or declare it with a library such as pydantic. It can reject a reply and ask again. It cannot prevent the reply.

What can prevent it is a constraint at the place where the model runs. You send a JSON schema that lists the allowed answers. At every step the server removes all tokens that would break the schema, before the model picks the next one. After `"tiefbauamt` only the closing quote is left, so the description cannot be written. This is called structured output or constrained decoding. Inference Providers hands the schema to the provider, see the [guide](https://huggingface.co/docs/inference-providers/guides/structured-output). Whether a provider enforces it is up to the provider. The list at [router.huggingface.co/v1/models](https://router.huggingface.co/v1/models) says for every provider of a model whether it supports structured output.

Try it. The prompt stays the same, only the schema is new:

```bash
uv run scripts/three_ways_hosted.py --repo YOUR_NAME/swiss-german-decisions --schema
uv run scripts/three_ways_compare.py --hosted build/three_ways/hosted_schema.json
```

Look at three things. Are the unusable answers gone? Did any answer change? What does the confidence on the court cases say now?

Expected output of `three_ways_hosted.py --schema`, shortened to three of the seven cases:

```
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

In the first walkthrough all seven replies followed the schema. The three unusable answers became `tiefbauamt`, `einwohnerdienste` and `bewilligungen`, and the code blocks around the replies were gone. No answer changed: the model decided as before and only wrote it down differently.

A schema repairs the form of an answer. It does not make a wrong answer right, and the confidence remains a number that the model writes.

With this step in between, the ways form a line:

| Step | What the model does | What you get |
| --- | --- | --- |
| Free text, way 1 | Writes whatever it writes | Text that you check afterwards |
| Constrained text, way 1 with a schema | Writes, but only what the schema allows | Always one of the options |
| Readout, way 2 | Writes nothing. Its scores for the options are read | A probability for every option |
| Trained readout, way 3 | Was trained to give these scores | A probability for every option |

Constrained text is close to way 2. If only four continuations are allowed, the model chooses among four options. Way 2 reads that choice directly instead of letting the model write it out.

### A confidence that is written is not a confidence that is measured

For the messages, way 1 wrote a confidence between 0.80 and 1.00 next to each answer. For both court cases, in the run without a schema, it answered "nein" with a confidence of 0.00. Does that mean "I am not sure at all", or "the chance of an approval is zero"? The reply does not say. The number is text like the rest, and the model chose its meaning case by case. The schema did not change that. In the run with a schema the model answered both court cases with "nein" again, this time with 0.00 for the first and 0.80 for the second.

This weakness is well known. A study of several LLMs found that they tend to be overconfident when they state a confidence, and that most stated values lie between 80% and 100%, in round steps ([Xiong et al., 2024](https://arxiv.org/abs/2306.13063)). The seven replies fit that picture: on the messages the model wrote 0.8, 0.9 and 1.0, and nothing else.

The probabilities of ways 2 and 3 are read from the model. They have one meaning, and for each question they add up to 1.

### A probability that is measured is not automatically a good one

Way 2 gave 1.00, rounded to two digits, to 16 of its 19 answers. That includes its answer to court case 1, which is wrong. A probability of 1.00 for a wrong answer is the worst case: nothing tells you to check it.

Way 3 gave 1.00 to 9 of 19 answers, and 0.92 to the wrong answer on court case 1. Whether these lower numbers are better numbers cannot be seen from seven cases. A system whose "90%" answers are right nine times out of ten is called calibrated. Chapter 4 measures that on 1,000 cases.

### When all three disagree with the correct answer

It happens in two places, for two different reasons.

- **Message 1, `beschwerde`.** The label says no, all three say yes. Is a report about a broken street lamp, with an injured neighbour, a complaint? The label is a judgment, made by whoever wrote the cases. When three systems agree against a label, look at the label again.
- **Court case 1, `approved`.** The court approved the appeal, all three say it did not. Here the correct answer is a fact. Predicting a court from the facts of a case is hard, and three of four appeals in the test split are dismissed. Chapter 4 shows whether any of the three beats the answer "always dismissed".

The urgency question shows the same in a smaller way. On messages 2 and 4 the label says `niedrig`, and no system agrees. It is also where ways 2 and 3 are least sure: on messages 2, 4 and 5 their probabilities lie between 0.53 and 0.81.

### What one decision takes

On the L4, the decision model needed 0.15 to 0.23 seconds per case, the plain model 0.36 to 0.45, the hosted model about 1.1.

The two kinds of cost behave differently:

- **A hosted model is paid per token.** A court case cost 772 tokens of input and 44 of output. The price per token depends on the provider. Nothing is paid while you send nothing.
- **A GPU is paid per minute.** It costs the same whether it decides, loads a model or waits. In this Job, loading the two models took longer than all decisions together.

For seven cases the hosted model is the cheaper and simpler way. For a million cases the picture changes. Chapter 4 gives numbers for 1,000.

## Done when

- [ ] `build/three_ways/hosted.json` exists and the script printed seven replies.
- [ ] The Job ended with `done` and its log is in `build/three_ways/job.log`.
- [ ] `scripts/three_ways_compare.py` shows three filled columns.
- [ ] You can say in one sentence what each of the three ways returns.
- [ ] You can explain why a confidence of 0.90 from way 1 is not the same as a probability of 0.90 from way 3.
- [ ] You can say what a JSON schema enforces, and what it does not.

## Extend it

- Repair way 1. Change `check_reply` in `scripts/three_ways_hosted.py` so that it accepts an answer like `tiefbauamt: Strassen, ...`, or change the prompt so that the model stops writing it. Run it again. Did a new problem appear?
- Run way 1 a second time, or with `--provider` and the name of one provider. Are the replies the same?
- Try a smaller hosted model with `--model`. The model page on the Hub shows which providers serve it.
- Change the order of the options in `QUESTIONS` in `scripts/three_ways_gpu.py` and run the Job again. In chapter 1 the small model changed its answer. Do these two?

## Notes

Observations that depend on the software version. They may no longer apply when you read this.

### Note 1: The one-line pipeline call fails for plain chat models

The Transformers documentation loads a decision model with `pipeline("decision", model="<id>")`. With a plain chat model this form fails. On a GPU with Gemma 4 E4B it stops with `RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x2560 and 4096x24)`. The script therefore loads the model first and hands it to the pipeline.

Observed on 24 November 2026 with Transformers 5.24.0.

### Note 2: Strands Decider needs its own package

Strands Decider carries the tag `decision-model`, but the Transformers pipeline does not load it. Version 2 fails with `KeyError: 'strands-chat'`, the name of its prompt format. Way 3 therefore uses the package `strands-decider`.

Observed on 24 November 2026 with Transformers 5.24.0 and strands-decider 0.4.0.

### Note 3: Why version 2, and what about version 1

Version 2 of Strands Decider came out on 17 November 2026. Version 1 is an adapter next to the base model, version 2 is one full model. Version 1 accepts prompts of up to 4,096 tokens and refuses longer ones. In the test split of the dataset, 33 of 1,000 court cases are longer. Version 2 accepts 32,768 tokens and takes every case.

The card of version 2 asks for a GPU with 40 GB. On these seven cases it used 15.4 GB. With the longest court case of the test split it used 20.7 GB.

### Note 4: No free L4

A Job waits in Scheduling until a machine of the chosen flavour is free. On 24 November 2026 an `l4x1` Job waited 15 minutes without starting. A Job later the same day did get an L4. `a10g-large` has the same GPU memory and costs $1.50 per hour instead of $0.80.

## Tested

| Step | Status | Date |
| --- | --- | --- |
| `scripts/three_ways_hosted.py --dry-run` | Run on the test machine | 24 Nov 2026 |
| `scripts/three_ways_hosted.py` | Confirmed in the first walkthrough, with Gemma 4 31B and the provider chosen automatically | 24 Nov 2026 |
| The checks on replies | Run on the test machine with seven made-up replies. Three real replies were rejected in the first walkthrough | 24 Nov 2026 |
| `scripts/three_ways_hosted.py --schema` | Confirmed in the first walkthrough, with the provider chosen automatically. All seven replies followed the schema | 24 Nov 2026 |
| The hint for a token without access to Inference Providers | Not yet run. The token of the first walkthrough worked as it was | |
| `scripts/three_ways_gpu.py` as a Job on `l4x1` | Confirmed in the first walkthrough, under four minutes | 24 Nov 2026 |
| The same Job on `a10g-large` | Not yet run. Both models ran on that flavour in an earlier test with other cases | |
| Way 2 on CPU with a small model in place of Gemma | Run on the test machine | 24 Nov 2026 |
| `hf jobs logs` into a file, then `scripts/three_ways_compare.py` | Confirmed in the first walkthrough | 24 Nov 2026 |
| The wording "no usable answer" in the comparison | Changed after the first walkthrough, where it read "no answer". The block in section 4 shows that run with the new wording | 24 Nov 2026 |
