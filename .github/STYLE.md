# Style of the chapters

This file is for everyone who writes or revises a chapter, also for Claude. A reader who only
works through a chapter does not need it. Chapter 3 is the template.

The rules come from `.github/STIL.md` in
[vp-82/daeng-hs26-gcp](https://github.com/vp-82/daeng-hs26-gcp), the style guide of a German
course. The text here is English. And the readers type the commands
themselves, so a step has no prompt for a coding agent.

The readers know Python and git. They have not used Hugging Face Jobs or a rented GPU. They read
the text next to the terminal, often only in parts. The text therefore has to work when it is
skimmed. A reader who looks only at the boxes, the tables and the code blocks gets through the
chapter.

## 1. Structure of a chapter

| Section | Content |
|---|---|
| Box "At the end of this chapter" | three to five results that can be checked |
| What this is about | the problem, the idea of the chapter, what is built. At most five short paragraphs. |
| The case | only if the chapter rests on an example: who asks, which answer comes back, and one example from the raw text to the result. Tables, and at most two graphics. |
| What runs when | only if things run side by side: a table, step by strand |
| The map | one Mermaid diagram of the artefacts, each with the step in which it is created |
| Before you start | a table: what you need, cost, waits, downloads, the scripts of the chapter |
| Steps | numbered, each built as in section 2 |
| What you have now | the state at the end, as lists and tables |
| What the result depends on | a table. It answers the question of the tutorial for this chapter: where does a decision model do the work of an LLM? |
| Exercises | one task each. An answer that we measured is collapsed below the task. |
| If something goes wrong | a table: Step, Symptom, Cause, What to do |
| Tested | a table: which step was run, how, and on which date |

A step has one topic. A step that does two things is split (6a, 6b), so that the numbers of the
other steps stay. The heading names the topic as a noun or as an activity: "Start the two Jobs",
"Cost per 1,000 court cases".

"What the result depends on" and "Tested" have no counterpart in the German guide. They belong
to this tutorial. The first one carries its idea through the chapters. The second one says for
every step whether anyone has run it.

## 2. Structure of a step

The blocks always come in this order and always have these names. A block marked "if needed" is
left out when it has nothing to say.

| Block | Form | Content |
|---|---|---|
| **In this step** | box `[!NOTE]` | three lines: **Goal**, **You do**, and if needed **Wait** |
| **Starting point** | paragraph or table, if needed | what the step builds on, when that is not the step before |
| **In the browser**, **In the editor** | numbered list, if needed | what to open and what to look for, when the step works on a page of the Hub or on a file |
| **Commands** | code block `bash` | what to type, with placeholders such as `YOUR_NAME` and `JOB_ID` |
| **While you wait** | one paragraph, if needed | directly after the command that starts the wait. What to do in that time. |
| **In the output** | code block and list | the lines to look for, copied from a run. Then **Must appear**, **May differ**, **Stop if** |
| **Check yourself** | box `[!IMPORTANT]` with a checklist | always the last block before "What it means" |
| **What it means** | short prose or a table, if needed | one insight, two to six sentences. More depth goes into `<details>`. The result of a chapter may stand first, in a box **The result**. |

Template:

````markdown
## 3. Start the Job for ways 2 and 3

> [!NOTE]
> **In this step**
> - **Goal:** ...
> - **You do:** ...
> - **Wait:** ...

**Commands**

```bash
...
```

**While you wait**

...

**In the output**

```text
...
```

- **Must appear:** ...
- **May differ:** ...
- **Stop if:** ...

> [!IMPORTANT]
> **Check yourself**
> - [ ] The page of the Job → status: `Completed`.

**What it means**

...
````

### In the output

A log is long, and no two runs print the same. The block therefore names what the reader can
hold on to.

- **Must appear:** two to four things that prove that the step worked. The best ones are literal
  strings from the output (`All checks passed.`, `===== TEASER RESULT =====`, `done`), because
  they do not change from run to run. They come from a run of our own and are not invented.
- **May differ:** what is different from run to run and still in order, with the values of our
  runs. A case that needs a second attempt stands here, with what to do.
- **Stop if:** how to see that the step costs money or time without a result: a Job that does
  not start, an error that repeats, a log that ends without its last line.

The code block shows the lines that the chapter reads, copied from a run and never typed by
hand. Its first use in a chapter says which run it is. If the program changes what it prints,
the block changes too.

If a step asks questions about a page or a table, the block is a table: question, expected
answer.

### Check yourself

A script prints a summary, and a summary can be wrong. Every step therefore ends with what the
reader sees with their own eyes.

- Every item is a box `- [ ]`. It names the place and what is to be seen there: a link to the
  Hub or a file, a path with `→`, then the finding.
- This box is the only place for checks in a step. A chapter has no list "Done when" at its end.
- If the Hub shows nothing, the list checks a file on the computer or a line of the output.
- How to do something on the Hub is explained once, where it first occurs. After that the text
  says "as in step 2".

## 3. Boxes

GitHub knows five boxes. The title stands in bold in the first line. Every box has exactly one
job.

| Box | Title in the first line | Job |
|---|---|---|
| `[!NOTE]` | **In this step**, **At the end of this chapter** | orientation |
| `[!IMPORTANT]` | **Check yourself** | a check by hand |
| `[!WARNING]` | **Waiting for a GPU** | a wait or a cost that the screen does not announce. Only where the reader meets it first. |
| `[!WARNING]` | **Prices and plans change** | once, in the README. A chapter names no price of a subscription and no free allowance. It links to the pricing page. |
| `[!TIP]` | **The result** | the one result that a chapter is built around. At most once in a chapter, inside "What it means". |
| `[!TIP]` | **Essential** | what the row "Decision-model essential" of the chapter names, at the place that teaches it. At most three in a chapter. A term that the chapter only uses gets a link and no box. |
| `[!CAUTION]` | | not used |

A step has at most two boxes, and the warning, the result or an essential if needed. More boxes
no longer set anything apart.

`<details>` is for everything that is not needed to work through the chapter: the reason behind
a command, a comparison with another run, the answer to an exercise, the commands for a special
case. The summary is a question or names the special case.

## 4. Tables, lists, graphics

Choose the form first, then write.

| The content is | Form |
|---|---|
| three or more things of the same kind | list |
| an order | numbered list |
| things with the same properties (option, what it does, what it costs) | table |
| a comparison (before and after, one way and another) | table with one column per side |
| a course of events with waits | table: step, what runs, where you see it |
| values that are expected in a result | table: where, expected value |
| a reason, an insight | prose |

Rules for graphics:

- A graphic shows a relation that a table does not show: a flow, a loop, a border. Three text
  boxes next to each other are a table.
- A graphic holds labels and no sentences. What needs an explanation stands in the text or in a
  table next to it.
- Every graphic works with the example of the chapter, with real names and numbers.
- One arrow per relation. The label sits on the arrow.
- A thing has the same name in the graphic, in the text and in the code.
- Mermaid first, because GitHub renders it and everyone can change it.
- At most twelve nodes. More than that are two graphics.

## 5. Language

The text gives instructions and explains. It does not argue like an essay and does not look for
a punchline.

| Rule | Not like this | But like this |
|---|---|---|
| A sentence has a verb and one statement. | Lower is better. Nothing is trained. | A lower score is better. Job 1 trains nothing. |
| Say what is. A contrast stands only where a mix-up is likely. | The model did not learn German, it learned where public law begins. | The training taught the model where public law begins. |
| No punchline at the end of a paragraph. | That is the point. That is the price. | Delete the sentence. The paragraph ends with its last statement. |
| Show the structure, do not announce it. | This chapter adds three conditions. Look at four things: | a table with three rows, a numbered list |
| A heading names a topic. | A probability that is measured is not automatically a good one | The confidence as delivered |
| Take verbs literally. | the floor is reached, the hosted LLM wins 32 to 6, a GPU pays off | the accuracy is the same at a lower cost, the hosted LLM is right in 32 of these cases, a GPU is cheaper when it is busy |
| Spell out, do not compress. | No GPU, no Job, a few cents. | The hosted LLM needs no GPU and no Job, and seven cases cost a few cents. |
| Name who acts. | The answers are then pushed. | The Job pushes the answers to your repo. |

Further rules:

- Address the reader as "you". "We" stands only for what the authors ran or measured.
- British spelling: licence, labelled. Names from a tool stay as the tool writes them, also in
  prose: flavor.
- The text has no semicolon. Where one would stand, there is a full stop or a clause with
  because, so that or
  which.
- At most one sentence to remember per step, and only if it sums up what the step explained
  before.
- Waits stand in the text, because the reader plans with them. A time target for a step or a
  chapter does not.
- Numbers that occur in several places agree. Before the commit, read all counts, minutes and
  costs against each other once.

## 6. Terms

A term from the Hub, from a tool or from the code stays as it is written there. Nothing is
renamed for the sake of variety.

- **One thing has one name.** It is the same in the text, in the graphic, in the code and in the
  table.
- **Two things have two names.** If a word could mean two things in this tutorial, each gets its
  own name, and the text keeps it.
- **Identifiers stand in code font and exactly as in the code:** `law_area`, `approved`,
  `a10g-large`. The text speaks of the question `approved` and of the outcome.
- **Names from the Hub stand as the Hub shows them:** the status Scheduling, the tab "Files and
  versions". If the code has another name for the same thing, the name of the Hub follows once
  in brackets: config (the viewer says "Subset").
- What a program prints is quoted literally. A name in a quoted output is not changed to fit
  this table.

| Name | It means | Not |
|---|---|---|
| decision model | a model that returns a probability for every allowed answer | |
| LLM | a language model that writes text | |
| the hosted LLM | Gemma 4 31B, reached through Inference Providers. Way 1 in chapters 3 and 4 | hosted model, large LLM |
| chat model | a model that was trained for conversation and not for decisions | |
| the plain model | the chat model Gemma 4 E4B, read through the `decision` pipeline. Way 2 | plain chat model |
| Strands Decider | the decision model built on Gemma 4 E4B. Way 3 | "the decision model" for this one model |
| the small decision model | Qwen3.5 0.8B in chapter 0. Job 1 reads it untrained through the `decision` pipeline, Job 2 trains it with a decision head | the small model, in chapter 0 |
| court case | one row of the config `swiss_de`: the facts of a Swiss court decision | case, when a court case is meant |
| message | one of the five messages to a municipal administration | |
| case | anything that is sent for a decision: a court case or a message | |
| area of law, outcome | the two questions about a court case, `law_area` and `approved` | the first question, the second question |
| correct answer | the answer that the dataset holds in `gold` | label |
| baseline | the share that "always the same answer" gets right | majority baseline |
| allowed answer | an answer that a question permits: an option, a level, or yes and no | |
| option | an allowed answer of a `choice` question | |
| probability | the number that a model gives to one allowed answer | |
| confidence | the probability of the answer that a system chose. For the hosted LLM: the number that it writes next to its answer | |
| calibration | how well a confidence matches the share of right answers | |
| the split `calibration` | the 500 court cases of 2016 and 2017 | the calibration set |
| config | one part of a dataset repo with its own splits: `swiss_de`, `pipeline` | subset |
| repo | a repository on the Hub: the dataset, the answers repo | |
| this repository | the git repository of the tutorial | |
| Job | one run of a script on rented hardware at Hugging Face | job |
| flavor | the hardware of a Job, as `--flavor` names it: `a10g-large` | flavour, kind of hardware |
| GPU | the graphics card of a flavor: L4, A10G | |
| machine | the rented computer that a Job runs on | |
| your computer | the computer on which you type the commands | your machine, your laptop |
| the test machine | the computer on which we ran a command before the first walkthrough. Only in "Tested" | |
| access token | the secret that `hf auth login` stores | token |
| tokens | the units in which a provider counts text | |
| step | a numbered part of a chapter | section |
| training step | one update of the model during training | step |

## 7. Form of the file

- Prose is wrapped hard at 96 characters. `python .github/check_style.py --wrap FILE` does it.
  Table rows, headings and code blocks may be longer.
- Links to the Hub stand in the text, as a Markdown link to the page, then the path with `→`.
- Placeholders in commands: `YOUR_NAME`, `JOB_ID`. A block that is meant to be pasted as a whole
  has no placeholder that a reader could overlook.
- A command stands in the chapter exactly as it was run. A tested script is changed only when
  the chapter needs it, and then "Tested" says so.
- Every script declares its own dependencies. The chapters need no setup beyond `uv`.

## 8. Checklist before the commit

- [ ] `python .github/check_style.py` reports nothing to fix. It checks the sections of a
  chapter, the boxes and blocks of every step, the length of paragraphs and lines, semicolons,
  the size of diagrams and the names in the column "Not" of section 6.
- [ ] The lines under "Look at these" are read. They are patterns of section 5 that are often
  wrong and sometimes fine.
- [ ] Every step has **In this step** and **Check yourself**, in this spelling.
- [ ] Every command has a block **In the output**, unless it prints nothing.
- [ ] No paragraph has more than 90 words. A longer paragraph is a list or a table that nobody
  has built yet.
- [ ] Every string under **Must appear** was copied from a run.
- [ ] Every command in **Commands** was run. "Tested" says how and when, and it says which
  commands were not run.
- [ ] Numbers that occur in several places agree.
- [ ] All Mermaid diagrams render on GitHub.
- [ ] The step numbers in the map, in "What runs when", in "If something goes wrong" and in
  "Tested" are right.
