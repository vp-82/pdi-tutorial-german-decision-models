# Style of the chapters

This file is for everyone who writes or revises a chapter, also for Claude. A reader who only
works through a chapter does not need it. Chapter 3 is the template. Chapter 4 shows the two
tables that define the systems and the concepts of a chapter.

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
| Box "At the end of this chapter" | three to five results that can be checked. The first one says what the reader did and starts with "You have". No result starts with a script or a file. |
| What this is about | the problem, the idea of the chapter, what is built. At most five short paragraphs. Tables define what the text then uses: the systems of the chapter and its concepts. |
| The case | only if the chapter rests on an example: who asks, which answer comes back, and one example from the raw text to the result. Tables, and at most two graphics. |
| What runs when | only if things run side by side: a table, step by strand. The head of a column names its system. A cell says what happens there: `still runs`, `is finished`. |
| The map | one Mermaid diagram of the artefacts, each with the step in which it is created |
| Before you start | a table: what you need, cost, waits, downloads, the scripts of the chapter. Every script is a link, and the row says where each one runs. Under the table stands: "Run every command from the root of this repository." |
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

### What a chapter owes its reader

Václav read chapters 0 to 4 one by one. These rules are what his questions had in common.
`MAKING-OF.md` tells how each one came up.

| Rule | In the chapter | Where it was missing |
|---|---|---|
| Define before use. | A name such as "way 1" and a concept such as calibration are defined in the chapter before the text uses them, also when an earlier chapter defined them. "What this is about" has a table of the systems, with a column that says which one is a decision model, and a table of the concepts, with the step that teaches each. | Chapter 4 spoke of ways 2 and 3 above the table that defined them, and it used calibration long before the step that explains it. |
| Say why these models. | When a chapter uses another model than the chapter before, "What this is about" says why. | Chapter 3 changed from the small decision model to Strands Decider without a word. |
| Give the reason of the lesson. | The text says why the reader does something. How the project came to it stands in `MAKING-OF.md`. | Chapter 0 asked two questions per court case and did not say what the second one is for. |
| The steps follow the lesson. | They do not follow the order of our first run. A precaution of ours, such as a trial before a long Job, is a collapsed note. A cost far below 20 dollars does not count against the experience of the reader. | Chapter 4 had four steps to get the answers, and two of them only protected about 2 dollars. |
| The reader runs everything. | Published results are for comparison and for optional parts. | |
| No number without an introduction. | A number in a later section stood earlier in the chapter, or it is explained where it stands. | Chapter 0 named 76 and 77 only in its last table. |
| An explanation matches the script. | A sentence on a measure is read against the function that computes it. | Chapter 4 explained the gap in a way that did not give the numbers of its own table. |
| The result is set apart. | The one result of the chapter stands in a box "The result", and each essential in a box "Essential". Section 3 has the rules. | The result of chapter 0 stood in running text. |

## 2. Structure of a step

The blocks always come in this order and always have these names. A block marked "if needed" is
left out when it has nothing to say.

| Block | Form | Content |
|---|---|---|
| **In this step** | box `[!NOTE]` | three lines: **Goal**, **You do**, and if needed **Wait** |
| **Starting point** | paragraph or table, if needed | what the step builds on, when that is not the step before |
| **In the browser**, **In the editor** | numbered list, if needed | what to open and what to look for, when the step works on a page of the Hub or on a file |
| **Commands** | code block `bash` | what to type, with placeholders such as `YOUR_NAME` and `JOB_ID`. The sentence before the block names the script as a link and says where it runs. |
| **While you wait** | one paragraph, if needed | directly after the command that starts the wait. What to do in that time. The first Job of a chapter links the list of Jobs. |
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

### Links

| What | Its link |
|---|---|
| a script | ``[`scripts/score.py`](scripts/score.py)``, in "Before you start" and in the sentence before its command |
| the first Job of a chapter | the list of Jobs, `https://huggingface.co/settings/jobs`, in "While you wait" |
| what a step uploads | its address with `YOUR_NAME`, and a link that finds it, such as a search of the Hub for its name |
| a term that the chapter uses and does not teach | a source at its first use: a page of the Hugging Face docs if there is one, then other documentation, then Wikipedia |
| a measure | its usual name with a source: Wilson score interval, Brier score |
| a price that the chapter needs | the date of the price, and the page with the current one |

Every new link is opened before the commit, and "Tested" says so. An excerpt in a search result
is no proof of what a page says. Twice in the reviews the excerpt was older than the page.

### A step with a notebook

A marimo notebook does not run its cells when it opens, and it shows the output of the last
session. A step with a notebook therefore always has the same parts. The last step of chapter 4
is the example.

- **Starting point** links step 6 of chapter 1, which explains marimo and its yellow ▷.
- **You do** says "run all its cells".
- **Must appear** says that the cells have not run yet.
- The first item of **Check yourself** is the button that runs all cells, with what appears
  then.
- "If something goes wrong" has a row on cells that show no output, or an old one.
- The first cell of the notebook says: run all cells every time you open this notebook.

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
| A word that points back has its noun close by. | This chapter measures both. What it depends on. The hosted LLM answers the other 900 requests. | This chapter measures the accuracy and the calibration. What the result depends on. The hosted LLM answers the 900 requests that are left. |
| Say what happens, not what it is like. | a chat model that is read as a decision model | a chat model, used through the `decision` pipeline without any training for decisions |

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
| way 1, way 2, way 3 | the three systems of chapters 3 and 4, in this order: the hosted LLM, the plain model, Strands Decider | |
| system | anything that returns a decision: an LLM, a chat model through the pipeline, a decision model. The word for general statements | "a way", when no particular one of the three is meant |
| specialist | a decision model that was trained for the questions of one task: the small decision model | |
| generalist | a decision model that takes any typed question: Strands Decider | |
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
| the first walkthrough | the first run of a chapter by Václav, on his account | |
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
  the size of diagrams and the names in the column "Not" of section 6. It also checks the links
  to the scripts, to the list of Jobs and to the notebook step of chapter 1, and the sentence on
  where to run the commands.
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
- [ ] Every name and every concept is defined in the chapter before its first use.
- [ ] Every sentence on a measure was read against the script that computes it.
- [ ] Every new link was opened.
- [ ] All Mermaid diagrams render on GitHub.
- [ ] The step numbers in the map, in "What runs when", in "If something goes wrong", in
  "Tested" and in the docstrings of the scripts are right.
- [ ] `MAKING-OF.md` has an entry for this pull request.
