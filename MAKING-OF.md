# Making of

A record of how this walkthrough came about: what was generated, who tested what, and where testing by a person changed the result. It is raw material for a later article and may or may not be used.

One entry per event. New entries are added with each pull request.

## How the work is split

- **Claude** wrote all chapters, scripts and notebooks, and tested what runs on a CPU machine without a browser or an account.
- **Václav** decided scope, audience, naming and licence, and tested what needs a Hugging Face account, a browser or a reader's eyes.
- **Nobody has run yet:** anything that needs a GPU.

Every chapter ends with a "Tested" table that says who ran which step.

## 17 November 2026: the plan

- The starting point was a draft from an earlier AI session: spend about 100 US dollars on Hugging Face GPUs to compare decision models.
- The review found the facts sound and the aim off. The draft was a model benchmark. The stated goal was to learn the platform.
- Václav set the direction: Hugging Face leads, German is the differentiator, Swiss data comes first.
- Checking the draft against live sources corrected it twice:
  - The dataset planned as a neutral test, MASSIVE, had been used by the Strands model for calibration.
  - Transformers had gained a native decision pipeline on 10 November. The draft worked around it.

## 19 November 2026: chapters 1 and 2 are written

- Václav asked for a walkthrough that he could work through and correct, and then hand to a small group of students.
- The chapters are written one at a time. Open technical points in early chapters decide what later ones contain.
- Running the code while writing changed the design four times:
  - **The planned Swiss dataset no longer loads** with current libraries. Its successor holds both labels in one row, which made the dataset simpler than planned.
  - **The source file is not in random order.** Among its first 1,500 German rows, 12 percent lacked an area of law. Over the whole file it was 52 percent. Taking the first rows would have biased the sample.
  - **The one-line pipeline call from the official documentation ran out of memory** on the test machine.
  - **The pipeline accepts at most 26 options** from a plain chat model. MASSIVE has 60 intents, so a second, coarser question was added.

## 22 November 2026: the first walkthrough

Václav worked through both chapters. Each row is something he noticed and what it changed.

| What he noticed | What changed |
| --- | --- |
| He asked what an adapter is and what calibration means | A "Terms on the card" section in chapter 1 |
| He saw on the model page that other adapters are built on Strands | That chain became the example in the new section |
| The output said "(expected hoch)" next to a weighted average, and he asked how to read it | The label became "(correct: hoch)", and the calculation is shown |
| The note about a pitfall interrupted the first result | It moved to a "Notes" section, now a convention for every chapter |
| The playground Space had been paused by its owner | The section was removed. No step depends on someone else's Space |
| After the build script he looked for a line that only the check script prints | Every expected-output block names its command, and each script prints the next step |
| The dataset viewer said "available soon" after publishing | One sentence says that this is normal |
| Both chapters took half the estimated time | The estimates were halved |
| "There is no explanation with code snippets what the scripts actually do" | The three layers: chapters, scripts, notebooks. A marimo notebook for chapter 1 |
| In the notebook, most of the code was noise | All code is collapsed except two cells |
| Pressing "Decide" seemed to do nothing | A status box shows the time of the last decision |
| His marimo did not run dependent cells automatically | Automatic execution is pinned in the notebook header |

What Claude found while following up:

- The check script stayed silent when a dataset config was missing. This surfaced while looking into the mix-up of build and check.
- Reversing the order of the options changes the small model's answer. English instructions move its urgency score from 1.66 to 1.00. This surfaced while testing the notebook settings.
- The pipeline turns every question into a multiple-choice prompt with letters. That explains the limit of 26 options.
- The dataset Václav published is identical, row for row, to the build on the test machine.

## 23 and 24 November 2026: the repository

- Václav had published the dataset without editing its card, so the card still showed a placeholder repo name. The publish script now fills in the name itself.
- Decisions by Václav: an own repository, its name, Apache-2.0 for the code and CC BY 4.0 for the text, and co-author lines kept on Claude's commits.
- Claude could not create the repository. Its GitHub access covers existing repositories only. Václav created it, and Claude opened the first pull request.

## 24 November 2026: a probe before chapter 3

- Chapter 3 needs a GPU, and Claude's test machine has none. Instead of writing the chapter blind, Claude wrote a probe script. Václav runs it once on a paid Job and pastes the report back.
- While preparing the probe, Claude found that Strands Decider v2 had been released on 17 November, the day the plan was written. The plan named v1. The probe tries both versions.
- No chapter had looked at the length of the court cases so far. The longest one in the test split has 104,000 characters, more than v2 accepts by default. The probe runs three long cases.
- A new Transformers release appeared between two test runs. The probe passed on both.

## 24 November 2026: the probe result, and a smaller chapter 3

- The probe ran in under five minutes of GPU time. Claude had estimated 25. All three systems fit on 24 GB, including Strands v2, whose card asks for 40 GB.
- The probe reported 10 of 10 correct outcomes for every system. Claude checked the ten cases before passing that on: all ten are dismissals, so a system that always says "no" scores the same. The number was dropped.
- No L4 was free for 15 minutes. The run moved to an A10G, and the chapter will name a second flavour.
- Václav chose Strands v2, and one cut at 25,000 characters for all systems.
- Before Claude wrote chapter 3, Václav asked why the step matters at all. Half of it did not: a run over 100 rows had been planned when GPU time looked expensive. Chapter 3 shrank to seven cases and the mechanism. The numbers move to chapter 4.
- The scripts for chapter 3 come before its text. Two of the three ways cannot run on Claude's test machine, and a chapter that explains outputs nobody has seen would be guesswork.
- In the first run, the hosted model copied the whole line of an option into three of five answers, and Claude's check rejected them. The prompt lists the options as "name: description", which invites this. Both stay as they are. The chapter shows the failure instead of hiding it.
- All three systems disagreed with one of the labels that Claude had written for chapter 1. The label stays too, and the chapter asks who is right.
- Václav read "way 1, on your machine" as "the model runs on my machine". The chapter now says for each way where the script runs and where the model runs.
- Václav asked whether a library like pydantic could have forced the right answer. It cannot, but a schema enforced by the provider can. The answer became a section of the chapter, and it connects the first way to the second. His run with a schema confirmed it: the form was repaired, no answer changed, and the stated confidence still had no fixed meaning.
- The chapter 2 notebook was added the same day. It shows that the first 500 usable cases of a source file come from one court.

## 25 November 2026: chapter 4 starts with its scripts

- Václav kept chapter 4 to the German court cases. The comparison of German and English on a second dataset was dropped, so that the chapter does not carry two questions.
- As in chapter 3, the scripts come before the text. Claude tested the evaluation on CPU with a small model on 25 court cases, the hosted way with a made-up client, and the formulas of the scores on values with known results. No real answer of the three systems exists yet.
- The first full run fitted a temperature of exactly 10.00, the upper edge of the range Claude's script tried. Claude noticed the round number in Václav's output, widened the range and found 13.01. The script now says when a fit lands on an edge.
- The answers repo is public, so Claude could read the results from the Hub. Václav no longer had to paste them.
- The result was not the one the plan had hoped for. On the outcome of an appeal no way beats "always dismissed", and the decision model is not more accurate than the plain model it is built on. The chapter says so.
- Claude had written that the result was "not the one the plan hoped for". Václav answered with a better frame: the same accuracy at lower cost is the floor, better accuracy is the ceiling. By that measure the decision model reaches the floor against the plain model. The chapter now uses his frame.
- He also asked how much smaller the decision model is. It is not smaller at all than the plain model, and that led to the next question: are there smaller ones? Claude had treated Strands Decider as the decision model. The Hub lists more than 1,000 under that tag, down to 150 million parameters. A script for six of them followed.
- Most of these models bring their own code from their repo. The script starts each of them without the access token and pushes the answers itself.
- Nobody knows yet what the hosted model costs on 1,000 court cases. The hosted script therefore runs on 100 cases first and keeps every reply, so that the full run can go on from there.

## 25 November 2026: six smaller models

- None of the six loaders had run when Václav started the trial. Claude does not run code from model repos on its test machine, because that machine can write to this repository. The trial with five court cases was the test.
- Five models ran, and one failed: `d3-lite` takes its arguments by name. The Job was reported as failed, which Václav noticed first. That is intended. One failed model fails the Job, so that it cannot be overlooked.
- The full run took about 35 minutes for six models. The accuracy on the area of law holds down to 4.5 billion parameters and falls below that. On the outcome of an appeal the small models are below the baseline.
- Claude listed "one task, and a hard one" among the limits of the result. Václav answered that the task is hard on purpose. The chapter now says so at the start of the section.
- Claude had told Václav that no model gets worse on long court cases. While writing the section, Claude computed it again by thirds of the length. One model does get worse. The chapter has the corrected statement.
- The model with 4.5 billion parameters holds the accuracy, but on the same GPU it is slower than the model with 8 billion. Claude saw that only when it put the seconds next to the sizes. The saving depends on a smaller machine that nobody has tested, and the chapter says so.
- Václav decided that the comparison becomes a section of chapter 4, and that chapter 5 asks a sharper question than the plan had: can training on the 4,000 Swiss cases lift a small model to the accuracy of the large ones?
- The section came out with 159 lines and two Jobs, and Claude's outline for chapter 5 had six steps. Václav reminded Claude of the goal: learning and an introduction to decision models and Hugging Face, not a high accuracy. He would rather extend the tutorial when real questions come than spend effort on a direction that may be too deep.
- So the section was cut to about half. Students read the table of nine models from the published answers with one command, and the two Jobs are optional. Chapter 5 will ask what training changes, with one model, one route and one run.

## 26 November 2026: explore first, then write chapter 5

- Claude proposed a full training run from one short probe: 100 steps, one seed. Václav offered a wider test and gave the reason: nobody writes a tutorial on material that was not explored before, and a tutorial should present a deliberate choice, not trial and error. So chapter 5 got two preparations, and neither is on the student path.
- **The probe** asked whether the route works at all. Claude had agreed to probe two routes and probed one. Unsloth needs one package and about 40 lines. The route of Strands Decider needs a cloned repository, a config file, a converter and an export step. After 100 steps on 800 cases both models had 93 or 94 of 100 areas of law right.
- **The exploration** asked which model and which settings. Six runs: three seeds of a model with 0.8 billion parameters, a lower learning rate, a model with 2 billion parameters and a plain classifier. Each trained for two passes and was measured at five points.
- The probe had compared two models on 100 cases of the test split. From the exploration on, everything is measured on the calibration split, so that the test split gives the final number once.
- Václav could not keep his laptop open for 70 minutes. He did not have to: a Job started with `--detach` runs on without the laptop. Claude could not start the Jobs itself. Its session has no login for his account, and a token does not belong into a chat.
- The six Jobs ran for 236 minutes together, about 3 dollars. What they showed: two passes are better than one for all three seeds. The larger model is not better. The lower learning rate is worse. The outcome of an appeal stays at the baseline in every run.
- Claude had expected the trained model to fail on any question it was not trained on. It named the right department for all five messages of chapter 1, in all five runs. It did fail on the yes-or-no question and on the scale, where it gives the same answer every time.
- One mistake in the process: Claude pushed the exploration script to the branch of a pull request that Václav had merged 17 minutes before. It saw that the page did not show the commit, reported that as an oddity and did not look further. The script reached `main` only through a pull request of its own.

## 26 to 29 November 2026: a teaser at the start, tested before it is written

- Václav asked for a graph of what the tutorial teaches. His reason: a graph tells more than a lot of prose and can hint at didactic problems in a tutorial of several parts. Claude's first version had 17 threads. Václav said that nobody would understand it, and the second version had three strands and six chapters.
- The graph showed what the text had hidden. No chapter answers the question in the README, English against German. The second dataset is built and never used. Chapters 2 and 3 barely build on each other.
- Claude had been cautious about a GPU before chapter 3. Václav disagreed: you need a GPU if you want to do AI, students are excited to get their hands on one, and at this scale it costs little. He named the idea of the whole tutorial: show that decision models work and make sense in certain scenarios, compared to full LLMs. So the tutorial should lead with a strong teaser and go into the "it depends" from there.
- Nothing was written. First came six short runs with three criteria, stated before the runs. All three were met. Three identical runs of 100 steps on 800 court cases had 91.8%, 92.0% and 92.2% of the areas of law right on 500 cases. The same model untrained had 58.8%. A run took 6 to 9 minutes and about 10 cents.
- One correction to the story. Claude had spoken of "from guessing to about 90". The untrained model does not guess: it is above the 46.4% of the most frequent answer. The probe had shown 12 of 100 before training, measured through Unsloth. Claude reads that number as the effect of a new decision head and has not tested this.
- Václav then gave the teaser its claim: you trained a small decision model within minutes to be on par with a real LLM. That was tested as well, with a criterion of 3 points. The hosted LLM with 31 billion parameters has 92.0% on the same 500 cases, 460 right. The three trained runs have 459 to 461 right.
- What the result files could not show was the wait for a GPU. Václav read it from the Jobs page: 15 to 20 minutes when six Jobs start together.
- Decided: the teaser compares the same small model before and after training with the LLM. The two halves are two Jobs, and the LLM answers from the laptop. Each step is one short script. Without a GPU, Claude ran the two Job scripts with tiny settings and replayed the stored replies of the LLM through the third, which gave the known 91 of 100.
- The first run on a GPU, on 29 November: the untrained model has 63 of 100 areas of law right, the trained one 93, the LLM 90. The tests had predicted 63, 92 to 94 and about 91. On the outcome both Jobs have 77 of 100, which is what always saying "dismissed" gives, and the LLM has 76.
- The scripts print one court case with its full answer. At first that was simply the first case, a migration case whose opening line names the nationality and the ethnicity of the appellant. Václav asked what other cases there are and which one would teach something. Looking through them showed a pattern: the untrained model almost never answers "public law", 13 times in 500 cases where 161 are right. So the example became a public-law case that most readers would also get wrong: a driver who was convicted for speeding and now appeals against the withdrawal of his licence. Václav chose it because people relate to speeding.
- The rerun with the new example, on 29 November: on the speeding case the untrained model says `penal_law` with 0.90, the trained one `public_law` with 0.99. The counts are 63 of 100 before training, 92 after, and 92 for the LLM. Over the two runs of that day the trained model had 93 and 92, the LLM 90 and 92.
- The rerun also showed the wait for a GPU again. One Job had the status "Scheduling" for more than 25 minutes, on a morning where another had started within 6. The documentation does not explain the stage or say how long it lasts, the hardware list shows no availability, and we found no plan that buys a faster queue for Jobs. Václav asked for a box on this in the tutorial. One thing the long wait settled: the Job had a time limit of 30 minutes and still finished about 35 minutes after its start command, so the wait does not count against the limit.
- With the rerun in, Claude wrote the teaser as chapter 0 and left the other chapters as they are. Václav's go came with the remark that it can be adjusted later anyway. The output blocks of the two Jobs are copied from the logs. The block of the LLM is rebuilt from its saved replies, because the terminal output was not kept.
- While writing, Claude found that chapter 3 already had a note on Jobs that wait for a GPU, written on 24 November. It had answered Václav's questions about the wait without that note in mind.
- Václav asked whether anything shows which GPU is delivered faster. Nothing published does, so three tiny Jobs measured it for one moment: a T4 and an A10G started within 12 seconds, an L4 after almost two minutes, while another L4 Job had been waiting for 27 minutes. Reading the result also showed that the tool records how long every Job waited. Claude had estimated the waits from time stamps in the logs until then.
- The recorded waits corrected several of those estimates. The run that Claude had called "under 6 minutes" was 1 minute for one Job and 8 for the other. On 26 November, with six Jobs at once, the last one had waited 114 minutes. And each of the three times another kind of GPU was used, it started within seconds. Václav decided to test a fallback on another GPU and asked for a short note on what these GPUs are.
- The fallback held. On an A10G both Jobs started within 11 seconds and gave the same counts, 63 of 100 before the training and 93 after, for about 3 cents more. The A10G was not faster. The box in chapter 0 now names it as the way out when an L4 does not come.
- Claude asked whether the teaser should start on the A10G at once, for about 3 cents more. Václav's answer became a rule for the tutorial: a cost far below 20 dollars does not matter, the experience does. The teaser now starts on the A10G, and the L4 is the fallback.

## 29 November 2026: the chapters aligned with the idea

- With the teaser merged, Václav decided two things. The faster GPUs go into the other chapters as well. And the cost section of chapter 4 keeps the L4, because a decision model in production runs all the time and is not a Job.
- Before the switch the Jobs of chapters 3 and 4 ran once on the larger A10G flavour. They work there. Chapter 3 took under two minutes where the L4 had taken under four.
- The run showed something nobody had looked for: the two kinds of GPU do not give identical answers. Of 1,000 answers, one to three differ, all of them close calls with a probability below 0.6. Chapter 4 had promised numbers that "match exactly". Václav chose to keep the numbers of the L4 and to say so. A rebase on the A10G can follow when that chapter is reworked.
- Two of Claude's command blocks failed in Václav's terminal on this day. One held a placeholder for a Job id, the other read files that an earlier block should have written and had not. The lesson for blocks that are pasted as a whole: no placeholders, and nothing that depends on an earlier paste.
- Then Václav asked to restructure everything that is needed to match the idea of the tutorial, and not to forget the core idea: decision models work, and in certain scenarios they make more sense than a full LLM.
- Claude's reading of "needed": with the teaser in front the order of the chapters already fits, if every chapter is tied to the idea. So no chapter was merged or renumbered. The README now states the idea and shows in a diagram how chapter 0 opens the questions that the later chapters answer. Every chapter says at its start what it adds to the teaser and ends with a section "It depends". Chapter 1 takes its setup from chapter 0. Chapter 2 says that the second dataset is only for exercises.
- Left for later, with a fresh overview: merging chapters 1 and 2, and moving the accuracy part from chapter 4 to chapter 3.
- Václav also asked where the tutorial shows how to run a model permanently. Nowhere so far. It is planned for chapter 6 and will be explored first.

## 29 November 2026: one style for all chapters

- After the merge of the alignment, Václav pointed to the style guide of his Data Engineering lessons, `.github/STIL.md` in `vp-82/daeng-hs26-gcp`, and asked what of it could be applied here.
- Claude compared the two. Most of the guide applies. A rough count over the chapters found one system under four names, 13 places that announce structure and a README diagram with 13 nodes whose labels were sentences. One of the announcing lines was the sentence that Claude had added to every "It depends" section a few hours before.
- Claude proposed three scopes and would have taken a pilot with one chapter. Václav chose the largest one: all chapters at once.
- The guide was adapted and not translated. The readers of this tutorial type the commands themselves, so a step has no prompt for a coding agent. The block on the output keeps a copy of real output lines, because reading them is part of this tutorial. The sections "What it depends on" and "Tested" stay, because the German guide has no counterpart for them.
- Every chapter now has the same sections, and every step the same blocks. The notes at the end of the chapters are gone. Their content sits at the step where it matters, collapsed, or in a table "If something goes wrong".
- A script compared every command and every output line of the rebuilt chapters with the tested versions. While moving the blocks of chapter 3 by hand, Claude mistyped one number in an output line and found it on reading. Chapter 4, the longest, was then assembled by a script from the blocks of the tested version.
- A second script, `.github/check_style.py`, checks the countable rules: sections, boxes, blocks, the length of paragraphs and lines, semicolons, the size of diagrams and the names that the guide rules out.
- The price: the chapters have 40 to 55 percent more words than before. The prose shrank in every chapter. The boxes and tables grew.
- Open: nobody has walked through a chapter in its new form. The notebooks and the text that the scripts print still use some of the old names. Claude read only the guide and not the lesson that it names as its template, because the rules of that repository reserve the lessons for an explicit request.

## 30 November 2026: a page on the platform

- Václav started his review of the rebuilt chapters in a new session, with one rule: discuss first, write after. His first observation was not about a sentence. The tutorial calls itself a Hugging Face tour and never says what Hugging Face is.
- Claude found it confirmed in the text. "The Hub" first appears in the map of the teaser without an explanation, and the paragraph on Inference Providers stands almost word for word in chapters 0 and 3.
- Agreed before anything was written: a reference page outside the chapter template, `hugging-face-in-brief.md`, linked from "What this is about" in the teaser and from the README. It turns the chapter table of the README around, with one row per service, and it also lists services that the tutorial does not cover yet.
- Claude had proposed one screen of 300 to 400 words. The page has about 200 words of prose and about 700 with its tables.
- The check against the documentation changed the draft three times. Jobs and Inference Endpoints are both billed per minute, so the map no longer separates them by "per minute" and "per hour". What separates them is when the machine stops. An endpoint can be paused and can scale to zero, so "runs until you stop it" was wrong. And since summer 2026 a Space that runs code needs a paid plan to be created, with an exception for ZeroGPU. That last point touches chapter 6, which plans a demo on Spaces.
- The map was rendered in five layouts before one was readable. The first, from left to right, put a label on top of a title.
- The first version of the page rested on excerpts that a web search returned for the documentation, because the request to open the pages went unanswered. After the push Claude opened all 27 linked pages. Two excerpts were older than the pages. The Hub now counts more than three million models, not two. And a free account no longer has monthly credits for Inference Providers.
- That second point contradicts a sentence in step 3 of chapter 0 and in step 2 of chapter 3, which name 10 cents for a free account. The sentence is left as it is in this pull request, for Václav to decide. The steps still work, because step 1 of chapter 0 adds credits.
- Václav checked the page on GitHub and had two points. The map was complicated, and it mixed general labels such as "models" with chapter references such as "asks, chapters 0, 3, 4". The second map has six arrows in place of nine and one node for the Hub. Every label names what moves, and the chapters stand only in the tables.
- His second point was the map in the README: MASSIVE is still in it, although it was dropped from the tutorial. The check showed that it was dropped only from the evaluation. Chapter 1 still looks at it, chapter 2 still builds two configs from it, and no step after chapter 2 reads them. Open: Václav decides whether it leaves the tutorial.

## 30 November 2026: the teaser, read by Václav

- Václav read chapter 0 on GitHub and came back with ten points. None was about a number or a command. All were about what a reader understands.
- The box at the top listed artefacts: two logs and a file. He asked whether the log matters, and proposed to call the file a test set. The file holds the answers of the hosted LLM and not the test set, so that name was not taken. The box now says what the reader did: trained a small decision model, and let three systems decide the same 100 court cases.
- The text never said which of the three systems is a decision model. It said "the small model" throughout. Václav: always mention when it is a decision model. The name is now "the small decision model" in the chapter, the README and the style guide, and the first table says what each system returns. Claude pointed out that the untrained model is a chat model read through the `decision` pipeline. That stays in the collapsed note of step 4.
- The chapter had no command that gets the repository. Claude found this while answering his question from where the code is run. Step 1 now clones it, and the three scripts are linked.
- The result of the chapter stood in a plain paragraph of step 6. It now stands in a box "The result", a new kind of box in the style guide, allowed once in a chapter.
- "What it depends on" became "What the result depends on" in all chapters, because a reader could not tell what "it" was.
- "11 court cases above the baseline" gave way to both numbers, 63 and 52 of 100.
- Václav then opened the list of Jobs at `huggingface.co/settings/jobs` while logged in. The address works.
- The sentence on 10 cents of monthly credits is gone from chapters 0 and 3. Václav did not want it corrected. He wanted it removed, and a prominent note that subscriptions and prices change often, at Hugging Face as at other AI services. The README has that note as a box. The style guide now says that a chapter names no price of a subscription and no free allowance.
- Václav then asked where the 76 and 77 of the last section come from. They stood only in the output, in the line `appeal approved`. The chapter said that every court case gets two questions and never said why. "The case" now says it: the steps follow the first question, and the second one shows whether the result carries over. The historical reason, that the plan had hoped for more from the second question, stays out of the chapter, because it is not the concern of a student.

## 1 December 2026: chapter 1, read by Václav

- Václav's points on chapter 1: link the scripts, give a source for "adapter", explain "head" at all, say that the first decision runs on a laptop, and link marimo to something that shows an example and not only to its home page.
- Both terms have sources at Hugging Face, so no extra page was needed. The terms table of step 2 has a new row "Head".
- He then asked for more: where a chapter leads to an important concept, the concept has to be marked so that nobody misses it. The answer is a green box "Essential". To keep it rare, it holds only what the row "Decision-model essential" of the chapter names, at most three times in a chapter.
- His last point was a screenshot of the notebook. The button says **Decide**, and to him it only chose the question, because the decision came after he ran the next cell. Claude reproduced it with a small notebook in a headless browser. marimo does not run the cells on opening, and on a second opening it shows the output of the last session. The **Decide** button of that old output is a picture and does nothing.
- So the chapter was wrong. It had said that one click works "whatever your personal marimo settings are". The header of the notebook does pin the rerun after a change, and that held in the test against the setting lazy. It cannot make the cells run on opening. The earlier test had been "in code", without a browser, and could not see this.
- The label stays, because one click decides once the cells have run. Step 6 and the notebook now tell the reader to run all cells after every opening.
- Claude then spent most of an hour on a test of the real notebook in a headless browser, and its own test script misread the page three times. Václav stopped it and asked what was going on. One of the two values in "Check yourself" was confirmed, the other was not read again, and "Tested" says so.
- Open: chapters 2 and 4 still treat cells without output as an exception, in "Stop if" and in "If something goes wrong". Their notebooks carry the same sentence.

## 1 December 2026: chapter 2, the known fixes

- Before his review of chapter 2 Václav asked for everything that the reviews of chapters 0 and 1 had already settled. That was four things: the scripts linked, the essential in a box, the notebook that says to run its cells, and one name for the question `approved`.
- His review of chapter 2 came back with one note, a link to the place where a reader sees the uploaded dataset. A dataset page has the user name in its address, so the chapter links to the search of the Hub for the name of the dataset, which lists every public copy.
- His second note belongs to chapter 1, where marimo is introduced: say what the yellow ▷ means, that collapsed cells have to run too, and that their code can be shown. Step 6 of chapter 1 has a small table for it.
- Left for his review: MASSIVE, which chapter 2 still builds and no later step reads, and the baseline, which the chapter teaches and which is not in the row "Decision-model essential".

## 1 December 2026: chapter 3, what the earlier reviews had taught

- Václav asked for chapter 3 with everything learned so far, before he reads it. Chapter 3 has no notebook, so the list was shorter than for chapter 2.
- The box at the top had listed two files and a log. It now says what the reader did, as in chapter 0.
- The first table says of each system whether it is a decision model. The plain model of way 2 is a chat model that is read as one, and the output of the comparison keeps calling only way 3 a decision model.
- Step 6 asked about "19 answers", a number that nothing before it explained. "The case" now counts them.
- Three boxes "Essential", one for each part of the row "Decision-model essential": no answer outside the options, the line from free text to a trained readout, and a written confidence against a probability that is read.
- Václav read the pull request and asked three things. What does "a chat model that is read as a decision model" mean, what does "the model writes nothing" mean, and why does the chapter suddenly use Strands and not the small model of chapter 0. The first two were Claude's own wording from the day before. The third was a gap that the chapter had had since it was written, five days before the teaser existed.
- The answer to the third became the bridge of the chapter. The small decision model of chapter 0 is a specialist for two questions, and Strands Decider is a generalist that takes any typed question. Václav saw the real choice behind it: several specialists or one generalist. The chapter names that choice and does not measure it.
- Not changed: the chapter says what the seven cases are and does not say why it mixes messages and court cases. The log of the making does not say it either, and Claude did not invent a reason.

## 2 December 2026: chapter 4, what the earlier reviews had taught

- Václav merged chapter 3 and asked for chapter 4 with all lessons applied, before he reads it.
- The box at the top had started with a repo and a script. It now starts with what the reader did, as in chapters 0 and 3.
- The chapter never said why it measures the three ways of chapter 3 and not the small decision model of chapter 0. "What this is about" now says it. Step 12 takes up the words of chapter 3: the decision models of its table are used as generalists, and the small decision model of chapter 0 is a specialist.
- "The small model on the small machine" stood twice for Strands Decider on an L4. Since the review of chapter 0, "the small decision model" is another model, so both places now name Strands Decider.
- Every script is linked, and the text says where it runs. Step 1 links the list of Jobs. The answers repo has its address and a search link, as the dataset has in chapter 2.
- The row "Decision-model essential" names four things, and a chapter may have three boxes "Essential". The baseline with its margin, calibration and the temperature have one. Size against accuracy has none. Open: Václav decides.
- For the box on calibration Claude read the sentence on the gap against `scripts/score.py`. The chapter had said that the gap is the distance between the mean confidence and the share of right answers. The script computes that distance in ten bins of confidence and averages it, which is why 92.8% against 93.8% gives a gap of 1.4 and not of 1.0. The chapter now says so.
- The measures got their usual names and a source each: Wilson score interval, the sign test as the exact form of McNemar's test, expected calibration error, Brier score, temperature scaling and reliability diagram. Two sources are pages of scikit-learn, one is a paper on the Hub and two are pages of Wikipedia. All were opened.
- The notebook step follows chapter 2: run all cells after every opening. That closes the open point of 1 December for chapter 4.
- Not changed, because numbers stay as they are: step 7 says that the hosted LLM is better "by about 1.5 to 2.5 points". The counts of the same table give 1.4 and 2.6 points. Open: Václav decides.
- Found: exercise 5 reads the configs `massive_de` and `massive_en`. The entry of 30 November said that no step after chapter 2 reads them. No step does, but this exercise does, and that matters for the open decision on MASSIVE.
- Not changed: the chapter has no box "The result". Its result stands as a table in "What you have now", and the style guide allows the box only inside "What it means". And "the first walkthrough" stands 23 times in the chapter and is explained in none of the chapters.

## 2 December 2026: chapter 4, read by Václav

- Václav read the pull request and had three points on its first page. "This chapter measures both": both what? Why do only ways 2 and 3 answer the split `calibration`? And the table "What runs when" has a column for way 1 that speaks of "the other 900 requests" and never names ways 2 and 3. The last one he called extremely confusing.
- He then asked why this setup at all. The answer was not a didactic one. The four steps were the order in which the first walkthrough had run safely: a trial before the long Job, 100 requests before 1,000, and the hosted LLM only after the Job, because nobody had tested two programs that write to one repo. All of it protected about 2 dollars and taught nothing about accuracy or calibration. By his rule of 29 November, a cost far below 20 dollars does not count against the experience of the learner.
- Claude offered two ways out: two steps in place of four, or scoring the published answers first and running the systems as an option. Václav: always hands-on, published numbers are boring.
- Steps 1 to 4 became steps 1 and 2. The trial and the 100 requests are collapsed notes, with their commands and outputs unchanged. The other steps moved up by two, and so did the docstrings of two scripts that name a step.
- The reason to keep the hosted LLM behind the Job fell away when Claude read the code of `datasets`: `push_to_hub` repeats its commit when another commit came in between. That was read and not run, because this session has no access token. "Tested" says so, and the chapter says what to do if the upload fails.
- No log held the first line of a fresh run of the hosted script. Claude ran the script with made-up replies, without sending a request, and copied the line from that run.
- His last point went deeper. Calibration is in the title of the chapter and carries half of it. Before chapter 4 it stands in three rows of a table in chapter 1 and in one sentence each in chapters 0 and 3, and chapter 4 itself did not explain the word before its step on the confidence. He decided to explain the concepts in chapter 4 for now. "What this is about" has a table of seven concepts with the step that teaches each, and a paragraph on why a probability has to be believable. It starts from what chapter 3 showed, a probability of 1.00 for a wrong answer.

- After the second commit Václav asked whether "way 1 to 3" is defined anywhere. It was, but in chapter 4 only in a table below the text that already used it. The concepts that Claude had just added stood above it and made that worse. The three ways are now a small table at the top of "What this is about", with a column that says which of them is a decision model.
- He also found that Claude had gone too far with the word: "a way is calibrated". General statements say "a system" again. "Way" stands only for one of the three.

## 2 December 2026: the lessons become rules

- With chapter 4 merged, the review of chapters 0 to 4 was done. Václav wants to write chapters 5 and 6 in a fresh session and asked how the lessons get there.
- Claude checked where the lessons stood. The style guide had the boxes and the names. What his questions had produced stood only in this log, as a story: link the scripts, define a name before its first use, say why a chapter uses its models, let the steps follow the lesson and not the first run.
- These are now rules in `.github/STYLE.md`: a section "What a chapter owes its reader", a table of links and a pattern for a step with a notebook. The terms got "system", "way", "specialist", "generalist" and "the first walkthrough".
- The checker enforces what can be counted: a script in a command without a link, a first Job without a link to the list of Jobs, a notebook step without a link to chapter 1, and a missing sentence on where to run the commands. Chapters 1 and 2 lacked that sentence and got it.
- One rule is only a hint: a result in the box at the top that does not start with "You". Chapters 0, 1 and 2 have such results. They were not changed, because Václav has closed those chapters.
- The session that writes chapter 5 also gets a brief, as a doc of the Claude project. It lists what is decided for chapters 5 and 6, what is open, and what chapters 0 to 4 already promise about them.
- One promise does not fit what the exploration found. The notebook of chapter 4 says that chapter 5 asks whether training can move the outcome above its baseline. In the exploration the outcome stayed at the baseline in every run.

## 2 December 2026: chapter 5 is planned, and its scripts come first

- A new session planned chapter 5 with Václav from the handover, before anything was written. He confirmed the settings of the exploration and set the core message: training on your own court cases turns a small model into a specialist that is more accurate on its question than the much larger systems of chapter 4.
- Reading chapter 4 afterwards showed that the bar is higher than Claude had told him. The 89.4% to 90.6% of the handover are from the split `calibration`. On the split `test` the hosted LLM has 95.2%. The message is open until the trained model has answered `test`, and its wording is decided then.
- Claude had said that the trained model "loses" the yes-or-no question and the scale. The exploration only shows that it fails on them. Nobody measured whether the untrained model answers them through the same route.
- Decided for the script: one Job trains, decides the split `calibration` after each pass and the split `test` once, and publishes. Its answers go to the answers repo as a config `trained`. The model is published as an adapter with its decision head, under Apache-2.0. The script writes the model card from the numbers of the run. The reason is of 23 November, when a dataset card went out with a placeholder.
- The training process gets no access token, as in the exploration. New is that the main process loads the court cases and hands them over as a file, so that the training process reads nothing from the Hub but the base model.
- Reading the code of Unsloth settled two open points. Its `save_pretrained` writes the adapter, the decision head and the tokenizer, and its `push_to_hub` only uploads that folder. So the script uploads the folder itself, together with the card. And the guide of Unsloth serves a merged model through its Decision API, which matters for chapter 6.
- The guide of Unsloth names two passes, LoRA rank 16 and a learning rate of 2e-4, as the exploration chose. Its code lets the learning rate fall to zero. The script keeps it constant, as explored, and Václav agreed.
- Many files of Unsloth, the module for decision models among them, carry the licence mark AGPL-3.0-only. The package itself states Apache-2.0. That does not touch chapter 5. It has to be looked at before chapter 6 runs a service on that code.
- Without a GPU and without an access token Claude ran the script with a model of 0.5 billion parameters, 16 training court cases and 6 court cases per split. The whole chain ran: two passes, both measurements, the five messages, the card and the answers as files. `scripts/score.py` and `scripts/compare_models.py` read those files unchanged.
- A second script loaded the saved folder in a fresh process and got the same answers. The probabilities differed by at most 0.0005. It is the loading test that Václav runs against the Hub.
- The first test run showed the measurement after pass 1 above the log line of the training step that ended the pass. The measurement now runs when the next training step begins.
- The classifier of the reference line did not fit the test machine: mmBERT base was stopped for lack of memory after its first training step. The mechanics of that script ran with a smaller model. Its log printed a loss of about twice what a new classifier should have. Claude reads that as the sum over the two parts of a training step and has not checked it. The script prints no loss.
- Not tested: anything on a GPU, the model of the chapter, the uploads to the Hub and loading from the Hub. Václav's Jobs are that test.

## 3 December 2026: the Jobs of chapter 5, and what they settled

- Václav ran the scripts on 2 and 3 December. No `a10g-large` was free for over 20 minutes. He cancelled the trial while it waited, and the Jobs ran on `a10g-small`. So the full run was also the first test of the uploads.
- The trial had no `--detach`, and Václav had to close his computer. He stopped the command with Ctrl+C, and the Job went on at Hugging Face. Claude had left `--detach` off so that he would see `done` before the long run. With a wait for a GPU that was the wrong call.
- The result on the split `test`: the trained model has 97.8% of the areas of law right, the hosted LLM 95.2% and Strands Decider 93.8%. Case by case the trained model alone is right in 37 court cases and the hosted LLM alone in 11. The core message holds as Václav set it on 2 December.
- The outcome stays at the baseline, 728 of 1,000, with "no" for every court case. On this question the hosted LLM is right more often, 22 to 6 case by case.
- The plain classifier has 96.8%. Its difference to the trained model is within chance: 22 to 12 case by case, likelihood 0.12. Václav left the classifier out of chapter 5, because a classifier against a decision model is a topic of its own. The script and its answers are kept.
- Václav set the story: the tutorial shows how well decision models work, and chapter 5 does it by training a model on a serious amount and comparing it with an LLM. Claude's first storyline had put the limits in front. They now stand in "What the result depends on".
- The comparison is between a trained small model and an untrained large one. The chapter says so in one sentence.
- The loading test passed with a GPU and without one. Loaded from the Hub, the model gives the same 100 decisions as in the training Job. A court case takes 0.12 seconds on an A10G and 4.9 seconds without a GPU.
- Claude wrote that chapter 6 could therefore "open with a CPU". Václav asked why, when a CPU is about 40 times slower. The test only shows that a GPU is not required.
- The loading test found a mistake in the card: its import line fails without a GPU. The script now writes an import that works in both cases. The card that was published on 2 December still has the old line.
- The exploration had found that the trained model gives a scale the middle level every time. In this run it answers "hoch" every time. The fixed answer changes from run to run.
- Decided: the Job writes its answers into the reader's own answers repo. For Václav that is the published repo, which step 10 of chapter 4 reads. `scripts/compare_models.py` therefore shows only the models of chapter 4 and names every other config in one line. On the published answers its output is the same before and after the change.

## 3 December 2026: chapter 5 is written

- The chapter was written after its Job had run. Every output block is copied from a run: the log of the Job of 2 December, and `scripts/score.py` on the published answers on 3 December.
- It has six steps: start the Job, what the training changed, the trained model against the LLM, the outcome, what the model can still do, the model repo and its card. The sections "The case" and "What runs when" are left out. The case is the one of chapter 4, and there is one Job.
- The story is the one Václav set: the result box says 97.8% against 95.2%, and the limits stand in "What the result depends on". One paragraph says that the comparison is between a trained small model and large ones that were never trained on court cases.
- Reading the draft against its sources changed five statements before the pull request. The draft said that chapter 4 found no difference between ways 2 and 3. Chapter 4 found one that was too small to count. The draft called the five questions about the card "the questions of chapter 1", and two of them are different. It gave the Job 2 minutes to load the court cases, which the times of the Job do not support. It described what the script prints without an access token, which nobody has run. And it said that the six exploration Jobs differed in their seeds and passes, where one of them trained the classifier.
- The scoring script uses the fitted temperature in its fifth table for the trained model too, although the heading of that table names only ways 2 and 3. The chapter says so in exercise 1. The script was not changed, because its output is copied into chapter 4.
- Step 10 of chapter 4 got the one line that `scripts/compare_models.py` prints since the config `trained` is in the published answers.
- Chapter 0 said "5, not written yet" in one table cell. That cell now says "5". Nothing else was changed in the closed chapters 0 to 2.
- Not run: the command of step 1 as the chapter writes it. The answers of our run went to a separate repo and were copied to the published one. Also not run: `hf jobs logs` typed by hand, the script on an L4, `--private`, and the code behind "Use this model". The table "Tested" lists them. Nobody has walked through the chapter.
- The card of the published model is from 2 December and still has the import line that fails without a GPU. A walkthrough of the chapter writes it again with the corrected lines.

## Observations so far

To be checked against the later chapters.

- **Most corrections came from use, not from review.** A label that reads differently in context, a button without feedback, a step that is easy to skip: none of these is visible in the text alone.
- **The flaws shipped where nothing could be tested.** Both notebook problems lay in the browser, the one place Claude could not reach.
- **Running the code beat reasoning about it.** Four design changes on 19 November came from executing something, not from thinking it through.
- **A step that relies on the reader remembering something fails sometimes.** The placeholder in the dataset card is the example. The fix was to let the script do it.
