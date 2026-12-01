# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "transformers>=5.23",
#     "torch",
#     "altair",
# ]
#
# [tool.marimo.runtime]
# on_cell_change = "autorun"
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Chapter 1: a first decision")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 1: a first decision, step by step

    This notebook belongs to chapter 1 of the walkthrough. The script
    `scripts/first_decision.py` runs five messages and prints the result.
    Here you see the same thing one step at a time, and you can change it.

    How to use it:

    - Run all cells with the button in the lower right corner, every time
      you open this notebook. Until then marimo shows no output, or the
      output of your last session, and the **Decide** button of an old
      output does nothing.
    - Read from top to bottom. Only two pieces of code are shown: loading the
      model and asking it. The rest is collapsed. You can show it from the
      menu of each cell.
    - Change the message or the settings in step 3 and press **Decide**.
      Everything below updates.
    - Nothing here costs money. The model runs on your computer.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Setup

    The five messages and the three questions are not repeated here.
    They are imported from the chapter's script, so both always agree.
    """)
    return


@app.cell(hide_code=True)
def _():
    import copy
    import sys
    from datetime import datetime

    import altair as alt
    import marimo as mo
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    sys.path.insert(0, str(mo.notebook_dir().parent / "scripts"))
    from first_decision import CASES, MODEL_ID, QUESTIONS

    return (
        AutoModelForCausalLM,
        AutoTokenizer,
        CASES,
        MODEL_ID,
        QUESTIONS,
        alt,
        copy,
        datetime,
        mo,
        pipeline,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Load the model

    Three lines do the work. The tokenizer turns text into numbers. The model
    is a small general chat model. The `decision` pipeline wraps both and
    accepts requests made of a state and typed questions.

    The first run downloads about 1 GB into the Hugging Face cache.
    """)
    return


@app.cell
def _(AutoModelForCausalLM, AutoTokenizer, MODEL_ID, mo, pipeline, torch):
    with mo.status.spinner(title=f"Loading {MODEL_ID}"):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        _model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
        decide = pipeline("decision", model=_model, tokenizer=tokenizer, device="cpu")

    _millions = sum(p.numel() for p in _model.parameters()) / 1e6
    mo.md(f"Loaded `{MODEL_ID}` with {_millions:.0f} million parameters.")
    return decide, tokenizer


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Build a request

    A request has a **state**, the text to decide about, and **questions**.
    Pick one of the five messages or write your own. The two settings change
    how the questions are asked, not what is asked.

    **Decide** sends the request to the model. The blue box under the form
    then shows the new answer and the time of the decision. If you change
    nothing, the answer stays the same and only the time moves. If the time
    does not move at all, the cells have not run in this session. Run them
    all with the button in the lower right corner.
    """)
    return


@app.cell(hide_code=True)
def _(CASES, mo):
    _labels = {f"{number}. {case['state'][:70]}...": number - 1 for number, case in enumerate(CASES, start=1)}
    case_picker = mo.ui.dropdown(
        options=_labels,
        value=next(iter(_labels)),
        label="Start from message",
        full_width=True,
    )
    case_picker
    return (case_picker,)


@app.cell(hide_code=True)
def _(CASES, case_picker, mo):
    form = (
        mo.md(
            """
            **Message**

            {message}

            {order}

            {language}
            """
        )
        .batch(
            message=mo.ui.text_area(
                value=CASES[case_picker.value]["state"], rows=4, full_width=True
            ),
            order=mo.ui.dropdown(
                options=["as written", "reversed", "alphabetical"],
                value="as written",
                label="Order of the options for `stelle`",
            ),
            language=mo.ui.dropdown(
                options=["German", "English"],
                value="German",
                label="Language of the instructions",
            ),
        )
        .form(submit_button_label="Decide", bordered=True)
    )
    form
    return (form,)


@app.cell(hide_code=True)
def _(answers, decided_at, form, mo, settings):
    _source = (
        "the settings you submitted"
        if form.value
        else "the default settings, because nothing has been submitted yet"
    )
    mo.callout(
        mo.md(
            f"""
            **Last decision at {decided_at}**, with {_source}:
            options {settings["order"]}, instructions in {settings["language"]}.

            `stelle`: `{answers["stelle"]["choice"]}` |
            `dringlichkeit`: {answers["dringlichkeit"]["score"]:.2f} |
            `beschwerde`: {answers["beschwerde"]["noul"]:.2f}

            Steps 4 to 6 below show the details.
            """
        ),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A small helper applies the two settings to the questions from the
    script. It reorders the options of `stelle` and swaps the instructions
    for English ones. The options themselves stay German. Its code is
    collapsed in the next cell.
    """)
    return


@app.cell(hide_code=True)
def _(QUESTIONS, copy):
    ENGLISH_INSTRUCTIONS = {
        "stelle": "Which office is responsible?",
        "dringlichkeit": "How urgent is the request?",
        "beschwerde": "Is the message a complaint?",
    }


    def build_questions(order: str, language: str) -> dict:
        questions = copy.deepcopy(QUESTIONS)
        options = list(questions["stelle"]["criteria"].items())
        if order == "reversed":
            options.reverse()
        elif order == "alphabetical":
            options.sort()
        questions["stelle"]["criteria"] = dict(options)
        if language == "English":
            for name, instructions in ENGLISH_INSTRUCTIONS.items():
                questions[name]["instructions"] = instructions
        return questions

    return (build_questions,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Ask the model

    One call sends the request. Before you press **Decide** for the first
    time, the cell uses the selected message with the default settings.
    """)
    return


@app.cell
def _(CASES, build_questions, case_picker, datetime, decide, form):
    settings = form.value or {
        "message": CASES[case_picker.value]["state"],
        "order": "as written",
        "language": "German",
    }
    request = {
        "state": settings["message"],
        "questions": build_questions(settings["order"], settings["language"]),
    }
    answers = decide(request)
    decided_at = datetime.now().strftime("%H:%M:%S")
    return answers, decided_at, request, settings


@app.cell(hide_code=True)
def _(answers, mo, request):
    mo.accordion(
        {
            "The request, exactly as sent": mo.json(request),
            "The answer, exactly as returned": mo.json(answers),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Read the answer

    A decision model does not return a sentence. It returns a probability
    for every allowed answer. The charts show the whole distribution, in the
    order in which the options were offered.
    """)
    return


@app.cell(hide_code=True)
def _(alt):
    def bar_chart(rows: list[dict], title: str) -> alt.LayerChart:
        base = alt.Chart(alt.Data(values=rows), title=title).encode(
            y=alt.Y("option:N", sort=None, title=None),
            x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), title="probability"),
            tooltip=[
                alt.Tooltip("option:N"),
                alt.Tooltip("probability:Q", format=".3f"),
            ],
        )
        bars = base.mark_bar(size=18, cornerRadiusEnd=4, color="#2a78d6")
        values = base.mark_text(align="left", dx=5).encode(
            text=alt.Text("probability:Q", format=".2f")
        )
        return (bars + values).properties(width=300, height=30 * len(rows) + 10)

    return (bar_chart,)


@app.cell(hide_code=True)
def _(CASES, answers, bar_chart, mo, settings):
    _stelle = answers["stelle"]
    _score = answers["dringlichkeit"]
    _noul = answers["beschwerde"]

    _stelle_rows = [
        {"option": option, "probability": p} for option, p in _stelle["probabilities"].items()
    ]
    _score_rows = [
        {"option": f"{index}: {_score['legend'][index]}", "probability": p}
        for index, p in _score["probabilities"].items()
    ]

    _correct = next(
        (case["correct"] for case in CASES if case["state"] == settings["message"]), None
    )
    _known = (
        f"A clerk would decide: `{_correct['stelle']}`, urgency `{_correct['dringlichkeit']}`, "
        f"complaint `{_correct['beschwerde']}`."
        if _correct
        else "This is your own message, so there is no stored correct answer."
    )

    mo.vstack(
        [
            mo.hstack(
                [
                    bar_chart(_stelle_rows, "stelle: which office?"),
                    bar_chart(_score_rows, "dringlichkeit: how urgent?"),
                ],
                justify="start",
                gap=3,
            ),
            mo.md(
                f"""
                | Question | Type | The model's answer |
                | --- | --- | --- |
                | `stelle` | choice | `{_stelle["choice"]}` |
                | `dringlichkeit` | score | {_score["score"]:.2f} on a scale from 0 to 2 |
                | `beschwerde` | noul | {_noul["noul"]:.2f} probability of yes |

                {_known}
                """
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(answers, mo):
    _probabilities = answers["dringlichkeit"]["probabilities"]
    _terms = " + ".join(f"{index} × {p:.2f}" for index, p in _probabilities.items())
    _total = sum(int(index) * p for index, p in _probabilities.items())
    mo.md(
        f"""
        ### How the score is computed

        The levels are numbered in order: `niedrig` = 0, `mittel` = 1, `hoch` = 2.
        The score is the probability-weighted average of these numbers:

        {_terms} = **{_total:.2f}**

        The pipeline reports {answers["dringlichkeit"]["score"]:.2f}. Small differences come from
        rounding the probabilities for display.

        Two different distributions can share a score. Half `niedrig` and half
        `hoch` gives 1.0, and so does a certain `mittel`. Read the chart, not only
        the number.
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. What the model actually sees

    The pipeline does not send your questions as they are. It turns each one
    into a multiple-choice prompt and asks the model to continue. Open the
    tabs to see the three prompts for the current request.
    """)
    return


@app.cell(hide_code=True)
def _(decide, mo, request, tokenizer):
    def _prompt(name: str) -> str:
        single = {"state": request["state"], "questions": {name: request["questions"][name]}}
        inputs = decide.decision_config.prepare_inputs(single, tokenizer)[0][0]
        text = tokenizer.decode(inputs["input_ids"][0])
        return text[max(text.find(request["state"]), 0) :]


    try:
        _view = mo.ui.tabs(
            {name: mo.md(f"```text\n{_prompt(name)}\n```") for name in request["questions"]}
        )
    except Exception as error:
        _view = mo.callout(
            mo.md(
                "This view relies on an experimental part of Transformers and "
                f"did not work with your version: `{error}`"
            ),
            kind="warn",
        )
    _view
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Three things to notice:

    - **Options become letters.** A choice with four options becomes A to D.
      The pipeline then reads how likely each letter is as the very next
      token. No text is generated. This is called a logit readout.
    - **The alphabet sets a limit.** With letters as labels, a general chat
      model can take at most 26 options. Chapter 2 runs into this limit.
    - **The last line is English.** Even with German instructions, the
      sentence that asks for a letter is fixed and English.

    A trained decision model does not rely on such a prompt. It has a
    dedicated head that scores the options, and its probabilities are
    calibrated afterwards. Chapter 3 puts the two side by side.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. All five messages

    One message is an anecdote. The button runs all five with the current
    settings and compares the answers with what a clerk would decide. It
    takes about 15 seconds on a laptop CPU, which is why it waits for you.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    run_all = mo.ui.run_button(label="Run all five messages")
    run_all
    return (run_all,)


@app.cell(hide_code=True)
def _(CASES, decide, mo, request, run_all):
    mo.stop(not run_all.value, mo.md("*Nothing has run yet. Press the button above.*"))

    _rows = []
    _hits = 0
    for _case in CASES:
        _answers = decide({"state": _case["state"], "questions": request["questions"]})
        _hits += _answers["stelle"]["choice"] == _case["correct"]["stelle"]
        _rows.append(
            {
                "message": _case["state"][:60] + "...",
                "stelle": _answers["stelle"]["choice"],
                "stelle, correct": _case["correct"]["stelle"],
                "dringlichkeit": round(_answers["dringlichkeit"]["score"], 2),
                "dringlichkeit, correct": _case["correct"]["dringlichkeit"],
                "beschwerde": round(_answers["beschwerde"]["noul"], 2),
                "beschwerde, correct": _case["correct"]["beschwerde"],
            }
        )

    mo.vstack(
        [
            mo.ui.table(_rows, selection=None),
            mo.md(f"`stelle` is right in **{_hits} of {len(CASES)}** messages."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Things to try

    1. **Reorder the options.** Set the order to "reversed" and run all five
       again. A model with a position bias changes its answers although the
       question is the same.
    2. **Switch the instructions to English.** Does a small model follow
       English instructions about a German text better?
    3. **Look at `dringlichkeit` across the five messages.** Does the score
       depend on the message at all?
    4. **Write a message that belongs to two offices.** Does the distribution
       show the ambiguity?

    Write down what you find. Chapter 4 measures the same effects on a
    thousand cases instead of five.
    """)
    return


if __name__ == "__main__":
    app.run()
