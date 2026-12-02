# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "datasets>=4",
#     "altair",
# ]
#
# [tool.marimo.runtime]
# on_cell_change = "autorun"
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Chapter 4: accuracy and calibration")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 4: accuracy and calibration, to explore

    This notebook belongs to chapter 4 of the walkthrough. Three ways have
    answered the same 1,000 Swiss court cases. Here you look at their answers
    from different sides: how often each way is right, how far its
    confidence can be trusted, and what a temperature changes.

    How to use it:

    - Run all cells with the button in the lower right corner, every time
      you open this notebook. Until then marimo shows no output, or the
      output of your last session.
    - Read from top to bottom. The numbers come from the same functions as
      in `scripts/score.py`.
    - The notebook reads answers from a dataset repo on the Hub. It opens
      with the answers of the first walkthrough. Put in the name of your own
      repo to see yours.
    - Nothing here costs money. No model runs, only answers are read.
    """)
    return


@app.cell(hide_code=True)
def _():
    import sys

    import altair as alt
    import marimo as mo

    sys.path.insert(0, str(mo.notebook_dir().parent / "scripts"))
    import score

    FIRST_WALKTHROUGH = "vaclavpechtor/swiss-german-decisions-answers"
    COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]
    return COLOURS, FIRST_WALKTHROUGH, alt, mo, score


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The answers

    Every decision is one row: a court case, a question, the correct answer,
    the answer of the system and its confidence.
    """)
    return


@app.cell(hide_code=True)
def _(FIRST_WALKTHROUGH, mo):
    repo = mo.ui.text(value=FIRST_WALKTHROUGH, label="Answers repo", full_width=True, debounce=True)
    repo
    return (repo,)


@app.cell
def _(mo, repo, score):
    with mo.status.spinner(title="Reading the answers from the Hub"):
        loaded = score.load_answers(repo.value.strip(), None)
    ways = [way for way in score.WAYS if (way, "test") in loaded]
    mo.stop(not ways, mo.callout(mo.md(f"No answers for the test split in `{repo.value}`."), kind="warn"))
    questions = list(dict.fromkeys(row["question"] for row in loaded[(ways[0], "test")]))
    return loaded, questions, ways


@app.cell(hide_code=True)
def _(loaded, mo, score, ways):
    _counts = ", ".join(
        f"{score.WAYS[way]}: {len({row['id'] for row in loaded[(way, 'test')]}):,} court cases" for way in ways
    )
    _sample = [
        {key: row[key] for key in ("id", "question", "gold", "answer", "confidence", "seconds")}
        for row in loaded[(ways[-1], "test")][:6]
    ]
    mo.vstack(
        [
            mo.callout(mo.md(f"Found on the test split: {_counts}."), kind="info"),
            mo.md(f"The first rows of {score.WAYS[ways[-1]]}:"),
            mo.ui.table(_sample, selection=None, pagination=False),
        ]
    )
    return


@app.cell(hide_code=True)
def _(alt):
    def bar_chart(rows: list[dict], title: str, number_format: str, maximum: float, groups=None, width=None, ticks=None):
        """Horizontal bars with a label at the tip. `groups` puts one chart per group side by side."""
        labels = list(dict.fromkeys(row["label"] for row in rows))
        base = alt.Chart().encode(
            y=alt.Y("label:N", sort=None, title=None),
            x=alt.X(
                "value:Q",
                title=title,
                scale=alt.Scale(domain=[0, maximum]),
                axis=alt.Axis(format=number_format, values=ticks) if ticks else alt.Axis(format=number_format),
            ),
            tooltip=[alt.Tooltip("label:N", title="row"), alt.Tooltip("text:N", title="value")],
        )
        bars = base.mark_bar(size=18, cornerRadiusEnd=4, color="#2a78d6")
        values = base.mark_text(align="left", dx=5).encode(text="text:N")
        chart = alt.layer(bars, values, data=alt.Data(values=rows)).properties(
            width=width or (420 if groups is None else 250), height=30 * len(labels) + 10
        )
        if groups is None:
            return chart
        return chart.facet(column=alt.Column("group:N", sort=groups, title=None))

    return (bar_chart,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. How often is each way right?

    The first bar of each chart is the answer "always the same": always the
    most frequent law area, always "dismissed". A system has to beat that
    bar before it has shown anything. The range in brackets is the 95%
    interval: with another 1,000 cases the share would land in it 19 times
    out of 20.
    """)
    return


@app.cell(hide_code=True)
def _(bar_chart, loaded, questions, score, ways):
    _rows = []
    for _question in questions:
        _answer, _share = score.majority(score.of_question(loaded[(ways[0], "test")], _question))
        _rows.append(
            {"group": _question, "label": "always the same answer", "value": _share, "text": f"{_share:.1%} ({_answer})"}
        )
        for _way in ways:
            _selected = score.of_question(loaded[(_way, "test")], _question)
            _right = sum(score.is_right(row) for row in _selected)
            _low, _high = score.interval(_right, len(_selected))
            _rows.append(
                {
                    "group": _question,
                    "label": score.WAYS[_way],
                    "value": _right / len(_selected),
                    "text": f"{_right / len(_selected):.1%} ({_low:.1%} to {_high:.1%})",
                }
            )
    bar_chart(_rows, "share of right answers", ".0%", 1.7, groups=questions, ticks=[0, 0.25, 0.5, 0.75, 1])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. What do they answer on the outcome question?

    An accuracy close to the first bar has a simple explanation. Count how
    often each way says that an appeal was approved.
    """)
    return


@app.cell(hide_code=True)
def _(bar_chart, loaded, mo, score, ways):
    _gold = score.of_question(loaded[(ways[0], "test")], "approved")
    mo.stop(not _gold, mo.md("This repo has no question `approved`."))
    _approved = sum(row["gold"] == "ja" for row in _gold)
    _rows = [{"label": "appeals that were approved", "value": _approved, "text": f"{_approved:,}"}]
    for _way in ways:
        _says = sum(row["answer"] == "ja" for row in score.of_question(loaded[(_way, "test")], "approved"))
        _rows.append({"label": f"{score.WAYS[_way]} says approved", "value": _says, "text": f"{_says:,}"})
    bar_chart(_rows, "court cases", ",d", _approved * 1.15)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Can the confidence be trusted?

    A system is calibrated when its confidence matches how often it is
    right: of all answers given with 80% confidence, 80% should be right.

    Pick a way and a question. The decisions are sorted into ten bins by
    confidence, and each dot is one bin. Its position to the right is the
    mean confidence, its height is the share of right answers, its size is
    the number of decisions. On the dashed line confidence and accuracy
    agree. Below the line the system is too sure of itself.
    """)
    return


@app.cell(hide_code=True)
def _(mo, questions, score, ways):
    way_choice = mo.ui.dropdown(
        options={score.WAYS[way]: way for way in ways}, value=score.WAYS[ways[-1]], label="Way"
    )
    question_choice = mo.ui.dropdown(options=questions, value=questions[-1], label="Question")
    mo.hstack([way_choice, question_choice], justify="start", gap=2)
    return question_choice, way_choice


@app.cell(hide_code=True)
def _(loaded, question_choice, score, way_choice):
    chosen = score.of_question(loaded[(way_choice.value, "test")], question_choice.value)
    _calibration = score.of_question(loaded.get((way_choice.value, "calibration"), []), question_choice.value)
    fitted = score.fit_temperature(_calibration) if _calibration else None
    return chosen, fitted


@app.cell(hide_code=True)
def _(fitted, mo):
    temperature = mo.ui.slider(
        start=0.25,
        stop=20,
        step=0.05,
        value=1.0,
        label="Temperature",
        show_value=True,
        debounce=True,
        full_width=True,
    )
    if fitted is None:
        _hint = "This way gives one stated confidence per answer. There is no distribution to rescale, so the slider changes nothing."
    else:
        _hint = (
            f"The temperature with the lowest log loss on the calibration split is **{fitted:.2f}**. "
            "Move the slider there. A temperature above 1 lowers the confidence, below 1 raises it. "
            "It never changes an answer."
        )
    mo.vstack([temperature, mo.md(_hint)])
    return (temperature,)


@app.cell(hide_code=True)
def _(alt, chosen, mo, score, temperature):
    def _diagram(points, title):
        table = score.reliability(points)
        line = (
            alt.Chart(alt.Data(values=[{"x": 0, "y": 0}, {"x": 1, "y": 1}]))
            .mark_line(color="#8a8a86", strokeDash=[4, 4])
            .encode(x="x:Q", y="y:Q")
        )
        dots = (
            alt.Chart(alt.Data(values=table))
            .mark_circle(color="#2a78d6", opacity=0.9)
            .encode(
                x=alt.X("confidence:Q", title="mean confidence", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
                y=alt.Y("right:Q", title="share of right answers", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
                size=alt.Size("count:Q", legend=None, scale=alt.Scale(range=[80, 1400])),
                tooltip=[
                    alt.Tooltip("bin:N", title="confidence bin"),
                    alt.Tooltip("count:Q", title="decisions", format=",d"),
                    alt.Tooltip("confidence:Q", title="mean confidence", format=".1%"),
                    alt.Tooltip("right:Q", title="right", format=".1%"),
                ],
            )
        )
        return alt.layer(line, dots).properties(width=300, height=300, title=title)

    _versions = {
        "as delivered": score.pairs(chosen),
        f"with temperature {temperature.value:.2f}": score.pairs(score.with_temperature(chosen, temperature.value)),
    }
    _numbers = []
    for _name, _points in _versions.items():
        _numbers.append(
            {
                "version": _name,
                "mean confidence": f"{sum(c for c, _ in _points) / len(_points):.1%}",
                "right": f"{sum(r for _, r in _points) / len(_points):.1%}",
                "calibration gap, points": f"{score.calibration_error(_points) * 100:.1f}",
                "Brier score": f"{score.brier(_points):.3f}",
            }
        )
    mo.vstack(
        [
            alt.hconcat(*[_diagram(points, name) for name, points in _versions.items()]),
            mo.ui.table(_numbers, selection=None, pagination=False),
        ]
    )
    return


@app.cell(hide_code=True)
def _(bar_chart, chosen, mo, score):
    _table = score.reliability(score.pairs(chosen))
    _rows = [{"label": entry["bin"], "value": entry["count"], "text": f"{entry['count']:,}"} for entry in _table]
    mo.vstack(
        [
            mo.md("How the confidence is spread, as delivered. Each bar is one of the ten bins:"),
            bar_chart(_rows, "decisions", ",d", max(row["value"] for row in _rows) * 1.2),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Decide automatically above a confidence

    This is what a calibrated confidence is for. Above a threshold the
    system decides alone, below it a person looks at the case. Ways 2 and 3
    use their fitted temperature here, way 1 its stated confidence.
    """)
    return


@app.cell(hide_code=True)
def _(mo, questions):
    threshold = mo.ui.slider(
        start=0.5, stop=0.99, step=0.01, value=0.9, label="Threshold", show_value=True, debounce=True
    )
    threshold_question = mo.ui.dropdown(options=questions, value=questions[0], label="Question")
    mo.hstack([threshold_question, threshold], justify="start", gap=2)
    return threshold, threshold_question


@app.cell(hide_code=True)
def _(COLOURS, alt, loaded, mo, score, threshold, threshold_question, ways):
    _curve, _table = [], []
    for _way in ways:
        _rows = score.of_question(loaded[(_way, "test")], threshold_question.value)
        _calibration = score.of_question(loaded.get((_way, "calibration"), []), threshold_question.value)
        _fitted = score.fit_temperature(_calibration) if _calibration else None
        _points = score.pairs(score.with_temperature(_rows, _fitted) if _fitted is not None else _rows)
        for _step in range(50, 100):
            _share, _right = score.decided_above(_points, _step / 100)
            if _right is not None:
                _curve.append(
                    {"way": score.WAYS[_way], "threshold": _step / 100, "decided": _share, "right": _right}
                )
        _share, _right = score.decided_above(_points, threshold.value)
        _table.append(
            {
                "way": score.WAYS[_way],
                "temperature": "stated confidence" if _fitted is None else f"{_fitted:.2f}",
                "cases decided": f"{_share:.0%}",
                "of those right": "none decided" if _right is None else f"{_right:.1%}",
            }
        )
    _names = [score.WAYS[way] for way in ways]
    _colour = alt.Color(
        "way:N", scale=alt.Scale(domain=_names, range=COLOURS[: len(_names)]), legend=alt.Legend(title=None, orient="top")
    )
    _lowest = min(row["right"] for row in _curve)
    _base = alt.Chart(alt.Data(values=_curve)).encode(
        x=alt.X("decided:Q", title="share of the cases decided", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y(
            "right:Q",
            title="share right among those",
            axis=alt.Axis(format=".0%"),
            scale=alt.Scale(domain=[max(0.0, _lowest - 0.05), 1]),
        ),
        color=_colour,
        tooltip=[
            alt.Tooltip("way:N"),
            alt.Tooltip("threshold:Q", format=".2f"),
            alt.Tooltip("decided:Q", title="decided", format=".0%"),
            alt.Tooltip("right:Q", title="right", format=".1%"),
        ],
    )
    _lines = _base.mark_line(strokeWidth=2)
    _marks = _base.transform_filter(alt.datum.threshold == round(threshold.value, 2)).mark_point(
        filled=True, size=140, stroke="white", strokeWidth=2, opacity=1
    )
    mo.vstack(
        [
            mo.ui.table(_table, selection=None, pagination=False),
            mo.md(
                "Each line runs through all thresholds from 0.50 to 0.99. The dot marks the threshold of the slider. "
                "A good confidence gives a line that rises to the left: the fewer cases the system keeps, the more of them are right."
            ),
            alt.layer(_lines, _marks).properties(width=520, height=300),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Things to try

    1. **Find the temperature yourself.** In step 4, pick way 2 and the
       question `approved`. Move the slider until the dots lie on the dashed
       line. How far is your value from the fitted one?
    2. **Look at where the dots end up.** With the fitted temperature for
       way 2 on `approved`, in which bins do the decisions lie? What does
       that say about how much the model knows?
    3. **Compare the spread of the confidence** of way 1 and way 3 on
       `approved`. Which values does way 1 use, and how often?
    4. **Find a threshold for `law_area`** in step 5 where a way decides at
       least 75% of the cases and is right in 99% of them. Does the same
       exist for `approved`?
    5. **Put in your own answers repo** at the top. Do your numbers match
       the first walkthrough? For ways 2 and 3 they should, exactly.

    Chapter 5 asks the question this notebook leaves open: can training on
    Swiss court cases move the outcome question above its baseline?
    """)
    return


if __name__ == "__main__":
    app.run()
