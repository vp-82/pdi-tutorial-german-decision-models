# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "datasets>=4",
#     "huggingface_hub>=1.0",
#     "altair",
# ]
#
# [tool.marimo.runtime]
# on_cell_change = "autorun"
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Chapter 2: how the dataset is built")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 2: how the dataset is built, step by step

    This notebook belongs to chapter 2 of the walkthrough. The script
    `scripts/build_dataset.py` turns Swiss court cases into the rows you
    published. Here you follow one court case through the same functions,
    and you see why the script samples the way it does.

    How to use it:

    - Run all cells with the button in the lower right corner, every time
      you open this notebook. Until then marimo shows no output, or the
      output of your last session.
    - Read from top to bottom. The functions shown in grey boxes are read
      from the script itself, so the notebook always shows the code that
      built your dataset.
    - The notebook reads one of the three source files, the smallest. If you
      ran the build in chapter 2, the file is already on your computer.
      Otherwise it is downloaded once (180 MB).
    - Nothing here costs money, and nothing changes your dataset.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Setup

    The functions are imported from the chapter's script. The notebook adds
    only what is needed to show them at work.
    """)
    return


@app.cell(hide_code=True)
def _():
    import collections
    import html
    import inspect
    import itertools
    import json
    import sys

    import altair as alt
    import marimo as mo
    import pyarrow.parquet as pq

    sys.path.insert(0, str(mo.notebook_dir().parent / "scripts"))
    from build_dataset import LAW_AREAS, filter_checks, read_cases, reservoir_sample, to_row

    def show_source(function):
        """Show a function of the script as it is written there."""
        return mo.md("```python\n" + inspect.getsource(function) + "```")

    def show_text(text: str, limit: int):
        """Show the start of a long text, with its line breaks."""
        cut = text[:limit] + (" [...]" if len(text) > limit else "")
        return mo.Html(f"<div style='white-space: pre-wrap'>{html.escape(cut)}</div>")

    return (
        LAW_AREAS,
        alt,
        collections,
        filter_checks,
        itertools,
        json,
        mo,
        pq,
        read_cases,
        reservoir_sample,
        show_source,
        show_text,
        to_row,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Read the source file once

    The source is `rcds/swiss_judgment_prediction_xl`. It comes as three
    compressed files. This notebook reads the middle one in time, with the
    cases from 2016 and 2017. In your dataset it became the calibration split.

    A court case holds two long texts. To keep the notebook light, the cell
    below stores every case without them, and keeps only the first 200 cases
    in full.
    """)
    return


@app.cell
def _(filter_checks, mo, read_cases):
    cases = []  # every court case, without the two long texts
    examples = []  # the first 200 court cases in full
    with mo.status.spinner(title="Reading the source file, about 37,000 court cases"):
        for _case in read_cases("validation"):
            if len(examples) < 200:
                examples.append(_case)
            _record = {
                key: value for key, value in _case.items() if key not in ("facts", "considerations")
            }
            _record["checks"] = filter_checks(_case)
            _record["usable"] = all(_record["checks"].values())
            cases.append(_record)
    usable = [case for case in cases if case["usable"]]
    return cases, examples, usable


@app.cell(hide_code=True)
def _(cases, mo, usable):
    mo.callout(
        mo.md(
            f"Read **{len(cases):,}** court cases. **{len(usable):,}** of them can become rows. "
            "Step 4 shows why the others cannot."
        ),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. One court case as it comes

    Pick one of the first 200 cases. The table shows its short fields, the
    two boxes below hold the long texts.
    """)
    return


@app.cell(hide_code=True)
def _(examples, mo):
    case_number = mo.ui.slider(
        start=1,
        stop=len(examples),
        value=1,
        label="Court case",
        show_value=True,
        debounce=True,
    )
    case_number
    return (case_number,)


@app.cell(hide_code=True)
def _(case_number, examples):
    current = examples[case_number.value - 1]
    return (current,)


@app.cell(hide_code=True)
def _(current, mo, show_text):
    _facts = current.get("facts") or ""
    _considerations = current.get("considerations") or ""
    _fields = [
        {"field": key, "value": str(value)}
        for key, value in current.items()
        if key not in ("facts", "considerations")
    ]
    mo.vstack(
        [
            mo.ui.table(_fields, selection=None, pagination=False),
            mo.accordion(
                {
                    f"facts: {len(_facts):,} characters": show_text(_facts, 2000),
                    f"considerations: {len(_considerations):,} characters": show_text(
                        _considerations, 1500
                    ),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    What the dataset takes from a case:

    - **`facts`** becomes the state. It describes what happened and what the
      parties ask for.
    - **`law_area`** and **`label`** become the correct answers to the two
      questions.
    - **`year`** and **`court`** are kept as extra columns.

    What it leaves out: **`considerations`**, the reasoning of the court.
    With the reasoning in the state, a model would read the outcome instead
    of predicting it.
    """)
    return


@app.cell(hide_code=True)
def _(filter_checks, mo, show_source):
    mo.vstack(
        [
            mo.md(r"""
    ## 4. The filter

    Not every court case can become a row. The script keeps a case only if
    it passes four checks.
    """),
            show_source(filter_checks),
            mo.md(r"""
    - **German.** The source also holds French and Italian cases.
    - **One of the four law areas.** About half of the German cases carry no
      law area. Without it there is no correct answer to the first question.
    - **Clear outcome** and **facts long enough.** The label has to be an
      approval or a dismissal, and the facts need at least 200 characters. In
      this file no case fails these two. They are safeguards: the script
      does not rely on something the source never promised.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(case_number, current, filter_checks, mo):
    _checks = filter_checks(current)
    _failed = [name for name, passed in _checks.items() if not passed]
    _rows = [{"check": name, "result": "passed" if passed else "failed"} for name, passed in _checks.items()]
    if _failed:
        _verdict = mo.callout(
            mo.md(f"Case {case_number.value} is **dropped**. Failed: {', '.join(_failed)}."),
            kind="warn",
        )
    else:
        _verdict = mo.callout(mo.md(f"Case {case_number.value} is **kept**."), kind="success")
    mo.vstack([mo.ui.table(_rows, selection=None, pagination=False), _verdict])
    return


@app.cell(hide_code=True)
def _(alt):
    def bar_chart(rows: list[dict], title: str, number_format: str, maximum: float, groups=None):
        """Horizontal bars with the value at the tip. `groups` puts one chart per group side by side."""
        labels = list(dict.fromkeys(row["label"] for row in rows))
        base = alt.Chart().encode(
            y=alt.Y("label:N", sort=None, title=None),
            x=alt.X(
                "value:Q",
                title=title,
                scale=alt.Scale(domain=[0, maximum]),
                axis=alt.Axis(format=number_format),
            ),
            tooltip=[alt.Tooltip("label:N", title="row"), alt.Tooltip("value:Q", format=number_format)],
        )
        bars = base.mark_bar(size=18, cornerRadiusEnd=4, color="#2a78d6")
        values = base.mark_text(align="left", dx=5).encode(text=alt.Text("value:Q", format=number_format))
        chart = alt.layer(bars, values, data=alt.Data(values=rows)).properties(
            width=420 if groups is None else 190, height=30 * len(labels) + 10
        )
        if groups is None:
            return chart
        return chart.facet(column=alt.Column("group:N", sort=groups, title=None))

    return (bar_chart,)


@app.cell(hide_code=True)
def _(bar_chart, cases, mo):
    _remaining = cases
    _rows = [{"label": "all court cases", "value": len(cases)}]
    for _position, _name in enumerate(cases[0]["checks"]):
        _remaining = [case for case in _remaining if case["checks"][_name]]
        _rows.append({"label": _name if _position == 0 else f"and {_name}", "value": len(_remaining)})
    mo.vstack(
        [
            mo.md("The four checks applied one after the other to the whole file:"),
            bar_chart(_rows, "court cases left", ",d", len(cases) * 1.15),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo, show_source, to_row):
    mo.vstack(
        [
            mo.md(r"""
    ## 5. From a court case to a row

    A case that passes the filter becomes one row. The row is a complete
    decision request: the state, the questions and the correct answers.
    """),
            show_source(to_row),
        ]
    )
    return


@app.cell(hide_code=True)
def _(case_number, current, filter_checks, json, mo, show_text, to_row):
    mo.stop(
        not all(filter_checks(current).values()),
        mo.callout(
            mo.md(
                f"Case {case_number.value} does not pass the filter, so it never becomes a row. "
                "Move the slider in step 3 to a case that is kept."
            ),
            kind="warn",
        ),
    )
    _row = to_row(current)
    _other = [
        {"column": key, "value": str(_row[key])} for key in ("id", "state_chars", "year", "court")
    ]
    mo.vstack(
        [
            mo.md(f"The row for case {case_number.value}:"),
            mo.ui.tabs(
                {
                    "state": show_text(_row["state"], 1200),
                    "questions": mo.json(json.loads(_row["questions"])),
                    "gold": mo.json(json.loads(_row["gold"])),
                    "other columns": mo.ui.table(_other, selection=None, pagination=False),
                }
            ),
            mo.md(
                "`questions` and `gold` are stored as JSON text. That keeps every row "
                "self-contained: a script can send it to a model without knowing the dataset."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Why not take the first 500 cases?

    The calibration split needs 500 rows, and the file holds many more usable
    cases. The simplest way would be to stop after the first 500. Compare
    that with a random sample of the same size.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    sample_size = mo.ui.slider(
        start=100, stop=2000, step=100, value=500, label="Sample size", show_value=True, debounce=True
    )
    seed = mo.ui.number(start=0, stop=9999, step=1, value=17, label="Seed")
    mo.hstack([sample_size, seed], justify="start", gap=2)
    return sample_size, seed


@app.cell(hide_code=True)
def _(reservoir_sample, sample_size, seed, usable):
    size = sample_size.value
    first_positions = list(range(size))
    random_positions = reservoir_sample(range(len(usable)), size, int(seed.value))
    first_rows = [usable[position] for position in first_positions]
    random_rows = [usable[position] for position in random_positions]
    return first_positions, first_rows, random_positions, random_rows, size


@app.cell(hide_code=True)
def _(LAW_AREAS, bar_chart, collections, first_rows, mo, random_rows, size, usable):
    _groups = {
        f"first {size:,} in file order": first_rows,
        f"random sample of {size:,}": random_rows,
        f"all {len(usable):,} usable cases": usable,
    }
    _chart_rows, _table_rows = [], []
    for _group, _rows in _groups.items():
        _areas = collections.Counter(row["law_area"] for row in _rows)
        for _area in LAW_AREAS:
            _chart_rows.append({"group": _group, "label": _area, "value": _areas[_area] / len(_rows)})
        _approved = sum(row["label"] == "approval" for row in _rows) / len(_rows)
        _table_rows.append(
            {
                "group": _group,
                "courts": len({row["court"] for row in _rows}),
                "appeals approved": f"{_approved:.1%}",
            }
        )
    _courts = [row["courts"] for row in _table_rows]
    mo.vstack(
        [
            mo.callout(
                mo.md(
                    f"The first {size:,} usable cases come from **{_courts[0]}** "
                    f"{'court' if _courts[0] == 1 else 'courts'}. The random sample covers "
                    f"**{_courts[1]}**. The file holds {_courts[2]}."
                ),
                kind="info",
            ),
            mo.md("Share of each law area:"),
            bar_chart(_chart_rows, "share of the cases", ".0%", 0.8, groups=list(_groups)),
            mo.ui.table(_table_rows, selection=None, pagination=False),
        ]
    )
    return


@app.cell(hide_code=True)
def _(cases, itertools, mo):
    _blocks = [
        {"block": number, "court": court, "court cases in a row": f"{len(list(group)):,}"}
        for number, (court, group) in enumerate(itertools.groupby(case["court"] for case in cases), start=1)
    ]
    mo.accordion(
        {
            f"Why the first rows differ: the file comes in {len(_blocks)} blocks, one court after the other": mo.ui.table(
                _blocks[:10], selection=None, pagination=False
            )
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A model measured on the first rows would be measured on one court and on
    a different mix of law areas. The result would say little about the rest.
    """)
    return


@app.cell(hide_code=True)
def _(mo, reservoir_sample, show_source):
    mo.vstack(
        [
            mo.md(r"""
    ## 7. Reservoir sampling

    A random sample usually needs the whole list in memory, or at least its
    length. The script has neither: it reads a compressed file row by row.
    Reservoir sampling solves this in one pass.
    """),
            show_source(reservoir_sample),
            mo.md(r"""
    The chart shows where the sampled cases sit in the file. The usable cases
    are cut into ten parts of equal size, from the start of the file to its end.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(bar_chart, first_positions, random_positions, size, usable):
    _groups = {
        f"first {size:,} in file order": first_positions,
        f"random sample of {size:,}": random_positions,
    }
    _part_size = len(usable) / 10
    _rows = []
    for _group, _positions in _groups.items():
        _counts = [0] * 10
        for _position in _positions:
            _counts[min(int(_position / _part_size), 9)] += 1
        for _part, _count in enumerate(_counts, start=1):
            _rows.append({"group": _group, "label": f"part {_part}", "value": _count})
    bar_chart(_rows, "sampled cases", ",d", size * 1.2, groups=list(_groups))
    return


@app.cell(hide_code=True)
def _(mo, pq, random_rows, seed, size):
    _path = mo.notebook_dir().parent / "build" / "swiss_de" / "calibration.parquet"
    if size != 500 or int(seed.value) != 17:
        _note = mo.callout(
            mo.md(
                "The script built your calibration split with sample size 500 and seed 17. "
                "Set both in step 6 to compare this sample with your build."
            ),
            kind="neutral",
        )
    elif not _path.exists():
        _note = mo.callout(
            mo.md(
                "No local build found. Run `uv run scripts/build_dataset.py` from the repository "
                "root, then run this cell again to compare."
            ),
            kind="neutral",
        )
    else:
        _built = sorted(pq.read_table(_path, columns=["id"])["id"].to_pylist())
        _same = _built == sorted(row["decision_id"] for row in random_rows)
        _note = mo.callout(
            mo.md(
                "This sample holds **exactly the 500 court cases** of the calibration split in your "
                "`build/` folder. Same file, same seed, same result."
                if _same
                else "This sample differs from the calibration split in your `build/` folder. "
                "That happens when the build ran with another size or seed."
            ),
            kind="success" if _same else "warn",
        )
    _note
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The seed makes the sample repeatable. Everyone who runs the script with
    seed 17 gets the same rows, so results from different people can be
    compared.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Things to try

    1. **Set the sample size to 100 and change the seed a few times.** How
       far do the shares of the random sample move? A small test set gives a
       noisy measurement. Chapter 4 comes back to this.
    2. **Raise the sample size step by step.** At which size do the first
       rows start to cover more than one court?
    3. **Find a case that is dropped.** Move the slider in step 3 until the
       filter rejects a case. Which check failed?
    4. **Read the considerations of one case.** How quickly would you know
       the outcome from that text alone?

    Write down what you find. Chapter 4 measures models on the test split,
    which is built the same way from the cases of 2018 to 2022.
    """)
    return


if __name__ == "__main__":
    app.run()
