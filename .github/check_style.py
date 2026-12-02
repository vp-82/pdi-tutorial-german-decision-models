"""Check a chapter against the countable rules of .github/STYLE.md.

    python .github/check_style.py                 chapters, README, platform page and style guide
    python .github/check_style.py 03-three-ways-to-decide.md
    python .github/check_style.py --wrap 03-three-ways-to-decide.md

The first two forms only read. They print what breaks a rule and end with exit code 1 if
anything does. In a chapter that includes a script without a link, a first Job without a
link to the list of Jobs, and a missing sentence on where to run the commands. Lines under "Look at these" are patterns that are often wrong and sometimes
fine. They do not change the exit code.

--wrap rewrites the file: prose is wrapped at 96 characters. Tables, code blocks, headings
and HTML lines stay as they are.
"""

import re
import sys
import textwrap
from pathlib import Path

WIDTH = 96
MAX_WORDS = 90
MAX_NODES = 12

CHAPTER_SECTIONS = [
    "What this is about",
    "The case",
    "What runs when",
    "The map",
    "Before you start",
    "What you have now",
    "What the result depends on",
    "Exercises",
    "If something goes wrong",
    "Tested",
]
OPTIONAL_SECTIONS = {"The case", "What runs when"}
STEP_BLOCKS = [
    "Starting point",
    "In the browser",
    "In the editor",
    "Commands",
    "While you wait",
    "In the output",
    "What it means",
]
BOX_TITLES = {
    "NOTE": ("At the end of this chapter", "In this step"),
    "IMPORTANT": ("Check yourself",),
    "WARNING": ("Waiting for a GPU", "Prices and plans change"),
    "TIP": ("The result", "Essential"),
}

# One thing has one name. The left side is not used, the right side says what to write.
TERMS = {
    r"\bhosted models?\b": "the hosted LLM",
    r"\b(large|full|big) LLMs?\b": "the hosted LLM, or an LLM",
    r"\bplain chat models?\b": "the plain model",
    r"\byour (own )?(machine|laptop)\b": "your computer",
    r"\bflavours?\b": "flavor, as the tool writes it",
    r"\bkinds? of hardware\b": "flavor",
    r"\bmajority baseline\b": "baseline",
    r"(?<![\"'])\bsubsets?\b(?![\"'])": "config",
    r"\b(your|a|the|no|this) token\b": "access token, if the credential is meant",
    r"\bsections? \d": "step, with the number of the step",
    r"\bNote \d": "the table at the end or a details block",
    r"\bExpected output\b": "the block In the output",
    r"\bDone when\b": "the boxes Check yourself",
}

# Names that hold for one file only.
TERMS_IN = {
    "00-teaser.md": {r"\bsmall model\b": "the small decision model"},
}

# The idea of the tutorial is quoted in the words in which it was stated.
IDEA = "than a full LLM"

# What a chapter links and says, from the reviews of chapters 0 to 4.
ROOT_SENTENCE = "Run every command from the root of this repository."
JOBS_LIST = "https://huggingface.co/settings/jobs"
NOTEBOOK_STEP = "01-explore-the-hub.md#6-the-same-step-as-a-notebook"
SCRIPT = r"(?:scripts|notebooks)/[\w.]+\.py"

# Patterns of section 5 of the style guide. Often wrong, sometimes fine.
LOOK_AT = {
    "announces structure": r"(?i:\b(two|three|four|five|six|seven) (things|conditions|points|reasons)\b|\bthe following\b)|\bFirst,|\bSecond,",
    "punchline": r"(?i)\b(That|This) is the (point|proof|price|reason|idea|difference|lesson)\b|\bExactly that\b",
    "figurative word": r"(?i)\b(floor|ceiling|pays? off|takes? .{0,20} apart|wins?\b|catch(es)? up|buys?\b|hang(s)? on|at face value|rule of thumb)",
    "fragment": r"(?:(?<=[.!?] )|^)[A-Z][\w'`-]*(?: [\w'`%-]+){0,2}\.(?= |$)",
    "a way, where a system may be meant": r"(?i)\b(a|any) way (is|has|answers|gives|decides|returns)\b",
    "a plan or an allowance": r"(?i)\b(monthly credits?|free credits?|free tier|included credits?|free allowance)\b",
}

FENCE = re.compile(r"^\s*(?:>\s?)*\s*(`{3,})")
PREFIX = re.compile(r"^(\s*(?:>\s?)*)(\s*(?:[-*] (?:\[[ x]\] )?|\d+\. )?)(.*)$")
CODE_SPAN = re.compile(r"`[^`]*`")


def classify(lines):
    """Yield (number, kind, line). Kinds: code, table, heading, html, blank, box, prose."""
    fence = None
    for number, line in enumerate(lines, 1):
        match = FENCE.match(line)
        if fence:
            yield number, "code", line
            if match and match.group(1) == fence:
                fence = None
            continue
        if match:
            fence = match.group(1)
            yield number, "code", line
            continue
        body = PREFIX.match(line).group(1)
        rest = line[len(body):]
        stripped = rest.strip()
        if not stripped:
            yield number, "blank", line
        elif stripped.startswith("|"):
            yield number, "table", line
        elif stripped.startswith("#"):
            yield number, "heading", line
        elif stripped.startswith("<") and not stripped.startswith("<http"):
            yield number, "html", line
        elif stripped.startswith("[!"):
            yield number, "box", line
        else:
            yield number, "prose", line


def paragraphs(lines):
    """Join wrapped prose lines. Yield (first line number, text without its prefix)."""
    start, parts, lead = None, [], None
    for number, kind, line in classify(lines):
        quote, marker, text = PREFIX.match(line).groups()
        new_item = bool(marker.strip())
        if kind != "prose" or new_item or (parts and quote.strip() != lead):
            if parts:
                yield start, " ".join(parts)
            start, parts, lead = None, [], None
        if kind == "prose":
            if not parts:
                start, lead = number, quote.strip()
            parts.append(text.strip())
    if parts:
        yield start, " ".join(parts)


def wrap_line(line):
    """One prose line as a list of lines of at most WIDTH characters. A code span is never broken."""
    quote, marker, body = PREFIX.match(line).groups()
    lead = len(marker) - len(marker.lstrip())
    bullet = marker.lstrip().startswith(("-", "*"))
    hang = (lead + (2 if bullet else len(marker.lstrip()))) if marker else 0
    body = CODE_SPAN.sub(lambda m: m.group(0).replace(" ", "\x00"), body)
    parts = textwrap.wrap(
        body,
        width=WIDTH,
        initial_indent=quote + marker,
        subsequent_indent=quote + " " * hang,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return [part.replace("\x00", " ") for part in parts]


def wrap(text):
    """Wrap prose at WIDTH. Tables, code blocks, headings and HTML lines stay as they are."""
    out = []
    for _, kind, line in classify(text.splitlines()):
        out.extend(wrap_line(line) if kind == "prose" and len(line) > WIDTH else [line])
    return "\n".join(out) + "\n"


def without_code(text):
    return CODE_SPAN.sub("`code`", text)


def check(path):
    text = Path(path).read_text()
    lines = text.splitlines()
    kinds = list(classify(lines))
    problems, hints = [], []
    is_chapter = bool(re.match(r"\d\d-", Path(path).name))
    is_guide = Path(path).name == "STYLE.md"

    for number, kind, line in kinds:
        if kind == "prose" and len(line) > WIDTH and len(wrap_line(line)) > 1:
            problems.append(f"{number}: line of {len(line)} characters, run --wrap")
        if kind in ("prose", "table", "heading", "html") and ";" in without_code(line):
            problems.append(f"{number}: semicolon")
        if kind in ("prose", "table", "heading"):
            for pattern, better in {**TERMS, **TERMS_IN.get(Path(path).name, {})}.items():
                found = re.search(pattern, without_code(line), re.IGNORECASE)
                if found and IDEA not in line and not is_guide:
                    problems.append(f"{number}: '{found.group(0)}', write {better}")

    for number, paragraph in paragraphs(lines):
        words = len(paragraph.split())
        if words > MAX_WORDS:
            problems.append(f"{number}: paragraph of {words} words, the limit is {MAX_WORDS}")
        plain = without_code(paragraph)
        for name, pattern in LOOK_AT.items():
            for found in re.finditer(pattern, plain):
                hints.append(f"{number}: {name}: {plain[max(0, found.start() - 30):found.end() + 30]}")

    for block in re.findall(r"```mermaid\n(.*?)```", text, re.S):
        nodes = set(re.findall(r"(?m)(?:^|\s|>|\|)\s*([A-Za-z]\w*)[\[\(\{]", block)) - {"flowchart", "graph", "subgraph"}
        if len(nodes) > MAX_NODES:
            problems.append(f"diagram with {len(nodes)} nodes, the limit is {MAX_NODES}")

    boxes = []
    for index, (number, kind, line) in enumerate(kinds):
        if kind != "box":
            continue
        name = re.search(r"\[!(\w+)\]", line).group(1)
        title_line = kinds[index + 1][2] if index + 1 < len(kinds) else ""
        title = re.search(r"\*\*(.+?)\*\*", title_line)
        title = title.group(1).rstrip(".:") if title else ""
        boxes.append((number, name, title))
        if name not in BOX_TITLES:
            problems.append(f"{number}: box [!{name}] is not used in this tutorial")
        elif title not in BOX_TITLES[name]:
            problems.append(f"{number}: box [!{name}] with the title '{title}', allowed: {', '.join(BOX_TITLES[name])}")

    if [title for _, _, title in boxes].count("The result") > 1:
        problems.append("more than one box 'The result'")
    if [title for _, _, title in boxes].count("Essential") > 3:
        problems.append("more than three boxes 'Essential'")

    if is_chapter:
        heads = [(number, line[3:].strip()) for number, kind, line in kinds if kind == "heading" and line.startswith("## ")]
        named = [title for _, title in heads if not re.match(r"\d+[a-z]?\. ", title)]
        wanted = [s for s in CHAPTER_SECTIONS if s in named or s not in OPTIONAL_SECTIONS]
        if named != wanted:
            problems.append(f"sections are {named}, expected {wanted}")
        if not boxes or boxes[0][2] != "At the end of this chapter":
            problems.append("the first box is not 'At the end of this chapter'")
        else:
            for number, kind, line in kinds[boxes[0][0] + 1:]:
                if not line.startswith(">"):
                    break
                if line.startswith("> - ") and not line.startswith("> - You "):
                    hints.append(f"{number}: the box at the top: a result that does not start with 'You'")

        bash = "\n".join(re.findall(r"```bash\n(.*?)```", text, re.S))
        for script in sorted(set(re.findall(rf"\b({SCRIPT})\b", bash))):
            if f"]({script})" not in text:
                problems.append(f"'{script}' stands in a command and is linked nowhere in the chapter")
        row = re.search(r"^\| \*\*Scripts\*\* \|(.*)$", text, re.M)
        if row:
            for script in re.findall(rf"`({SCRIPT})`", row.group(1)):
                if f"[`{script}`]({script})" not in row.group(1):
                    problems.append(f"the row 'Scripts' names '{script}' without a link")
            if not re.search(r"\bruns?\b", row.group(1)):
                problems.append("the row 'Scripts' does not say where the scripts run")
        if bash.strip() and ROOT_SENTENCE not in " ".join(text.split()):
            problems.append(f"the sentence '{ROOT_SENTENCE}' is missing")
        if re.search(r"\bhf jobs (uv )?run\b", bash) and JOBS_LIST not in text:
            problems.append(f"the chapter starts a Job and does not link {JOBS_LIST}")
        if "marimo edit" in bash and not Path(path).name.startswith("01-") and NOTEBOOK_STEP not in text:
            problems.append(f"the chapter opens a notebook and does not link {NOTEBOOK_STEP}")
        steps = [(number, title) for number, title in heads if re.match(r"\d+[a-z]?\. ", title)]
        ends = [number for number, _ in heads] + [len(lines) + 1]
        for number, title in steps:
            end = min(n for n in ends if n > number)
            inside = [(n, name, t) for n, name, t in boxes if number < n < end]
            titles = [t for _, _, t in inside]
            if titles.count("In this step") != 1 or titles.count("Check yourself") != 1:
                problems.append(f"{number}: step '{title}' needs one box 'In this step' and one 'Check yourself'")
            elif titles[0] != "In this step":
                problems.append(f"{number}: step '{title}' does not start with 'In this step'")
            if len(inside) > 3:
                problems.append(f"{number}: step '{title}' has {len(inside)} boxes")
            blocks = [
                (n, line.strip().strip("*"))
                for n, kind, line in kinds
                if number < n < end and kind == "prose" and re.fullmatch(r"\*\*[^*]+\*\*", line.strip())
            ]
            order = [STEP_BLOCKS.index(name) for _, name in blocks if name in STEP_BLOCKS]
            for n, name in blocks:
                if name not in STEP_BLOCKS:
                    problems.append(f"{n}: block '{name}' is not one of {', '.join(STEP_BLOCKS)}")
            if order != sorted(order):
                problems.append(f"{number}: step '{title}' has its blocks in another order than the style guide")
            check_at = [n for n, _, t in inside if t == "Check yourself"]
            meaning = [n for n, name in blocks if name == "What it means"]
            if check_at and meaning and meaning[0] < check_at[0]:
                problems.append(f"{number}: step '{title}' has 'What it means' before 'Check yourself'")
    return problems, hints


def main():
    args = sys.argv[1:]
    root = Path(__file__).resolve().parent.parent
    if args and args[0] == "--wrap":
        for name in args[1:]:
            path = Path(name)
            path.write_text(wrap(path.read_text()))
            print(f"wrapped {name}")
        return 0
    files = args or sorted(str(p.relative_to(root)) for p in root.glob("0*.md")) + [
        "README.md",
        "hugging-face-in-brief.md",
        ".github/STYLE.md",
    ]
    failed = False
    for name in files:
        problems, hints = check(root / name if not Path(name).is_absolute() else name)
        print(f"{name}: {'ok' if not problems else str(len(problems)) + ' to fix'}")
        for problem in problems:
            print(f"    {problem}")
        if hints:
            print(f"    Look at these, {len(hints)}:")
            for hint in hints:
                print(f"        {hint}")
        failed = failed or bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
