# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "huggingface_hub>=1.0",
#     "datasets>=4",
# ]
# ///
"""Chapter 3: way 1 to get a decision, a hosted LLM writes JSON.

Sends each case to a large chat model through Inference Providers and asks
for the answers as JSON. No GPU and no model download: the model runs at a
provider, Hugging Face routes the request and bills it.

Run it from the repository root:

    uv run scripts/three_ways_hosted.py --repo YOUR_NAME/swiss-german-decisions

Add --dry-run to see the prompt of the first case without sending anything.
Add --schema to let the provider enforce the allowed answers with a JSON schema.
"""

import argparse
import json
import sys
import time
from pathlib import Path

# The cases live in the Job script, because a Job receives only that one file.
from three_ways_gpu import load_cases, short

MODEL = "google/gemma-4-31B-it"
SYSTEM = (
    "You make decisions about a text. Answer every question about it. "
    "Reply with one JSON object and nothing else."
)


def describe(name: str, question: dict) -> str:
    """One question as the model reads it."""
    lines = [f'"{name}": {question["instructions"]}']
    if question["type"] == "choice":
        lines.append("  Choose exactly one of these options:")
        for option, description in question["criteria"].items():
            lines.append(f"  - {option}" + (f": {description}" if description else ""))
    elif question["type"] == "score":
        lines.append("  Choose exactly one of these levels, listed from lowest to highest:")
        lines += [f"  - {level}" for level in question["criteria"]]
    else:
        lines.append("  Answer true or false.")
        for value, description in (question.get("criteria") or {}).items():
            lines.append(f"  - {value}: {description}")
    return "\n".join(lines)


def build_messages(case: dict) -> list[dict]:
    """The chat messages for one case: the text, the questions, the form of the reply."""
    placeholders = {"choice": '"<one option>"', "score": '"<one level>"', "noul": "<true or false>"}
    form = ", ".join(
        f'"{name}": {{"answer": {placeholders[question["type"]]}, "confidence": <number from 0 to 1>}}'
        for name, question in case["questions"].items()
    )
    questions = "\n\n".join(describe(name, question) for name, question in case["questions"].items())
    user = (
        f"Text:\n{case['state']}\n\n"
        f"Questions:\n\n{questions}\n\n"
        f"Reply in this form, with your own values:\n{{{form}}}"
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def build_schema(questions: dict) -> dict:
    """A JSON schema that allows only the options of each question as answers."""
    properties = {}
    for name, question in questions.items():
        if question["type"] == "noul":
            answer = {"type": "boolean"}
        else:
            answer = {"type": "string", "enum": list(question["criteria"])}
        properties[name] = {
            "type": "object",
            "properties": {"answer": answer, "confidence": {"type": "number"}},
            "required": ["answer", "confidence"],
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": properties,
        "required": list(questions),
        "additionalProperties": False,
    }


def extract_json(text: str) -> dict | None:
    """The JSON object in a reply, also when the model wrapped it in other text."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def check_reply(parsed: dict | None, questions: dict) -> tuple[dict, list[str]]:
    """Turn a reply into answers, and list everything that is wrong with it."""
    if parsed is None:
        return {}, ["the reply is not JSON"]
    answers, problems = {}, []
    for name, question in questions.items():
        entry = parsed.get(name)
        if not isinstance(entry, dict) or "answer" not in entry:
            problems.append(f"{name}: no answer")
            continue
        answer = entry["answer"]
        if question["type"] == "noul":
            valid = isinstance(answer, bool)
        else:
            valid = isinstance(answer, str) and answer in question["criteria"]
        if not valid:
            problems.append(f"{name}: {answer!r} is not one of the allowed answers")
            continue
        confidence = entry.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            problems.append(f"{name}: no usable confidence")
            confidence = None
        if question["type"] == "noul":
            answer = "ja" if answer else "nein"
        answers[name] = {"answer": answer, "confidence": confidence}
    return answers, problems


def explain(error: Exception, schema: bool) -> str:
    """A hint for the errors a first call usually runs into."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    if schema and status in (400, 422):
        return "This provider may not accept a JSON schema. Try another one with --provider."
    hints = {
        401: "No valid token. Run `hf auth login`.",
        403: (
            "The token may not call Inference Providers. Open huggingface.co/settings/tokens, edit the "
            'token and tick "Make calls to Inference Providers".'
        ),
        402: "The included credits are used up. See huggingface.co/settings/billing.",
    }
    return hints.get(status, "See the message above.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", required=True, help="your dataset from chapter 2, YOUR_NAME/swiss-german-decisions")
    parser.add_argument("--model", default=MODEL, help="a chat model served by Inference Providers")
    parser.add_argument("--provider", default="auto", help="a provider name, or auto for the first one available")
    parser.add_argument("--schema", action="store_true", help="send a JSON schema that allows only the options")
    parser.add_argument("--out", help="where the results are saved, by default a file in build/three_ways/")
    parser.add_argument("--dry-run", action="store_true", help="print the prompt of the first case and stop")
    args = parser.parse_args()
    out = Path(args.out or f"build/three_ways/{'hosted_schema' if args.schema else 'hosted'}.json")

    cases = load_cases(args.repo)
    if args.dry_run:
        for message in build_messages(cases[0]):
            print(f"----- {message['role']} -----\n{message['content']}\n")
        if args.schema:
            print("----- schema -----")
            print(json.dumps(build_schema(cases[0]["questions"]), ensure_ascii=False, indent=1))
        return

    from huggingface_hub import InferenceClient

    client = InferenceClient(provider=args.provider)
    records = []
    for case in cases:
        options = {}
        if args.schema:
            # The same prompt as without a schema. The only difference is that
            # the provider now refuses every token that would break the schema.
            schema = {"name": "decision", "schema": build_schema(case["questions"]), "strict": True}
            options["response_format"] = {"type": "json_schema", "json_schema": schema}
        start = time.time()
        try:
            response = client.chat_completion(
                messages=build_messages(case), model=args.model, max_tokens=1000, temperature=0, **options
            )
        except Exception as error:
            print(f"\nThe request failed: {type(error).__name__}: {error}")
            sys.exit(explain(error, args.schema))
        seconds = time.time() - start
        reply = response.choices[0].message.content or ""
        answers, problems = check_reply(extract_json(reply), case["questions"])
        usage = response.usage

        print(f"\n[{case['name']}] {short(case['state'])}")
        print(f"    reply          {short(reply, 160)}")
        for name in case["questions"]:
            if name in answers:
                confidence = answers[name]["confidence"]
                says = f", says {confidence:.2f}" if confidence is not None else ""
                print(f"    {name:<14} {answers[name]['answer']}{says}   (correct: {case['correct'][name]})")
        for problem in problems:
            print(f"    problem        {problem}")
        print(f"    {usage.prompt_tokens} tokens in, {usage.completion_tokens} tokens out, {seconds:.1f} seconds")

        records.append(
            {
                "way": "hosted",
                "case": case["name"],
                "text": short(case["state"]),
                "correct": case["correct"],
                "reply": reply,
                "answers": answers,
                "problems": problems,
                "seconds": round(seconds, 3),
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
            }
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "way": "hosted",
        "model": args.model,
        "provider": args.provider,
        "schema": args.schema,
        "cases": records,
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
