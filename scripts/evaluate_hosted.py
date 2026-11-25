# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "huggingface_hub>=1.0",
#     "datasets>=4",
# ]
# ///
"""Chapter 4: answer the court cases of the test split with a hosted LLM.

Way 1 from chapter 3, with a JSON schema: Gemma 4 31B through Inference
Providers. The script runs on your machine, the model runs at a provider.

    uv run scripts/evaluate_hosted.py --repo YOUR_NAME/swiss-german-decisions \
        --answers YOUR_NAME/swiss-german-decisions-answers

Start with --limit 100 to see what 100 court cases cost on your billing page.
The script keeps every reply in a file. Run it again and it goes on where it stopped.
"""

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluate_gpu import decision_rows, label, load_cases, save
from three_ways_hosted import MODEL, build_messages, build_schema, check_reply, explain, extract_json

WAY = "hosted"
# These errors do not go away by trying again: no token, no permission, no credits.
STOP_AT = (401, 402, 403)


local = threading.local()


def client_for(provider: str):
    """One client per thread, so that parallel requests do not share a connection."""
    if not hasattr(local, "client"):
        from huggingface_hub import InferenceClient

        local.client = InferenceClient(provider=provider)
    return local.client


def ask(case: dict, model: str, provider: str) -> dict:
    """Send one court case and return the reply with its tokens and its time."""
    schema = {"name": "decision", "schema": build_schema(case["questions"]), "strict": True}
    start = time.time()
    response = client_for(provider).chat_completion(
        messages=build_messages(case),
        model=model,
        max_tokens=1000,
        temperature=0,
        response_format={"type": "json_schema", "json_schema": schema},
    )
    return {
        "id": case["id"],
        "reply": response.choices[0].message.content or "",
        "seconds": round(time.time() - start, 3),
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
    }


def ask_with_retries(case: dict, model: str, provider: str, tries: int = 3) -> dict:
    """Try a case up to three times. Errors that will not go away stop the run."""
    for attempt in range(1, tries + 1):
        try:
            return ask(case, model, provider)
        except Exception as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            if status in STOP_AT:
                raise
            if attempt == tries:
                return {"id": case["id"], "error": f"{type(error).__name__}: {str(error)[:200]}"}
            time.sleep(5 * attempt)


def to_rows(case: dict, record: dict) -> list[dict]:
    """Turn the reply to one court case into one row per question."""
    if "error" in record:
        rows = decision_rows(case, None, 0.0, record["error"])
        return [{**row, "prompt_tokens": None, "completion_tokens": None} for row in rows]
    answers, problems = check_reply(extract_json(record["reply"]), case["questions"])
    chances = {}
    for name, answer in answers.items():
        # The model states one answer and one confidence. That is all there is,
        # so the "distribution" of way 1 holds a single entry.
        chances[name] = {label(answer["answer"]): answer["confidence"]}
    rows = decision_rows(case, chances, record["seconds"], " | ".join(problems))
    for row in rows:
        row["prompt_tokens"] = record["prompt_tokens"]
        row["completion_tokens"] = record["completion_tokens"]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", required=True, help="your dataset from chapter 2, YOUR_NAME/swiss-german-decisions")
    parser.add_argument("--answers", help="dataset repo for the answers, YOUR_NAME/swiss-german-decisions-answers")
    parser.add_argument("--out", default="build/answers", help="local folder for the replies and the answers")
    parser.add_argument("--private", action="store_true", help="create the answers repo as private")
    parser.add_argument("--split", default="test", help="the split to answer")
    parser.add_argument("--limit", type=int, help="only the first cases of the split")
    parser.add_argument("--model", default=MODEL, help="a chat model served by Inference Providers")
    parser.add_argument("--provider", default="auto", help="a provider name, or auto for the first one available")
    parser.add_argument("--workers", type=int, default=4, help="requests sent at the same time")
    args = parser.parse_args()

    cases = load_cases(args.repo, args.split, args.limit)
    replies_file = Path(args.out) / WAY / f"{args.split}.replies.jsonl"
    replies_file.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if replies_file.exists():
        for line in replies_file.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if "error" not in record:
                done[record["id"]] = record
    todo = [case for case in cases if case["id"] not in done]
    print(f"{len(cases):,} court cases, {len(cases) - len(todo):,} already answered, {len(todo):,} to send")

    if todo:
        started = time.time()
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool, replies_file.open("a", encoding="utf-8") as file:
                results = pool.map(lambda case: ask_with_retries(case, args.model, args.provider), todo)
                for number, record in enumerate(results, start=1):
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    file.flush()
                    if "error" not in record:
                        done[record["id"]] = record
                    if number % 50 == 0 or number == len(todo):
                        print(f"    {number:,} of {len(todo):,} sent, {time.time() - started:.0f} seconds", flush=True)
        except Exception as error:
            print(f"\nThe run stopped: {type(error).__name__}: {error}")
            print("Replies up to here are kept. Run the script again to go on.")
            sys.exit(explain(error, schema=True))

    rows = []
    for case in cases:
        rows += to_rows(case, done.get(case["id"], {"id": case["id"], "error": "no reply after three tries"}))
    unusable = sum(1 for row in rows if row["problem"])
    tokens_in = sum(record["prompt_tokens"] for record in done.values())
    tokens_out = sum(record["completion_tokens"] for record in done.values())
    print(f"\n{len(done):,} replies, {tokens_in:,} tokens in, {tokens_out:,} tokens out")
    print(f"{unusable:,} of {len(rows):,} decisions have no usable answer")
    save(rows, WAY, args.split, args)


if __name__ == "__main__":
    main()
