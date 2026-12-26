"""Generate short, checked answers with a local OpenAI-compatible llama-server."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from distill_tasks import teacher_requests

INSTRUCTION = (
    "Solve this problem. In 'explanation', give a short English sentence explaining the calculation "
    "using the actual numbers. No markdown. In 'answer', put the final integer without units."
)
FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "solution",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"explanation": {"type": "string"}, "answer": {"type": "integer"}},
            "required": ["explanation", "answer"],
            "additionalProperties": False,
        },
    },
}


def checked_answer(question, content):
    """Check the final answer. This does not certify the teacher's explanation."""
    try:
        obj = json.loads(content)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict) or type(obj.get("answer")) is not int:
        return None
    if str(obj["answer"]) != question["expected"] or not isinstance(obj.get("explanation"), str):
        return None
    sentence = " ".join(obj["explanation"].split())
    if not 15 <= len(sentence) <= 320 or not any(c.isalpha() for c in sentence) or "<|" in sentence:
        return None
    return f"{sentence}\nFinal: {obj['answer']}"


def student_prompt(question):
    return question["prompt"] + " Explain briefly, then give the number after 'Final:'."


def ask(question, port, model):
    # Only the question goes to the local teacher. Never send the answer key.
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": question["prompt"]}],
        "temperature": 0, "max_tokens": 112, "response_format": FORMAT,
    }
    req = Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(req, timeout=120) as response:
        reply = json.load(response)
    choice = reply["choices"][0]
    if choice["finish_reason"] != "stop":
        return None
    answer = checked_answer(question, choice["message"]["content"])
    if answer is None:
        return None
    return {**question, "prompt": student_prompt(question),
            "source": "teacher", "answer": answer, "model": model}


def generate(output, count, seed, model, port, jobs):
    if count <= 0 or jobs <= 0:
        raise ValueError("Positive counts and parallelism required")
    questions = teacher_requests(3 * count, seed)
    by_key = {q["key"]: q for q in questions}
    saved = set()
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            q = by_key.get(row["key"])
            if (not q or row["model"] != model or row["key"] in saved
                    or row["prompt"] != student_prompt(q) or row["expected"] != q["expected"]
                    or not row["answer"].endswith("\nFinal: " + q["expected"])):
                raise ValueError("Incompatible cached teacher rows. Use a fresh output path.")
            saved.add(row["key"])
    if len(saved) > count:
        raise ValueError("More cached answers than requested")
    pending = [q for q in questions if q["key"] not in saved]
    attempted = 0
    start = time.monotonic()
    with output.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(max_workers=jobs) as pool:
        while len(saved) < count and attempted < len(pending):
            batch = pending[attempted:attempted + min(jobs * 4, count - len(saved))]
            for row in pool.map(lambda q: ask(q, port, model), batch):
                if row is not None and row["key"] not in saved:
                    print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                    saved.add(row["key"])
            attempted += len(batch)
            print(f"accepted={len(saved)}/{count} requests_this_run={attempted} elapsed_s={time.monotonic()-start:.1f}", flush=True)
    if len(saved) != count:
        raise ValueError(f"Only {len(saved)} correct answers. No substitution from other sources.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1050)
    parser.add_argument("--seed", type=int, default=889)
    parser.add_argument("--model", required=True, help="Name or alias of the local teacher")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    generate(args.output, args.count, args.seed, args.model, args.port, args.jobs)
