"""Deterministic English questions with exact answers for offline distillation."""

import random

PROGRAM = ("count", "skip_count", "arithmetic", "sort", "logic", "copy")
TEACHER = ("inventory", "boxes", "queue", "pages", "change", "distance")
WORDS = ("milk", "moon", "stone", "lake", "beach", "paper", "leaf", "star",
         "chair", "song", "moss", "truck", "grass", "bell", "cloth")


def _numbers(values):
    return ", ".join(map(str, values))


def _program(task, rng):
    if task in ("count", "skip_count"):
        step = 1 if task == "count" else rng.randint(2, 9)
        start = rng.randint(1, 500 if step == 1 else 120)
        # Reserve the starting points used for counting in progress_probes.py.
        if start in (1, 4, 6, 7, 10, 13, 21, 29, 34, 46, 97):
            return None
        seq = range(start, start + 6 * step, step)
        return (
            f"{start}/{step}",
            f"Add {step} each time. Give the next three terms. {_numbers(seq[:3])},",
            _numbers(seq[3:]),
        )
    if task == "arithmetic":
        a, b = sorted(rng.sample(range(12, 100), 2), reverse=True)
        op = rng.choice("+-")
        answer = a + b if op == "+" else a - b
        key = f"{a}{op}{b}"
        if op == "+" and rng.choice((True, False)):
            a, b = b, a
        return key, f"What is {a} {op} {b}?", str(answer)
    if task == "sort":
        items = rng.sample(range(100), rng.randint(3, 6))
        answer = _numbers(sorted(items))
        prompt = "Sort these numbers in increasing order and separate them with commas. " + " ".join(map(str, items))
        return answer, prompt, answer
    if task == "logic":
        a, b, c = sorted(rng.sample(range(100), 3))
        x, low, high = rng.choice([(b, a, c), (b, a, c), (a, b, c), (c, a, b)])
        question = f"Is {x} strictly between {low} and {high}? Answer yes or no."
        return f"{x}/{low}/{high}", question, "yes" if low < x < high else "no"
    words = " ".join(rng.sample(WORDS, rng.randint(3, 6)))
    return words, f"Copy these words exactly. {words}", words


def _teacher(task, rng):
    # Keys encode the operands independently of names, story wording or distractors.
    name = rng.choice(("Asha", "Ben", "Cara", "David", "Eva", "Faye", "George", "Hana"))
    if task == "inventory":
        a, b = sorted(rng.sample(range(3, 26), 2))
        sold = rng.randint(2, a * b - 1)
        item = rng.choice(("apples", "oranges", "pears", "peaches"))
        question = f"{name} had {a} baskets with {b} {item} each and sold {sold} {item}. How many {item} are left?"
        return f"{a}*{b}-{sold}", question, a * b - sold
    if task == "boxes":
        n, size = rng.randint(20, 240), rng.randint(2, 18)
        question = (
            f"{name} needs to pack {n} books. Each box holds at most {size} books. "
            "What is the minimum number of boxes needed?"
        )
        return f"{n}/{size}", question, (n + size - 1) // size
    if task == "queue":
        front, back = rng.sample(range(2, 81), 2)
        question = (
            f"In a line, {front} people stand ahead of {name} and {back} stand behind. "
            f"How many people are in the line including {name}?"
        )
        return f"{min(front, back)}+{max(front, back)}+1", question, front + back + 1
    if task == "pages":
        first, last = sorted(rng.sample(range(1, 151), 2))
        question = (
            f"The book has {rng.randint(160, 300)} pages. {name} read pages {first} through "
            f"{last}, including both endpoints. How many pages did {name} read?"
        )
        return f"{last}-{first}+1", question, last - first + 1
    if task == "change":
        cash = rng.choice((20, 50, 100, 200))
        a, b = sorted(rng.sample(range(1, cash // 2), 2))
        question = (
            f"{name} gave the cashier {cash} dollars for two items priced at {a} and {b} dollars. "
            "There was no tax. How many dollars in change did the cashier give back?"
        )
        return f"{cash}-{a}-{b}", question, cash - a - b
    speed, hours = rng.randint(15, 95), rng.randint(2, 12)
    extra = rng.randint(1, 50)
    question = (
        f"{name} traveled at {speed} kilometers per hour for {hours} hours and then "
        "rested for 30 minutes. After the break, the trip continued for another "
        f"{extra} kilometers. How many kilometers did {name} travel in all?"
    )
    return f"{speed}*{hours}+{extra}", question, speed * hours + extra


def _generate(count, seed, tasks, build):
    if count < 0:
        raise ValueError("count must be nonnegative")
    rng = random.Random(seed)
    seen, rows = set(), []
    for i in range(count):
        task = tasks[i % len(tasks)]
        for _ in range(1000):
            candidate = build(task, rng)
            if candidate is None:
                continue
            operands, prompt, answer = candidate
            key = f"{task}/{operands}"
            if key not in seen:
                seen.add(key)
                row = {"task": task, "key": key, "prompt": prompt}
                if build is _program:
                    row.update(source="program", answer=answer)
                else:
                    row.update(expected=str(answer))
                rows.append(row)
                break
        else:
            raise ValueError(f"Cannot generate enough distinct {task} questions")
    return rows


def program_rows(count, seed):
    """Return ready-to-train examples with exact short answers."""
    return _generate(count, seed, PROGRAM, _program)


def teacher_requests(count, seed):
    """Return questions with a private integer reference for checking teacher answers."""
    return _generate(count, seed, TEACHER, _teacher)
