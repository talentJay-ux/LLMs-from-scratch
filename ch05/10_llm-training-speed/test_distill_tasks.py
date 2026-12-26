"""Cross-check the generated prompts without consulting their keys."""

import re
from collections import Counter

import pytest
from distill_tasks import program_rows, teacher_requests
from progress_probes import PROBES


@pytest.mark.parametrize("build,count", [(program_rows, 2200), (teacher_requests, 4000)])
def test_reproducible_balanced_prefix(build, count):
    rows = build(count, 123)
    assert len(rows) == len({r["key"] for r in rows}) == len({r["prompt"] for r in rows}) == count
    assert rows[:100] == build(100, 123) != build(100, 124)
    sizes = Counter(r["task"] for r in rows).values()
    assert len(sizes) == 6 and max(sizes) - min(sizes) <= 1
    assert build(0, 123) == []
    with pytest.raises(ValueError):
        build(-1, 123)


def test_program_answers_and_probe_isolation():
    rows = program_rows(2200, 77)
    assert {r["key"] for r in rows}.isdisjoint(r["key"] for r in teacher_requests(4000, 77))
    probes = [prefix for examples in PROBES.values() for prefix, _ in examples]
    for row in rows:
        task, prompt = row["task"], row["prompt"]
        assert row["source"] == "program"
        assert not any(prefix in prompt for prefix in probes)
        numbers = list(map(int, re.findall(r"\d+", prompt)))
        if task in {"count", "skip_count"}:
            step, a, b, c = numbers
            assert b - a == c - b == step
            assert (step == 1) == (task == "count")
            assert row["answer"] == f"{c + step}, {c + 2 * step}, {c + 3 * step}"
        elif task == "arithmetic":
            a, b = numbers
            assert int(row["answer"]) == (a + b if "+" in prompt else a - b)
        elif task == "sort":
            assert list(map(int, row["answer"].split(", "))) == sorted(numbers)
        elif task == "logic":
            x, a, b = numbers
            assert row["answer"] == ("yes" if a < x < b else "no")
        else:
            assert task == "copy"
            assert prompt.endswith(". " + row["answer"])


def test_teacher_reference_answers():
    for row in teacher_requests(4000, 99):
        task = row["task"]
        assert row["expected"].isdecimal()
        result = int(row["expected"])
        assert result > 0
        numbers = list(map(int, re.findall(r"\d+", row["prompt"])))
        if task == "inventory":
            a, b, sold = numbers
            assert result + sold == a * b
        elif task == "boxes":
            n, size = numbers
            assert (result - 1) * size < n <= result * size
        elif task == "queue":
            assert result - 1 == sum(numbers)
        elif task == "pages":
            length, first, last = numbers
            assert result == len(range(first, last + 1)) and last <= length
        elif task == "change":
            cash, a, b = numbers
            assert result + a + b == cash
        else:
            assert task == "distance"
            speed, hours, pause, extra = numbers
            assert pause == 30 and result - extra == speed * hours
