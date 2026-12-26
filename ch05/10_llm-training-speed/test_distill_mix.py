import hashlib
import json
from collections import Counter

import distill_mix as mix
import distill_teacher as teacher
import pytest
from distill_tasks import teacher_requests
from distill_train import verify_mix


class Characters:
    @staticmethod
    def encode_ordinary(text):
        return list(text)


def sample(q):
    return {**q, "source": "teacher", "model": "local", "prompt": teacher.student_prompt(q),
            "answer": "Compute the total with the quantities given.\nFinal: " + q["expected"]}


def open_rows(n):
    return [{"source": "open", "prompt": f"question {i}", "answer": f"answer {i}",
             "revision": mix.REVISION, "subset": mix.SUBSET} for i in range(n)]


def test_validation_and_retry(tmp_path, monkeypatch):
    q = teacher_requests(1, 889)[0]
    response = {"answer": int(q["expected"]), "explanation": "Multiply and then subtract the sold items."}
    assert teacher.checked_answer(q, json.dumps(response)).endswith("\nFinal: " + q["expected"])
    for invalid in ([], {}, {**response, "answer": 0}, {**response, "answer": False}, {**response, "explanation": ""}):
        assert teacher.checked_answer(q, json.dumps(invalid)) is None
    assert teacher.checked_answer(q, "not json") is None
    out = tmp_path / "accepted.jsonl"
    out.write_text(json.dumps(sample(q)) + "\n")
    called = []

    def ask(row, port, model):
        called.append(row["key"])
        return None if len(called) == 1 else sample(row)

    monkeypatch.setattr(teacher, "ask", ask)
    teacher.generate(out, 3, 889, "local", 8080, 1)
    assert len(called) == 3 and q["key"] not in called
    mix.check_teacher(mix.read_rows(out), 3, 889)
    teacher.generate(out, 3, 889, "local", 8080, 1)
    assert len(called) == 3
    with pytest.raises(ValueError, match="cached"):
        teacher.generate(out, 3, 889, "other", 8080, 1)


def test_split_and_publication(tmp_path):
    teachers = [sample(q) for q in teacher_requests(11, 889)]
    pairs = open_rows(80) + [{**open_rows(1)[0], "prompt": "  QUESTION   0  "}]
    splits = mix.split_rows(pairs, teachers, 100, 10, 889)
    assert splits == mix.split_rows(pairs, teachers, 100, 10, 889)
    assert len({mix.normalize(r["prompt"]) for split in splits.values() for r in split}) == 110
    output = tmp_path / "data"
    metadata = mix.publish(splits, output, 889, Characters())
    assert json.loads((output / "manifest.json").read_text()) == metadata
    for name, unit in (("train", 10), ("val", 1)):
        path = output / f"{name}.jsonl"
        rows = mix.read_rows(path)
        counts = Counter(row["source"] for row in rows)
        assert counts == metadata[name]["examples"] == {"open": 7 * unit, "program": 2 * unit, "teacher": unit}
        assert metadata[name]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert sum(metadata[name]["answer_tokens"].values()) == sum(len(r["answer"]) + 2 for r in rows)
    assert verify_mix(output) == metadata
    (output / "train.jsonl").write_text("")
    with pytest.raises(ValueError, match="Changed train"):
        verify_mix(output)
    with pytest.raises(FileExistsError):
        mix.publish(splits, output, 889, Characters())


def test_bad_data_fails_closed(tmp_path):
    pairs = open_rows(14)
    teachers = [sample(q) for q in teacher_requests(2, 889)]
    with pytest.raises(ValueError, match="Insufficient"):
        mix.split_rows(pairs[:-1], teachers, 10, 10, 889)
    with pytest.raises(ValueError, match="accepted"):
        mix.split_rows(pairs, teachers[:1], 10, 10, 889)
    for bad in [teachers[0], {**teachers[-1], "answer": "Wrong\nFinal: 9999"}, {**teachers[-1], "prompt": "new"}]:
        with pytest.raises(ValueError, match="Mismatched"):
            mix.split_rows(pairs, [teachers[0], bad], 10, 10, 889)
    with pytest.raises(ValueError, match="overlong"):
        mix.publish({"train": [{**pairs[0], "prompt": "p" * 1200}]}, tmp_path / "data", 889, Characters())
    assert not (tmp_path / "data").exists()


def test_query_never_sends_answer_key(monkeypatch):
    import io

    q = teacher_requests(1, 889)[0]
    solution = json.dumps({"explanation": "The quantity sold is subtracted from the total.", "answer": int(q["expected"])})

    class LocalServer:
        def open(self, req, timeout):
            assert req.full_url == "http://127.0.0.1:8080/v1/chat/completions"
            payload = json.loads(req.data)
            assert payload["messages"] == [{"role": "system", "content": teacher.INSTRUCTION},
                                           {"role": "user", "content": q["prompt"]}]
            assert "expected" not in payload
            reply = {"choices": [{"finish_reason": "stop", "message": {"content": solution}}]}
            return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(teacher, "build_opener", lambda proxy: LocalServer())
    row = teacher.ask(q, 8080, "local")
    assert row["answer"].endswith("Final: " + q["expected"])
    assert row["prompt"] == teacher.student_prompt(q)
