"""No network, GPU or tokenizer download required."""

import json

import progress_probes as probes
import torch


class Characters:
    n_vocab = 128

    def encode(self, text):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))


class NextCharacter(torch.nn.Module):
    def forward(self, ids):
        assert not self.training and not torch.is_grad_enabled()
        scores = torch.nn.functional.one_hot(ids + 1, 129).float()
        scores[..., 128] = 2  # padded vocabulary entry must be ignored
        return scores


def test_exact_match_and_first_error(monkeypatch):
    monkeypatch.setattr(probes, "PROBES", {"mixed": [("ab", "cxz"), ("b", "c")], "correct": [("f", "ghij")]})
    model = NextCharacter()
    results = probes.run_probes(model, Characters(), "cpu")
    assert model.training
    assert results["mixed"] == {"accuracy": 0.5, "correct": 1, "total": 2, "example": {"prompt": "ab", "expected": "cxz", "greedy": "cd"}}
    assert results["correct"]["accuracy"] == 1.0
    assert results["correct"]["example"]["greedy"] == "ghij"


def test_fixed_tasks_are_repeatable():
    model = NextCharacter().eval()
    scores = probes.run_probes(model, Characters(), "cpu")
    assert not model.training
    assert json.loads(json.dumps(scores)) == probes.run_probes(model, Characters(), "cpu")
    assert probes.PROBES["count"][0] == ("1, 2, 3,", " 4, 5, 6")
    assert probes.PROBES["skip_count"][0] == ("1, 3, 5,", " 7, 9, 11")
