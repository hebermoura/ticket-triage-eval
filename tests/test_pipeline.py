import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from classifiers import MLClassifier, RuleClassifier  # noqa: E402
from generate_data import TAXONOMY, generate  # noqa: E402


def test_generator_is_deterministic_and_covers_taxonomy():
    a = generate(500, seed=1)
    b = generate(500, seed=1)
    assert a == b
    assert {r["label"] for r in a} == set(TAXONOMY)


def test_probabilities_sum_to_one():
    rows = generate(300, seed=2)
    texts = [r["text"] for r in rows[:20]]
    for model in (RuleClassifier(), MLClassifier().fit([r["text"] for r in rows], [r["label"] for r in rows])):
        for p in model.predict_proba(texts):
            assert abs(sum(p.values()) - 1) < 1e-6


def test_ml_beats_rules_on_held_out():
    train, test = generate(1500, seed=3), generate(500, seed=4)
    ml = MLClassifier().fit([r["text"] for r in train], [r["label"] for r in train])
    rules = RuleClassifier()

    def acc(model):
        probs = model.predict_proba([r["text"] for r in test])
        return sum(max(p, key=p.get) == r["label"] for p, r in zip(probs, test)) / len(test)

    assert acc(ml) > acc(rules)
