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


def test_routing_sends_uncertain_tickets_to_a_person():
    from routing import route

    assert route("late_delivery", 0.95, 0.8) == {"action": "auto", "queue": "delivery_ops", "priority": "high"}
    assert route("late_delivery", 0.40, 0.8)["action"] == "human_review"


def test_routing_evaluation_counts_are_consistent():
    from routing import evaluate_routing

    y = ["late_delivery", "missing_item", "wrong_item", "account_blocked"]
    preds = ["late_delivery", "wrong_item", "wrong_item", "coupon_problem"]  # 2nd is a wrong label but the right queue
    confs = [0.9, 0.9, 0.9, 0.9]
    r = evaluate_routing(y, preds, confs, 0.8)
    assert r["summary"]["automated_share"] == 1.0
    assert r["summary"]["label_accuracy_on_auto"] == 0.5
    assert r["summary"]["queue_accuracy_on_auto"] == 0.75  # missing_item vs wrong_item share a queue
    assert r["summary"]["high_priority_misses"] == 1  # account_blocked sent to a low-priority queue
    assert r["by_reason"].loc["account_blocked", "wrong queue"] == 1


def test_file_classifier_scores_labels_written_elsewhere(tmp_path):
    import json

    from classifiers import FileClassifier

    p = tmp_path / "p.jsonl"
    p.write_text("\n".join(json.dumps(d) for d in [
        {"ticket_id": "a", "label": "late_delivery", "confidence": 0.9},
        {"ticket_id": "b", "label": "not_a_real_label", "confidence": 0.9},
    ]))
    probs = FileClassifier(p).bind(["a", "b"]).predict_proba(["x", "y"])
    assert max(probs[0], key=probs[0].get) == "late_delivery" and abs(sum(probs[0].values()) - 1) < 1e-9
    assert max(probs[1].values()) < 0.2  # an invalid label never counts as confident
