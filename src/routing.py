"""From a predicted reason to an action: which queue, which priority, or a person.

The classifier only says what it thinks the ticket is about and how sure it is. This module
turns that into the decision an operation actually makes. Tickets the model is not sure about
go to human review instead of a queue.
"""
from __future__ import annotations

import pandas as pd

# reason -> (queue, priority). Illustrative: replace with your own operation's queues.
ROUTING = {
    "late_delivery": ("delivery_ops", "high"),
    "missing_item": ("order_quality", "medium"),
    "wrong_item": ("order_quality", "medium"),
    "refund_status": ("refunds", "medium"),
    "unexpected_charge": ("finance", "high"),
    "account_blocked": ("account_support", "high"),
    "coupon_problem": ("promotions", "low"),
    "app_issue": ("tech_support", "low"),
}
PRIORITY_RANK = {"low": 0, "medium": 1, "high": 2}


def route(label: str, confidence: float, threshold: float) -> dict:
    if confidence < threshold:
        return {"action": "human_review", "queue": "manual_triage", "priority": "medium"}
    queue, priority = ROUTING[label]
    return {"action": "auto", "queue": queue, "priority": priority}


def evaluate_routing(y_true, preds, confs, threshold: float) -> dict:
    """Judge the routing, not only the label: queue accuracy and high-priority misses."""
    rows = []
    for t, p, c in zip(y_true, preds, confs):
        r = route(p, c, threshold)
        true_queue, true_prio = ROUTING[t]
        rows.append({
            "true_reason": t,
            "action": r["action"],
            "label_correct": p == t,
            "queue_correct": r["queue"] == true_queue,
            "priority_miss": r["action"] == "auto" and PRIORITY_RANK[r["priority"]] < PRIORITY_RANK[true_prio],
            "true_priority": true_prio,
            "true_queue": true_queue,
        })
    df = pd.DataFrame(rows)
    auto = df[df["action"] == "auto"]
    high_auto = auto[auto["true_priority"] == "high"]
    summary = {
        "n": len(df),
        "automated_share": len(auto) / len(df),
        "human_review_share": 1 - len(auto) / len(df),
        "label_accuracy_on_auto": auto["label_correct"].mean(),
        "queue_accuracy_on_auto": auto["queue_correct"].mean(),
        "high_priority_auto": len(high_auto),
        "high_priority_misses": int(high_auto["priority_miss"].sum()),
    }
    # outcome per reason: right queue automatically / wrong queue automatically / sent to a person
    out = df.assign(outcome=lambda x: x.apply(
        lambda r: "human review" if r["action"] == "human_review" else ("right queue" if r["queue_correct"] else "wrong queue"), axis=1))
    by_reason = out.groupby(["true_reason", "outcome"]).size().unstack(fill_value=0)
    for col in ("right queue", "wrong queue", "human review"):
        if col not in by_reason:
            by_reason[col] = 0
    by_reason = by_reason[["right queue", "wrong queue", "human review"]]
    by_queue = df.groupby("true_queue").agg(tickets=("true_reason", "size"),
                                            automated=("action", lambda s: (s == "auto").mean()))
    return {"summary": summary, "by_reason": by_reason, "by_queue": by_queue}
