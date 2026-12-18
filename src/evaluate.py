"""Evaluate ticket classifiers and turn the result into a decision.

Beyond accuracy, the question a business owner asks is: how many tickets can we
route automatically, and what does it cost when we are wrong? This script sweeps a
confidence threshold and picks the one that minimises total cost under stated
assumptions (all editable at the top of the file or via flags).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from classifiers import MLClassifier, RuleClassifier
from generate_data import TAXONOMY
from routing import evaluate_routing

# --- Assumptions (illustrative, replace with your own numbers) -------------------
COST_HUMAN_REVIEW = 4.50  # R$ per ticket that an agent has to read and route by hand
COST_MISROUTE = 18.00  # R$ per ticket auto-routed to the wrong queue (rework + extra contact)


def top(probs: dict) -> tuple[str, float]:
    label = max(probs, key=probs.get)
    return label, probs[label]


def sweep(y_true, preds, confs, thresholds):
    rows = []
    n = len(y_true)
    for t in thresholds:
        auto = confs >= t
        wrong_auto = auto & (preds != y_true)
        cost = COST_HUMAN_REVIEW * (~auto).sum() + COST_MISROUTE * wrong_auto.sum()
        rows.append(
            {
                "threshold": round(float(t), 2),
                "automation_rate": auto.mean(),
                "accuracy_on_auto": (preds[auto] == y_true[auto]).mean() if auto.any() else np.nan,
                "total_cost": cost,
                "cost_per_ticket": cost / n,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/tickets.csv"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--llm", action="store_true", help="also run the LLM classifier (needs API key)")
    ap.add_argument("--llm-sample", type=int, default=200, help="tickets sent to the LLM")
    ap.add_argument("--llm-predictions", type=Path, default=None, help="score labels already written to this JSONL file instead of calling an API")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    df = pd.read_csv(args.data)
    train, test = train_test_split(df, test_size=0.3, random_state=11, stratify=df["label"])
    y_true = test["label"].to_numpy()
    texts = test["text"].tolist()

    models = {"rules": RuleClassifier(), "tfidf_logreg": MLClassifier().fit(train["text"], train["label"])}
    subset = None
    if args.llm or args.llm_predictions:
        subset = test.sample(min(args.llm_sample, len(test)), random_state=3)
        if args.llm_predictions:
            from classifiers import FileClassifier

            models["llm_zero_shot"] = FileClassifier(args.llm_predictions).bind(subset["ticket_id"])
        else:
            from classifiers import LLMClassifier

            models["llm_zero_shot"] = LLMClassifier()

    thresholds = np.linspace(0.3, 0.95, 14)
    lines = ["# Evaluation report", "", f"Test tickets: {len(test)} (train: {len(train)}). Synthetic data.", ""]
    summary, best_sweeps = [], {}
    runs = [(name, model, subset if (name == "llm_zero_shot" and subset is not None) else test) for name, model in models.items()]
    if subset is not None:  # the other classifiers on the very same tickets, for a fair comparison
        runs += [(f"{n}_same_{len(subset)}", models[n], subset) for n in ("rules", "tfidf_logreg")]
    for name, model, sub in runs:
        probs = model.predict_proba(sub["text"].tolist())
        pairs = [top(p) for p in probs]
        preds = np.array([p[0] for p in pairs])
        confs = np.array([p[1] for p in pairs])
        yt = sub["label"].to_numpy()
        amb = sub["ambiguous"].to_numpy().astype(bool)
        sw = sweep(yt, preds, confs, thresholds)
        best = sw.loc[sw["total_cost"].idxmin()]
        baseline_cost = COST_HUMAN_REVIEW * len(yt)  # everything routed by hand
        summary.append(
            {
                "model": name,
                "n": len(yt),
                "accuracy": (preds == yt).mean(),
                "macro_f1": f1_score(yt, preds, average="macro", labels=TAXONOMY, zero_division=0),
                "acc_clean": (preds[~amb] == yt[~amb]).mean(),
                "acc_ambiguous": (preds[amb] == yt[amb]).mean(),
                "best_threshold": best["threshold"],
                "automation_at_best": best["automation_rate"],
                "accuracy_on_auto_at_best": best["accuracy_on_auto"],
                "cost_per_ticket_at_best": best["cost_per_ticket"],
                "saving_vs_all_manual": 1 - best["total_cost"] / baseline_cost,
            }
        )
        if "_same_" not in name:
            best_sweeps[name] = sw
        if name == "tfidf_logreg":
            routing = evaluate_routing(yt, preds, confs, float(best["threshold"]))
            cm = confusion_matrix(yt, preds, labels=TAXONOMY)
            pd.DataFrame(cm, index=TAXONOMY, columns=TAXONOMY).to_csv(args.out / "confusion_matrix.csv")
            lines += ["## Per-class report (tfidf_logreg)", "", "```", classification_report(yt, preds, labels=TAXONOMY, zero_division=0), "```", ""]

    s = pd.DataFrame(summary)
    s.to_csv(args.out / "summary.csv", index=False)
    fmt = s.copy()
    for c in fmt.columns:
        if c not in ("model", "n", "best_threshold"):
            fmt[c] = fmt[c].map(lambda v: f"{v:.1%}" if c not in ("cost_per_ticket_at_best",) else f"R$ {v:.2f}")
    lines = lines[:4] + ["## Summary", "", fmt.to_markdown(index=False), ""] + lines[4:]
    lines += [
        "## Assumptions",
        "",
        f"- Manual routing costs R$ {COST_HUMAN_REVIEW:.2f} per ticket.",
        f"- A wrong automatic route costs R$ {COST_MISROUTE:.2f} per ticket.",
        "- Tickets below the threshold go to a human. The best threshold minimises total cost.",
        "- These costs are illustrative. Change them at the top of `src/evaluate.py` and re-run.",
        "",
    ]
    rs = routing["summary"]
    lines += [
        "## Routing at the chosen threshold (tfidf_logreg)",
        "",
        f"- Routed automatically: {rs['automated_share']:.1%}. Sent to a person: {rs['human_review_share']:.1%}.",
        f"- Of the automatic ones, the label is right {rs['label_accuracy_on_auto']:.1%} of the time and the ticket lands in the right queue {rs['queue_accuracy_on_auto']:.1%} of the time "
        "(higher, because some reasons share a queue, so mixing them up is harmless).",
        f"- High-priority tickets routed automatically: {rs['high_priority_auto']}. Sent to a lower-priority queue by mistake: {rs['high_priority_misses']}.",
        "",
        routing["by_reason"].to_markdown(),
        "",
    ]
    (args.out / "report.md").write_text("\n".join(lines), encoding="utf-8")

    br = routing["by_reason"]
    order = br.sum(axis=1).sort_values().index
    br = br.loc[order]
    fig2, ax2 = plt.subplots(figsize=(9, 4.4))
    left = np.zeros(len(br))
    for col, color in (("right queue", "#2e86c1"), ("wrong queue", "#c0392b"), ("human review", "#aab7b8")):
        share = (br[col] / br.sum(axis=1)).to_numpy()
        ax2.barh(br.index, share * 100, left=left * 100, color=color, label=col)
        left += share
    ax2.set_xlabel("% of tickets of that reason")
    ax2.set_title("What happens to each kind of ticket", loc="left")
    ax2.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    ax2.set_xlim(0, 100)
    fig2.tight_layout()
    fig2.savefig(args.out / "routing_outcomes.png", dpi=130)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, sw in best_sweeps.items():
        ax[0].plot(sw["automation_rate"], sw["accuracy_on_auto"], marker="o", label=name)
        ax[1].plot(sw["threshold"], sw["cost_per_ticket"], marker="o", label=name)
    ax[0].set_xlabel("share of tickets routed automatically")
    ax[0].set_ylabel("accuracy on those tickets")
    ax[0].set_title("Automation vs accuracy")
    ax[1].set_xlabel("confidence threshold")
    ax[1].set_ylabel("cost per ticket (R$)")
    ax[1].set_title("Total cost by threshold")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out / "threshold_tradeoff.png", dpi=130)
    print((args.out / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
