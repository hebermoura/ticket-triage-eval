"""Three ways to classify a ticket, behind one interface.

predict_proba(texts) -> list of dicts {label: probability}

1. RuleClassifier  - keyword rules, the "what we have today" baseline.
2. MLClassifier    - TF-IDF + logistic regression, trained on labelled tickets.
3. LLMClassifier   - zero-shot with a hosted model (optional, needs an API key).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from generate_data import TAXONOMY

RULES = {
    "late_delivery": ["atras", "demor", "cade minha comida", "entregador parado", "nao chegou"],
    "missing_item": ["faltou", "sem ", "incompleto", "nao recebi"],
    "wrong_item": ["errado", "trocaram", "em vez"],
    "refund_status": ["reembolso", "reenbolso", "estorno", "dinheiro volta"],
    "unexpected_charge": ["cobranca", "cobransa", "cobrado", "cobraram", "fatura"],
    "account_blocked": ["bloquea", "bloqueada", "suspensa", "desbloquear", "boleto"],
    "coupon_problem": ["cupom"],
    "app_issue": ["app fecha", "tela travada", "nao atualiza", "travad"],
}


class RuleClassifier:
    name = "rules"

    def predict_proba(self, texts):
        out = []
        for t in texts:
            low = t.lower()
            scores = {lab: sum(k in low for k in kws) for lab, kws in RULES.items()}
            total = sum(scores.values())
            if total == 0:  # nothing matched: spread mass, confidence will be low
                out.append({lab: 1 / len(TAXONOMY) for lab in TAXONOMY})
            else:
                out.append({lab: scores.get(lab, 0) / total for lab in TAXONOMY})
        return out


class MLClassifier:
    name = "tfidf_logreg"

    def __init__(self):
        self.pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=1000, C=3.0),
        )

    def fit(self, texts, labels):
        self.pipe.fit(texts, labels)
        return self

    def predict_proba(self, texts):
        probs = self.pipe.predict_proba(texts)
        classes = list(self.pipe.classes_)
        return [{c: float(p) for c, p in zip(classes, row)} for row in probs]


class LLMClassifier:
    """Zero-shot classifier using the Anthropic API.

    Optional: needs `pip install anthropic` and ANTHROPIC_API_KEY. The model name is read
    from LLM_MODEL so nothing here is pinned to a specific version. Not used in tests.
    The model is asked for a label and a confidence; confidence from a model is a rough
    signal, not a calibrated probability, so evaluate it like any other score.
    """

    name = "llm_zero_shot"

    def __init__(self, model: str | None = None):
        import anthropic  # imported lazily so the rest of the repo runs without it

        self.client = anthropic.Anthropic()
        self.model = model or os.environ["LLM_MODEL"]
        self.prompt = (Path(__file__).parent.parent / "prompts" / "classify.md").read_text(encoding="utf-8")

    def _one(self, text: str) -> dict:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=100,
            messages=[{"role": "user", "content": self.prompt.replace("{{TICKET}}", text)}],
        )
        raw = msg.content[0].text
        match = re.search(r"\{.*\}", raw, re.S)
        try:
            data = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            data = {}
        label = data.get("label")
        conf = float(data.get("confidence", 0.0)) if label in TAXONOMY else 0.0
        rest = (1 - conf) / (len(TAXONOMY) - 1)
        return {lab: (conf if lab == label else rest) for lab in TAXONOMY}

    def predict_proba(self, texts):
        return [self._one(t) for t in texts]


class FileClassifier:
    """Scores labels someone else already wrote (one JSON line per ticket: ticket_id, label, confidence).

    Lets a classifier that was run outside this code, for example a model working in a chat session, be evaluated with
    exactly the same metrics, threshold sweep and cost model as the other classifiers. Texts are matched by ticket_id,
    passed in through `bind`.
    """

    name = "llm_zero_shot"

    def __init__(self, path):
        self.by_id = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                self.by_id[d["ticket_id"]] = d
        self.ids = []

    def bind(self, ids):
        self.ids = list(ids)
        return self

    def predict_proba(self, texts):
        out = []
        for tid in self.ids:
            d = self.by_id[tid]
            conf = float(d["confidence"]) if d["label"] in TAXONOMY else 0.0
            rest = (1 - conf) / (len(TAXONOMY) - 1)
            out.append({lab: (conf if lab == d["label"] else rest) for lab in TAXONOMY})
        return out
