"""Generate synthetic support tickets for a fictional food-delivery marketplace.

All text is invented. No real company, customer or ticket data is used.
Labels follow a small contact-reason taxonomy (see README). A share of tickets is
deliberately ambiguous or noisy so that the evaluation has something to find.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

TAXONOMY = [
    "late_delivery",
    "missing_item",
    "wrong_item",
    "refund_status",
    "unexpected_charge",
    "account_blocked",
    "coupon_problem",
    "app_issue",
]

# Each reason has several phrasings. {x} slots are filled with small variations.
TEMPLATES = {
    "late_delivery": [
        "meu pedido esta atrasado ja faz {n} minutos e nada do entregador chegar",
        "o pedido #{id} nao chegou ainda, o app diz que chega em {n} min mas ja passou",
        "entregador parado no mesmo lugar ha {n} minutos, cade minha comida",
        "demorou demais, comida chegou fria depois de {n} minutos de atraso",
    ],
    "missing_item": [
        "faltou um item no meu pedido #{id}, pedi {item} e nao veio",
        "veio sem {item}, paguei por ele",
        "pedido incompleto, nao recebi {item}",
    ],
    "wrong_item": [
        "recebi {item} errado, eu pedi outra coisa",
        "trocaram meu pedido, veio {item} em vez do que escolhi",
        "pedido #{id} veio errado, nao era isso que pedi",
    ],
    "refund_status": [
        "cade meu reembolso do pedido #{id}? ja faz {n} dias",
        "pedi estorno e ate agora nada, qual o prazo",
        "quando o dinheiro volta pra minha conta? cancelei o pedido #{id}",
    ],
    "unexpected_charge": [
        "apareceu uma cobranca na minha fatura que eu nao reconheco, valor {v}",
        "fui cobrado duas vezes pelo pedido #{id}",
        "cobraram {v} no meu cartao e nao fiz esse pedido",
    ],
    "account_blocked": [
        "minha conta foi bloqueada sem aviso, preciso pedir comida",
        "nao consigo logar, aparece conta suspensa e um boleto de {v}",
        "recebi um boleto de {v} pra desbloquear a conta, nao devo nada",
        "bloquearam meu acesso, como resolvo isso",
    ],
    "coupon_problem": [
        "o cupom {code} nao funciona no checkout",
        "usei o cupom {code} e o desconto nao foi aplicado",
        "cupom {code} expirou antes da data que estava no app",
    ],
    "app_issue": [
        "o app fecha sozinho quando vou pagar",
        "tela travada no checkout, nao consigo finalizar o pedido",
        "o app nao atualiza o mapa do entregador",
    ],
}

ITEMS = ["a bebida", "a batata", "o molho", "o lanche", "a sobremesa", "o acai", "a pizza"]
CODES = ["PRIMEIRA10", "FRETEGRATIS", "VOLTA15", "FIM20"]

# Cross-topic fragments added to a share of tickets to create ambiguity.
NOISE = [
    "obrigado",
    "ja e a segunda vez",
    "preciso de ajuda urgente",
    "sempre uso o app e nunca aconteceu isso",
    "me respondam rapido por favor",
]

TYPO_MAP = {"nao": "naum", "pedido": "pedio", "reembolso": "reenbolso", "cobranca": "cobransa"}


def _fill(template: str, rng: random.Random) -> str:
    return template.format(
        n=rng.choice([20, 35, 45, 60, 90]),
        id=rng.randint(10000, 99999),
        item=rng.choice(ITEMS),
        v=f"R$ {rng.randint(15, 180)},{rng.choice(['00', '50', '90'])}",
        code=rng.choice(CODES),
    )


def _typos(text: str, rng: random.Random, p: float) -> str:
    out = []
    for word in text.split():
        if word in TYPO_MAP and rng.random() < p:
            word = TYPO_MAP[word]
        out.append(word)
    return " ".join(out)


def generate(n: int, seed: int, ambiguous_share: float = 0.12, label_noise: float = 0.03):
    rng = random.Random(seed)
    # Unbalanced on purpose: real queues are.
    weights = [0.25, 0.16, 0.10, 0.12, 0.10, 0.09, 0.08, 0.10]
    rows = []
    for i in range(n):
        label = rng.choices(TAXONOMY, weights=weights, k=1)[0]
        text = _fill(rng.choice(TEMPLATES[label]), rng)
        ambiguous = rng.random() < ambiguous_share
        if ambiguous:
            other = rng.choice([t for t in TAXONOMY if t != label])
            text = text + ". " + _fill(rng.choice(TEMPLATES[other]), rng)
        if rng.random() < 0.35:
            text = text + ". " + rng.choice(NOISE)
        text = _typos(text, rng, p=0.5)
        gold = label
        if rng.random() < label_noise:  # annotator mistakes
            gold = rng.choice([t for t in TAXONOMY if t != label])
        rows.append({"ticket_id": f"T{seed}-{i:05d}", "text": text, "label": gold, "ambiguous": int(ambiguous)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("data/tickets.csv"))
    args = ap.parse_args()
    rows = generate(args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} synthetic tickets to {args.out}")


if __name__ == "__main__":
    main()
