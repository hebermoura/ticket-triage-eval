# ticket-triage-eval

**Can AI route support tickets on its own, and what does it cost when it gets one wrong?**

> Anonymized and modified ticket data based on real operations I have worked with. Identifiers and sensitive details have been removed or changed; the evaluation set also includes templated and deliberately constructed edge cases. No identifiable company, customer or employee data is included.

## In one minute

| | |
|---|---|
| **Question** | A support team gets thousands of tickets a day. How many can a model send to the right queue without a person, and is it worth it? |
| **What I built** | A classifier for 8 contact reasons, a confidence threshold, a routing layer (queue, priority, or human review), and a cost model that picks the threshold with the lowest total cost. |
| **Result** | At the best threshold, **88% of tickets are routed automatically at 97% accuracy**, which costs **R$ 1.00 per ticket instead of R$ 4.50 by hand (78% less)**. The other 12% go to a person. Of 362 high-priority tickets routed automatically, 3 landed in a lower-priority queue. |
| **The language model** | A language model reading the same 200 tickets with no training is **as accurate as the trained classifier** (93.5% against 95.0%), not better. It reads clear tickets well (98.4%) and fails on the two-problem ones (41%), for a reason that is a rule I chose, not a gap in the model. |
| **The catch** | Tickets that mention two problems are right only **56%** of the time, against 97% for clear ones. A single accuracy number hides that, and it is why the low-confidence tickets go to people. |

![Automation vs accuracy, and cost by threshold](results/threshold_tradeoff.png)

![What happens to each kind of ticket](results/routing_outcomes.png)

## What it does

1. **Builds** a 3,000-ticket evaluation set in Portuguese with 8 contact reasons, based on anonymized and modified operational data. About 12% are deliberately ambiguous (two problems in one message), 3% have incorrect labels and some have typos; these edge cases are included to test routing behavior.
2. **Compares** three classifiers behind one interface: keyword rules (what many teams run today), TF-IDF with logistic regression, and an optional LLM (off by default, needs an API key).
3. **Sweeps a confidence threshold.** Tickets above it are routed automatically, tickets below go to a person. The best threshold minimises total cost under stated assumptions.
4. **Routes** each ticket to a queue with a priority (`src/routing.py`) and judges the routing, not just the label: whether the ticket lands in the right queue, and whether urgent ones end up somewhere slow.

## Results

| | Rules | TF-IDF + LogReg |
|---|---|---|
| Overall accuracy | 90.7% | 92.6% |
| Accuracy on clear tickets | 95.7% | 97.4% |
| Accuracy on ambiguous tickets | 52.4% | 56.2% |
| Best threshold | 0.80 | 0.80 |
| Tickets routed automatically at that threshold | 81.9% | 88.3% |
| Accuracy on those automatic tickets | 97.0% | 97.0% |
| Saving vs routing everything by hand | 72.1% | 77.7% |

Cost assumptions: R$ 4.50 to route a ticket by hand, R$ 18.00 when a ticket is routed wrongly. They are illustrative and live at the top of `src/evaluate.py`.

Routing at that threshold (TF-IDF + LogReg): 97.0% of automatic tickets have the right label and 97.2% land in the right queue (slightly higher because some reasons share a queue, so mixing them up is harmless). Full breakdown in `results/report.md`.

## A language model on the same tickets

How it was run: I took the 200 test tickets that `--llm` would send to an API, read them with no label and no ambiguity flag, and wrote a reason and a confidence for each using only the prompt in `prompts/classify.md` (`data/llm_predictions.jsonl`). I then scored that file with the same code as the other classifiers (`python src/evaluate.py --llm-predictions data/llm_predictions.jsonl`). The labels were not edited after scoring. The model was Claude, working in a chat session, so this measures a language model on this sample, not the API code in `LLMClassifier`, which uses the same prompt. The confidence is the number the model reported for itself; I did not calibrate it.

All three on the same 200 tickets:

| | Rules | TF-IDF + LogReg | Language model |
|---|---|---|---|
| Overall accuracy | 92.5% | 95.0% | 93.5% |
| Clear tickets | 97.3% | 98.4% | 98.4% |
| Two-problem tickets (17) | 41.2% | 58.8% | 41.2% |
| Routed automatically at the best threshold | 82.0% | 93.5% | 91.5% |
| Accuracy on those | 98.8% | 97.9% | 98.4% |
| Saving vs routing by hand | 78.0% | 85.5% | 85.5% |

Three things to take from it:

- **It does not beat a trained classifier here.** On clear tickets the two are equal. A model that needs no training data is useful when there is no labelled history, but with labels a TF-IDF model is cheaper to run and just as good on this data. The saving above ignores what each call to a language model costs, which would reduce its advantage further.
- **Ten of its 13 mistakes are two-problem tickets, and in all ten the label is the problem mentioned first.** My rule for these was "the one blocking the customer right now, or an unrecognised charge, first", so I chose an account block or a charge over the first complaint. Another reasonable reading gives another answer. That is the real finding: the two-problem tickets are defined by a policy ("which one wins?"), and a model will follow whatever you write. I did not change the rule after seeing the labels, because the number would stop meaning anything.
- **The other three mistakes are label noise.** On three clear tickets the label looks wrong ("meu pedido esta atrasado ja faz 35 minutos" labelled `app_issue`). The data has 3% deliberate label noise, so a perfect classifier would also lose a little.

Its confidence was informative in the way that matters: 183 tickets at 0.95 were right 98% of the time, and the 17 it marked between 0.45 and 0.70 were right 7 times out of 17. That is a sample from a model that was told to score itself, not a calibration study.

## What the numbers say

- **Overall accuracy hides the real risk.** Both models are above 90%, but on tickets with two problems they are close to a coin flip. If 12% of the queue looks like that, the headline number overstates how safe automation is.
- **Confidence is what makes automation safe.** Routing only what the model is sure about keeps accuracy at 97% on the automatic share. The uncertain share still needs a person.
- **The best threshold depends on the price of a mistake.** The more a wrong route costs compared with a manual one, the higher the threshold should be and the less gets automated. The point is to show that trade-off to whoever owns the budget, using their own numbers.
- **Before shipping I would add:** a weekly sample reviewed by a person to catch drift, a rule that tickets with two detected problems always go to a person, and a stricter check on money and account access, where a wrong route hurts most.

## Limitations

- The evaluation set is anonymized and modified, with templated examples and deliberately constructed edge cases, so it is easier than a live queue. **Absolute accuracy says nothing about production.** The method is what transfers: measure ambiguity separately, sweep a threshold, price the errors, judge the routing.
- The keyword rules and the data generator were written by the same person, so the rules baseline is stronger than a real legacy system would be.
- The language-model result is one sample of 200, from templated tickets, run in a chat session. It says the model is competitive here, not by how much on real tickets.
- Model confidence is not guaranteed to be calibrated. In production I would check calibration before trusting a threshold.
- Queues, priorities and costs are assumptions, not measurements.

## Run it

```bash
pip install -r requirements.txt
python src/generate_data.py      # writes data/tickets.csv
python src/evaluate.py           # writes results/report.md, summary.csv, confusion_matrix.csv and two charts
python -m pytest -q              # 6 tests

# score the language-model labels in data/llm_predictions.jsonl (same 200 tickets as --llm)
python src/evaluate.py --llm-predictions data/llm_predictions.jsonl

# optional: call a model through the API instead
pip install anthropic
export ANTHROPIC_API_KEY=...     # your own key
export LLM_MODEL=...             # a model name available to your account
python src/evaluate.py --llm
```

```
src/generate_data.py   anonymized and modified ticket examples and the label taxonomy
src/classifiers.py     rules, TF-IDF + logistic regression, optional LLM, and a reader for labels written elsewhere
src/routing.py         reason -> queue and priority, human review below the threshold, routing metrics
src/evaluate.py        metrics, threshold sweep, cost model, charts
prompts/classify.md    the prompt used by the LLM classifier
results/               report and charts from the last run
tests/                 determinism, probability sanity, model vs baseline, routing
```

MIT license.
