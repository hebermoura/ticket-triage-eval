# ticket-triage-eval

**Can AI route support tickets on its own, and what does it cost when it gets one wrong?**

> Synthetic data and a fictional delivery marketplace. No real company, customer or employer data.

## In one minute

| | |
|---|---|
| **Question** | A support team gets thousands of tickets a day. How many can a model send to the right queue without a person, and is it worth it? |
| **What I built** | A classifier for 8 contact reasons, a confidence threshold, a routing layer (queue, priority, or human review), and a cost model that picks the threshold with the lowest total cost. |
| **Result** | At the best threshold, **88% of tickets are routed automatically at 97% accuracy**, which costs **R$ 1.00 per ticket instead of R$ 4.50 by hand (78% less)**. The other 12% go to a person. Of 362 high-priority tickets routed automatically, 3 landed in a lower-priority queue. |
| **The catch** | Tickets that mention two problems are right only **56%** of the time, against 97% for clear ones. A single accuracy number hides that, and it is why the low-confidence tickets go to people. |

![Automation vs accuracy, and cost by threshold](results/threshold_tradeoff.png)

![What happens to each kind of ticket](results/routing_outcomes.png)

## What it does

1. **Generates** 3,000 synthetic tickets in Portuguese with 8 contact reasons. About 12% are deliberately ambiguous (two problems in one message), 3% have wrong labels and some have typos.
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

## What the numbers say

- **Overall accuracy hides the real risk.** Both models are above 90%, but on tickets with two problems they are close to a coin flip. If 12% of the queue looks like that, the headline number overstates how safe automation is.
- **Confidence is what makes automation safe.** Routing only what the model is sure about keeps accuracy at 97% on the automatic share. The uncertain share still needs a person.
- **The best threshold depends on the price of a mistake.** The more a wrong route costs compared with a manual one, the higher the threshold should be and the less gets automated. The point is to show that trade-off to whoever owns the budget, using their own numbers.
- **Before shipping I would add:** a weekly sample reviewed by a person to catch drift, a rule that tickets with two detected problems always go to a person, and a stricter check on money and account access, where a wrong route hurts most.

## Limitations (read before quoting any number)

- The data comes from templates, so it is easier than real tickets. **Absolute accuracy says nothing about production.** The method is what transfers: measure ambiguity separately, sweep a threshold, price the errors, judge the routing.
- The keyword rules and the data generator were written by the same person, so the rules baseline is stronger than a real legacy system would be.
- Model confidence is not guaranteed to be calibrated. In production I would check calibration before trusting a threshold.
- Queues, priorities and costs are assumptions, not measurements.

## Run it

```bash
pip install -r requirements.txt
python src/generate_data.py      # writes data/tickets.csv
python src/evaluate.py           # writes results/report.md, summary.csv, confusion_matrix.csv and two charts
python -m pytest -q              # 5 tests

# optional: test an LLM on a 200-ticket sample
pip install anthropic
export ANTHROPIC_API_KEY=...     # your own key
export LLM_MODEL=...             # a model name available to your account
python src/evaluate.py --llm
```

```
src/generate_data.py   synthetic tickets and the label taxonomy
src/classifiers.py     rules, TF-IDF + logistic regression, optional LLM
src/routing.py         reason -> queue and priority, human review below the threshold, routing metrics
src/evaluate.py        metrics, threshold sweep, cost model, charts
prompts/classify.md    the prompt used by the LLM classifier
results/               report and charts from the last run
tests/                 determinism, probability sanity, model vs baseline, routing
```

MIT license.
