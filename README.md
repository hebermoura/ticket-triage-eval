# ticket-triage-eval

**Can we route support tickets with AI, and what does it cost when the AI is wrong?**

Most "AI for support" demos stop at accuracy. A business owner needs a different answer: how many tickets can run without a human, how often will the machine be wrong, and what does that mean in money? This project measures a ticket classifier the way an owner would judge it.

> All data here is synthetic and the company is fictional. No real tickets, customers or employer data are used.

## What it does

1. Generates 3,000 synthetic support tickets in Portuguese for a fictional food-delivery marketplace, labelled with 8 contact reasons. About 12% are deliberately ambiguous (two problems in one message), 3% have wrong labels (annotator mistakes), and some contain typos.
2. Compares three ways to classify them behind one interface:
   - **Rules**: keyword matching, a stand-in for what many teams run today.
   - **TF-IDF + logistic regression**: a small trained model.
   - **LLM zero-shot** (optional): a hosted model with a prompt in `prompts/classify.md`. Needs an API key, so it is off by default.
3. Sweeps a confidence threshold. Tickets above it are routed automatically, tickets below go to a person. It picks the threshold with the lowest total cost under stated assumptions.

## Result on the synthetic data

| | Rules | TF-IDF + LogReg |
|---|---|---|
| Overall accuracy | 90.7% | 92.6% |
| Accuracy on clear tickets | 95.7% | 97.4% |
| Accuracy on ambiguous tickets | 52.4% | 56.2% |
| Best threshold | 0.80 | 0.80 |
| Tickets routed automatically at that threshold | 81.9% | 88.3% |
| Accuracy on those automatic tickets | 97.0% | 97.0% |
| Saving vs routing everything by hand | 72.1% | 77.7% |

Cost assumptions: R$ 4.50 to route a ticket by hand, R$ 18.00 when a ticket is auto-routed wrongly. They are illustrative and live at the top of `src/evaluate.py`.

![Automation vs accuracy, and cost by threshold](results/threshold_tradeoff.png)

## What the numbers say, in plain language

- **Overall accuracy hides the real risk.** Both models are above 90%, but on tickets that mention two problems they are barely better than a coin flip. If 12% of the queue looks like that, a headline accuracy number overstates how safe automation is.
- **Confidence is what makes automation safe.** Routing only the tickets the model is sure about keeps accuracy at 97% on the automatic share. The uncertain share still needs a person.
- **The best threshold depends on the price of a mistake.** The more a wrong route costs compared with a manual one, the higher the threshold should be and the less gets automated. The point is to make that trade-off visible to the person who owns the budget, with their own numbers.
- **Before shipping, I would add:** a weekly sample reviewed by a human to catch drift, a rule that tickets with two detected problems always go to a person, and a separate check on tickets about money or account access, where a wrong route hurts more.

## Limitations (read this before quoting any number)

- The data is generated from templates, so it is easier than real tickets. **Absolute accuracy here says nothing about production.** The method is what transfers: measure ambiguity separately, sweep a threshold, price the errors.
- The keyword rules and the data generator were written by the same person, so the rules baseline is stronger than a real legacy system would be.
- Model confidence is not guaranteed to be calibrated. In production I would check calibration before trusting a threshold.
- The cost figures are assumptions, not measurements.

## Run it

```bash
pip install -r requirements.txt
python src/generate_data.py          # writes data/tickets.csv
python src/evaluate.py               # writes results/report.md, summary.csv, confusion_matrix.csv, threshold_tradeoff.png
python -m pytest -q                  # 3 tests

# optional: test an LLM on a 200-ticket sample
pip install anthropic
export ANTHROPIC_API_KEY=...         # your own key
export LLM_MODEL=...                 # a model name available to your account
python src/evaluate.py --llm
```

## Layout

```
src/generate_data.py   synthetic tickets and the label taxonomy
src/classifiers.py     rules, TF-IDF + logistic regression, optional LLM
src/evaluate.py        metrics, threshold sweep, cost model, charts
prompts/classify.md    the prompt used by the LLM classifier
results/               report and charts from the last run
tests/                 determinism, probability sanity, model-vs-baseline checks
```
