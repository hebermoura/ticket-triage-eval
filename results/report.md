# Evaluation report

Test tickets: 900 (train: 2100). Synthetic data.

## Summary

| model        |   n | accuracy   | macro_f1   | acc_clean   | acc_ambiguous   |   best_threshold | automation_at_best   | accuracy_on_auto_at_best   | cost_per_ticket_at_best   | saving_vs_all_manual   |
|:-------------|----:|:-----------|:-----------|:------------|:----------------|-----------------:|:---------------------|:---------------------------|:--------------------------|:-----------------------|
| rules        | 900 | 90.7%      | 90.0%      | 95.7%       | 52.4%           |              0.8 | 81.9%                | 97.0%                      | R$ 1.25                   | 72.1%                  |
| tfidf_logreg | 900 | 92.6%      | 92.0%      | 97.4%       | 56.2%           |              0.8 | 88.3%                | 97.0%                      | R$ 1.00                   | 77.7%                  |

## Per-class report (tfidf_logreg)

```
                   precision    recall  f1-score   support

    late_delivery       0.92      0.97      0.95       236
     missing_item       0.94      0.92      0.93       147
       wrong_item       0.97      0.87      0.92        87
    refund_status       0.92      0.92      0.92       104
unexpected_charge       0.88      0.95      0.91        83
  account_blocked       0.90      0.89      0.90        83
   coupon_problem       0.95      0.85      0.90        73
        app_issue       0.93      0.93      0.93        87

         accuracy                           0.93       900
        macro avg       0.93      0.91      0.92       900
     weighted avg       0.93      0.93      0.93       900

```

## Assumptions

- Manual routing costs R$ 4.50 per ticket.
- A wrong automatic route costs R$ 18.00 per ticket.
- Tickets below the threshold go to a human. The best threshold minimises total cost.
- These costs are illustrative. Change them at the top of `src/evaluate.py` and re-run.
