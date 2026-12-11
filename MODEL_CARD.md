# Model Card: Bank Term-Deposit Propensity Model

| | |
|---|---|
| **Model** | LightGBM classifier in a scikit-learn pipeline (one-hot categorical + numeric features) |
| **Version** | Registered in MLflow as `bank-marketing-propensity` (auto-incremented version per training run) |
| **Owner** | Calvin Gacheru |
| **Code** | `src/bankmkt/train.py` · pipeline `dvc.yaml` · gates `mlops/quality_gates.yaml` |

## Intended use
- **Primary use:** rank existing bank clients by their likelihood of subscribing to a term deposit when called, and decide who is worth calling with the rule `p × value > cost`.
- **Users:** campaign and CRM analysts planning outbound call lists.
- **Out of scope:** credit, pricing or any decision about access to financial products. Use on a different bank, country or period without re-validation is also out of scope.

## Training data
UCI Bank Marketing (`bank-additional-full`): 41,188 real contacts from a Portuguese bank, May 2008 – Nov 2010, 11.3% positive. Verified by SHA-256 and validated with a pandera schema on every run. **`duration` is excluded** (only known after the call).

## Evaluation
| Metric (stratified 20% test, n = 8,238) | Value |
|---|---|
| ROC-AUC | 0.814 |
| PR-AUC | 0.493 (base rate 0.113) |
| Brier score | 0.074 |
| Lift, top 10% | 4.8× |
| Profit vs calling everyone (€100 sale, €8 call) | €48.6k vs €26.9k |

**Out-of-time (train ≤ May 2009 → test Aug 2009 – Nov 2010):** ROC-AUC 0.61. Probabilities are badly under-estimated (14% predicted vs 46% actual). A client-only fallback model reaches 0.67.

## Limitations and risks
- **Regime sensitivity:** the model relies heavily on macro indicators (`nr.employed`, Euribor). After an economic shock, its ranking and calibration degrade sharply.
- **Propensity ≠ uplift:** it predicts who buys when called, not who buys because of the call.
- Some groups (students, retirees) have high predicted scores. Contact policies should respect consent and fair-treatment rules.

## Monitoring
The API logs every scored input and its score (`logs/predictions.jsonl`). `make monitor` computes PSI against a 5,000-row training reference and exits with code 2 on major drift. Replaying real post-crisis clients flags 11 drifting features, and the mean score moves from 0.11 to 0.46. That's the signal to recalibrate or retrain.
