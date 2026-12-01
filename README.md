# Facebook Recruiting IV: Human or Robot?

This project predicts the likelihood that an auction bidder is an automated bot. The complete, supported workflow is in **`Detecting_Robot_Bidders.ipynb`**; there is no separate training script.

## Run the notebook

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run all notebook cells from top to bottom with `train.csv`, `test.csv`, and `bids.csv` beside the notebook. These files are present in this project workspace. If you have a copy without the large bid log, download `bids.csv` from the [Kaggle competition](https://www.kaggle.com/competitions/facebook-recruiting-iv-human-or-bot).

`bids.csv` is required: the included bidder tables do not contain behavioral events, so the notebook stops with a clear error if the bid log is unavailable.

## Modeling

The notebook loads only required event columns and uses categorical dtypes to reduce the memory footprint of the large bid log. It engineers bidder-level counts, entity diversity, inter-bid timing quantiles, simultaneous bids, per-entity concentration/entropy, and auction-crowding features. It compares Extra Trees, LightGBM, and HistGradientBoosting on identical stratified folds, then rank-averages core and extended models to reduce dependence on one learner.

The notebook includes publication-style charts for class balance, bid-volume distributions, cross-validated model comparisons, ROC and precision–recall curves, and feature importance.

`submission.csv` contains rank-averaged bot scores in `[0, 1]` rather than calibrated probabilities; this preserves the ranking needed for ROC AUC evaluation. The notebook reports out-of-fold ROC AUC and average precision. Since model comparisons use the same folds, treat their results as tuning estimates—not independent test or leaderboard scores.

On the current data, the expanded rank ensemble reached **0.9288 pooled out-of-fold ROC AUC** (mean fold AUC **0.9300 ± 0.0102**). This is a validation result, not a top-50 guarantee; only a Kaggle submission can establish leaderboard rank.

## Files

- `Detecting_Robot_Bidders.ipynb` — canonical end-to-end notebook, including a feature-engineering self-check.
- `train.csv` — labeled bidders (`outcome`: 0 = human, 1 = bot).
- `test.csv` — bidders to score.
- `bids.csv` — bid-event log (large; retrieve from Kaggle if absent from your copy).
- `submission.csv` — included sample output; regenerate it by running the notebook.

Dataset access and use are subject to the Kaggle competition terms.
