# Facebook Recruiting IV: Human or Robot?

This project predicts the likelihood that an auction bidder is an automated bot. The complete, supported workflow is in **`Detecting_Robot_Bidders.ipynb`**; there is no separate training script.

## Run the notebook

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

`train.csv` and `test.csv` are in this repository. `bids.csv` is not. The uncompressed bid log is about 882 MB, above GitHub’s 100 MB file limit, so it is listed in `.gitignore` and must be downloaded separately.

1. Accept the rules for the [Facebook Recruiting IV: Human or Bot](https://www.kaggle.com/competitions/facebook-recruiting-iv-human-or-bot/rules) competition.
2. Place `bids.csv` in the same directory as the notebook. Either method works after you are authenticated with Kaggle:

```bash
kaggle competitions download -c facebook-recruiting-iv-human-or-bot -f bids.csv.zip
unzip bids.csv.zip
```

```python
import kagglehub

path = kagglehub.competition_download("facebook-recruiting-iv-human-or-bot")
print("Path to competition files:", path)
```

The `kagglehub` download keeps the files in the Kaggle cache. Unzip `bids.csv.zip` from that directory, or copy the extracted `bids.csv` next to this notebook.

Run every notebook cell from top to bottom. The notebook stops with a clear error if `bids.csv` is missing, because the bidder tables do not contain bid events.

## Modeling

The notebook loads only required event columns and uses categorical dtypes to reduce the memory footprint of the large bid log. It engineers bidder-level counts, entity diversity, inter-bid timing quantiles, simultaneous bids, per-entity concentration/entropy, and auction-crowding features. It compares Extra Trees, LightGBM, and HistGradientBoosting on identical stratified folds, then rank-averages core and extended models to reduce dependence on one learner.

The notebook includes publication-style charts for class balance, bid-volume distributions, cross-validated model comparisons, ROC and precision–recall curves, and feature importance.

`submission.csv` contains rank-averaged bot scores in `[0, 1]` rather than calibrated probabilities; this preserves the ranking needed for ROC AUC evaluation. The notebook reports out-of-fold ROC AUC and average precision. Since model comparisons use the same folds, treat their results as tuning estimates—not independent test or leaderboard scores.

On the current data, the expanded rank ensemble reached **0.9288 pooled out-of-fold ROC AUC** (mean fold AUC **0.9300 ± 0.0102**). This is a validation result, not a top-50 guarantee; only a Kaggle submission can establish leaderboard rank.

## Files

- `Detecting_Robot_Bidders.ipynb` — canonical end-to-end notebook, including a feature-engineering self-check.
- `train.csv` — labeled bidders (`outcome`: 0 = human, 1 = bot).
- `test.csv` — bidders to score.
- `bids.csv` — bid-event log. Not stored in this repository; download it from the competition page above.
- `submission.csv` — included sample output; regenerate it by running the notebook.

Dataset access and use are subject to the Kaggle competition terms.
