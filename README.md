# Facebook Recruiting IV: Human or Robot?

This project predicts the likelihood that an auction bidder is an automated bot. Run **`Detecting_Robot_Bidders.ipynb`** from top to bottom. The submission model is `train_competitive.py`, which the notebook calls after the exploratory charts.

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

The bid clock is obfuscated, but the log is three 3-day chunks separated by identical 11-day gaps. The model restarts the clock in each chunk, so delays are not inflated by those holes, and it uses the repeated weekday and 30-minute pattern. Humans concentrate in waking hours; bots do not.

Bidder features include bid counts and diversity, inter-bid timing, response time to the previous other bidder in the same auction, bids placed between a bidder’s own successive bids, 5- and 20-minute bursts, merchandise and country mix, and entropy of IPs and URLs inside each auction. A further set of features is the share of a bidder’s IPs, devices, and URLs that were also used by a different labeled bot. Those overlap features are fit on the training side of each fold, so a held-out bidder never contributes their own label.

LightGBM, XGBoost, and a three-seed random forest are blended by rank. Blend weights are chosen on the other folds, then the models are refit on every labeled bidder. `submission.csv` stores that blended rank in `[0, 1]`.

On five stratified folds, the nested blend reached **0.9455 pooled out-of-fold ROC AUC** (mean fold **0.9464 ± 0.0107**). XGBoost alone was 0.9457 pooled. Around rank 40, the public leaderboard is about 0.934. This validation result sits above that line, but it is not a leaderboard score. On this competition, public scores have landed below strong cross-validation numbers. Upload `submission.csv` to confirm the rank.

## Files

- `Detecting_Robot_Bidders.ipynb` — end-to-end notebook, including a feature-engineering self-check and the submission run.
- `train_competitive.py` — submission model: chunk-aware timing, response time, bot-overlap features, and the rank blend.
- `train.csv` — labeled bidders (`outcome`: 0 = human, 1 = bot).
- `test.csv` — bidders to score.
- `bids.csv` — bid-event log. Not stored in this repository; download it from the competition page above.
- `submission.csv` — competition submission with exactly `bidder_id,prediction`; regenerate it by running the notebook.

Dataset access and use are subject to the Kaggle competition terms.
