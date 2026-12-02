"""Train the bidder model and write submission.csv.

The bid clock is obfuscated, but the log falls into three 3-day chunks separated
by 11-day gaps. A day is the chunk gap divided by 11. Gaps that cross those
holes are not treated as bidding delays. Bot-overlap features are fit on the
training fold only, so validation rows never see their own labels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

RANDOM_SEED = 42
CHUNK_GAP = 50_021_105_263_158
ONE_DAY = CHUNK_GAP / 11
CROSS_CHUNK = 5 * ONE_DAY
TWENTY_MINUTES = ONE_DAY / 72
DATA_DIR = Path(__file__).resolve().parent


def _shannon(counts: pd.Series, levels: int) -> pd.Series:
    shares = counts / counts.groupby(level=list(range(levels))).transform("sum")
    return -(shares * np.log(shares.clip(lower=1e-12))).groupby(level=list(range(levels))).sum()


def _chunk_clock(times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return weekday 0–2 and 30-minute slot 0–47, restarting the clock in each chunk."""
    edges = np.array(
        [
            times.min(),
            times.min() + 14 * ONE_DAY,
            times.min() + 28 * ONE_DAY,
            times.max() + 1,
        ]
    )
    # The observed chunks start at day 0, 14, and 28. Assign each bid by those edges.
    chunk = np.digitize(times, edges[1:-1], right=False)
    chunk_start = edges[chunk]
    elapsed_days = (times - chunk_start) / ONE_DAY
    weekday = np.clip(np.floor(elapsed_days + 1e-8), 0, 2).astype(np.int8)
    half_hour = np.clip(np.floor((elapsed_days % 1) * 48), 0, 47).astype(np.int8)
    return weekday, half_hour


def _auction_response(auction: np.ndarray, bidder: np.ndarray, time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Response time to another bidder, and bids by others since this bidder's previous bid."""
    response = np.full(len(time), np.nan)
    steps = np.full(len(time), np.nan)
    cuts = np.flatnonzero(auction[1:] != auction[:-1]) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(time)]
    for start, end in zip(starts, ends):
        bidders = bidder[start:end]
        times = time[start:end]
        previous_bidder = bidders[0]
        previous_time = times[0]
        other_time = np.nan
        last_seen: dict[int, int] = {int(bidders[0]): 0}
        for offset in range(1, end - start):
            current = int(bidders[offset])
            current_time = times[offset]
            if current != int(previous_bidder):
                delta = current_time - previous_time
                other_time = previous_time
            else:
                delta = current_time - other_time
            if delta == delta and delta <= CROSS_CHUNK:
                response[start + offset] = delta
            earlier = last_seen.get(current)
            if earlier is not None:
                between = offset - earlier - 1
                if current_time - times[earlier] <= CROSS_CHUNK:
                    steps[start + offset] = between
            last_seen[current] = offset
            previous_bidder = current
            previous_time = current_time
    return response, steps


def _burst_rate(times: np.ndarray, window: float) -> float:
    if len(times) == 0:
        return 0.0
    right = np.searchsorted(times, times + window, side="right")
    return float((right - np.arange(len(times))).max() / len(times))


def _overlap_fraction(pairs: pd.DataFrame, bot_ids: set[str], weighted: bool) -> pd.Series:
    """Fraction of a bidder's keys also used by a different known bot."""
    bot_counts = (
        pairs.loc[pairs["bidder_id"].isin(bot_ids)]
        .groupby("key")["bidder_id"]
        .nunique()
    )
    scored = pairs.copy()
    scored["others"] = scored["key"].map(bot_counts).fillna(0)
    scored.loc[scored["bidder_id"].isin(bot_ids), "others"] -= 1
    scored["hit"] = scored["others"].gt(0).astype(float)
    if not weighted:
        return scored.groupby("bidder_id")["hit"].mean()
    scored["hit_weight"] = scored["hit"] * scored["bids"]
    grouped = scored.groupby("bidder_id")[["hit_weight", "bids"]].sum()
    return grouped["hit_weight"] / grouped["bids"].replace(0, np.nan)


def build_static_features(train_df: pd.DataFrame, test_df: pd.DataFrame, bids: pd.DataFrame) -> pd.DataFrame:
    bidders = pd.concat([train_df.drop(columns=["outcome"]), test_df], ignore_index=True)
    events = bids.copy()
    events["time"] = pd.to_numeric(events["time"], errors="raise")
    events = events.sort_values(["bidder_id", "time"], kind="mergesort").reset_index(drop=True)
    weekday, half_hour = _chunk_clock(events["time"].to_numpy())
    events["weekday"] = weekday
    events["half_hour"] = half_hour

    features = events.groupby("bidder_id", sort=False).agg(
        num_bids=("time", "size"),
        num_auctions=("auction", "nunique"),
        num_devices=("device", "nunique"),
        num_ips=("ip", "nunique"),
        num_urls=("url", "nunique"),
        num_countries=("country", "nunique"),
        num_merchandises=("merchandise", "nunique"),
        missing_country_rate=("country", lambda values: values.isna().mean()),
    )
    features["log_num_bids"] = np.log1p(features["num_bids"])
    for name, numerator, denominator in (
        ("bids_per_auction", "num_bids", "num_auctions"),
        ("bids_per_device", "num_bids", "num_devices"),
        ("bids_per_ip", "num_bids", "num_ips"),
        ("bids_per_url", "num_bids", "num_urls"),
        ("ips_per_country", "num_ips", "num_countries"),
        ("devices_per_auction", "num_devices", "num_auctions"),
    ):
        features[name] = features[numerator] / features[denominator].clip(lower=1)

    events["self_gap"] = events.groupby("bidder_id", sort=False)["time"].diff()
    events.loc[events["self_gap"] > CROSS_CHUNK, "self_gap"] = np.nan
    gaps = events.loc[events["self_gap"].notna(), ["bidder_id", "self_gap"]]
    gaps["log_gap"] = np.log1p(gaps["self_gap"].clip(lower=0))
    features = features.join(
        gaps.groupby("bidder_id")["log_gap"].agg(
            num_self_gaps="size",
            mean_log_self_gap="mean",
            median_log_self_gap="median",
            min_log_self_gap="min",
            std_log_self_gap="std",
            p10_log_self_gap=lambda values: values.quantile(0.10),
            p90_log_self_gap=lambda values: values.quantile(0.90),
        )
    )
    features["zero_self_gap_rate"] = gaps["self_gap"].le(0).groupby(gaps["bidder_id"]).mean()

    previous_ip = events.groupby("bidder_id", sort=False)["ip"].shift()
    ip_switch = events["self_gap"].notna() & previous_ip.notna() & events["ip"].ne(previous_ip)
    features["ip_switch_rate"] = ip_switch.groupby(events["bidder_id"]).mean()
    switch_gaps = events.loc[ip_switch, ["bidder_id", "self_gap"]]
    features["median_log_ip_switch_gap"] = np.log1p(switch_gaps["self_gap"].clip(lower=0)).groupby(
        switch_gaps["bidder_id"]
    ).median()
    for column in ("device", "country", "url", "auction"):
        previous = events.groupby("bidder_id", sort=False)[column].shift()
        features[f"{column}_switch_rate"] = (
            events["self_gap"].notna() & previous.notna() & events[column].ne(previous)
        ).groupby(events["bidder_id"]).mean()

    timestamp_counts = events.groupby(["bidder_id", "time"], sort=False).size()
    features["max_bids_per_timestamp"] = timestamp_counts.groupby(level=0).max()
    features["mean_bids_per_timestamp"] = timestamp_counts.groupby(level=0).mean()

    burst_rows = []
    for bidder_id, times in events.groupby("bidder_id", sort=False)["time"]:
        values = times.to_numpy()
        burst_rows.append(
            {
                "bidder_id": bidder_id,
                "max_20min_rate": _burst_rate(values, TWENTY_MINUTES),
                "max_5min_rate": _burst_rate(values, TWENTY_MINUTES / 4),
            }
        )
    features = features.join(pd.DataFrame(burst_rows).set_index("bidder_id"))

    for column in ("ip", "url", "device", "country", "merchandise"):
        counts = events.groupby(["bidder_id", column], sort=False, dropna=False).size()
        features[f"{column}_entropy"] = _shannon(counts, 2) / np.log(
            counts.groupby(level=0).size()
        ).replace(0, np.nan)
        features[f"max_{column}_share"] = counts.groupby(level=0).max() / counts.groupby(level=0).sum()

    auction_ip = events.groupby(["bidder_id", "auction", "ip"], sort=False, dropna=False).size()
    auction_url = events.groupby(["bidder_id", "auction", "url"], sort=False, dropna=False).size()
    features["mean_auction_ip_entropy"] = _shannon(auction_ip, 3).groupby(level=0).mean()
    features["mean_auction_url_entropy"] = _shannon(auction_url, 3).groupby(level=0).mean()

    by_auction = (
        events.sort_values(["auction", "time"], kind="mergesort")
        .reset_index(drop=True)
    )
    response, steps = _auction_response(
        by_auction["auction"].astype("category").cat.codes.to_numpy(),
        by_auction["bidder_id"].astype("category").cat.codes.to_numpy(),
        by_auction["time"].to_numpy(),
    )
    by_auction["log_response"] = np.log1p(response)
    by_auction["steps"] = steps
    response_rows = by_auction.dropna(subset=["log_response"])
    features = features.join(
        response_rows.groupby("bidder_id")["log_response"].agg(
            median_log_response="median",
            min_log_response="min",
            mean_log_response="mean",
            p10_log_response=lambda values: values.quantile(0.10),
        )
    )
    step_rows = by_auction.dropna(subset=["steps"])
    features = features.join(
        step_rows.groupby("bidder_id")["steps"].agg(
            median_steps="median",
            mean_steps="mean",
            zero_step_rate=lambda values: values.eq(0).mean(),
        )
    )

    auction_span = events.groupby("auction")["time"].agg(lambda values: values.max() - values.min())
    long_auctions = set(auction_span[auction_span > 10 * ONE_DAY].index)
    bidder_auctions = events[["bidder_id", "auction"]].drop_duplicates()
    features["long_auction_rate"] = bidder_auctions["auction"].isin(long_auctions).groupby(
        bidder_auctions["bidder_id"]
    ).mean()
    auction_first = events.groupby("auction")["time"].transform("min")
    within = (events["time"] - auction_first).where(events["time"] - auction_first <= CROSS_CHUNK)
    features["median_log_time_from_auction_start"] = np.log1p(within.clip(lower=0)).groupby(
        events["bidder_id"]
    ).median()

    weekday_counts = pd.crosstab(events["bidder_id"], events["weekday"])
    weekday_counts = weekday_counts.reindex(columns=[0, 1, 2], fill_value=0)
    weekday_share = weekday_counts.div(weekday_counts.sum(axis=1).clip(lower=1), axis=0)
    weekday_share.columns = [f"weekday_{column}" for column in weekday_share.columns]
    weekday_entropy = -(weekday_share * np.log(weekday_share.clip(lower=1e-12))).sum(axis=1)
    features = features.join(weekday_share)
    features["weekday_entropy"] = weekday_entropy / np.log(3)

    slot_counts = pd.crosstab(events["bidder_id"], events["half_hour"])
    slot_counts = slot_counts.reindex(columns=range(48), fill_value=0)
    slot_share = slot_counts.div(slot_counts.sum(axis=1).clip(lower=1), axis=0)
    global_slot = slot_counts.sum(axis=0)
    global_slot = global_slot / global_slot.sum()
    features["time_of_day_l1"] = (slot_share - global_slot).abs().sum(axis=1)
    features["time_of_day_entropy"] = -(
        slot_share * np.log(slot_share.clip(lower=1e-12))
    ).sum(axis=1) / np.log(48)
    slot_share.columns = [f"slot_{column:02d}" for column in slot_share.columns]
    features = features.join(slot_share)

    merchandise = pd.crosstab(events["bidder_id"], events["merchandise"], normalize="index")
    merchandise.columns = [f"merch_{column}" for column in merchandise.columns]
    features = features.join(merchandise)

    country_counts = pd.crosstab(events["bidder_id"], events["country"].fillna("missing"))
    country_share = country_counts.div(country_counts.sum(axis=1).replace(0, np.nan), axis=0)
    country_share.columns = [f"country_{column}" for column in country_share.columns]
    features = features.join(country_share)

    account = bidders[["bidder_id"]].copy()
    payment_prefix = bidders["payment_account"].str[:-5]
    address_prefix = bidders["address"].str[:-5]
    account["payment_prefix_users"] = payment_prefix.map(payment_prefix.value_counts()).to_numpy()
    account["address_prefix_users"] = address_prefix.map(address_prefix.value_counts()).to_numpy()
    account["payment_address_match"] = payment_prefix.eq(address_prefix).astype(np.float32).to_numpy()
    features = account.set_index("bidder_id").join(features, how="left")
    features["has_bids"] = features["num_bids"].fillna(0).gt(0).astype(np.float32)
    features = features.replace([np.inf, -np.inf], np.nan).fillna(-1)
    return bidders[["bidder_id"]].merge(features.reset_index(), on="bidder_id", how="left")


def _key_tables(bids: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tables = {}
    for column in ("ip", "device", "url"):
        counts = bids.groupby(["bidder_id", column], sort=False).size().rename("bids").reset_index()
        tables[column] = counts.rename(columns={column: "key"})[["bidder_id", "key", "bids"]]
    return tables


def bot_feature_frame(bidder_ids: pd.Series, tables: dict[str, pd.DataFrame], bot_ids: set[str]) -> pd.DataFrame:
    frame = pd.DataFrame({"bidder_id": bidder_ids.to_numpy()})
    for column, pairs in tables.items():
        unique_fraction = _overlap_fraction(pairs, bot_ids, weighted=False)
        weighted_fraction = _overlap_fraction(pairs, bot_ids, weighted=True)
        frame[f"{column}_bot_unique"] = frame["bidder_id"].map(unique_fraction).fillna(0).to_numpy()
        frame[f"{column}_bot_bids"] = frame["bidder_id"].map(weighted_fraction).fillna(0).to_numpy()
    return frame.drop(columns=["bidder_id"])


def _estimators(positive_weight: float) -> list[tuple[str, object]]:
    return [
        (
            "lightgbm",
            LGBMClassifier(
                n_estimators=800,
                learning_rate=0.025,
                num_leaves=23,
                min_child_samples=15,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_lambda=2.0,
                scale_pos_weight=positive_weight,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbosity=-1,
            ),
        ),
        (
            "xgboost",
            XGBClassifier(
                n_estimators=700,
                learning_rate=0.03,
                max_depth=4,
                min_child_weight=4,
                subsample=0.85,
                colsample_bytree=0.7,
                reg_lambda=2.0,
                scale_pos_weight=positive_weight,
                objective="binary:logistic",
                eval_metric="auc",
                random_state=RANDOM_SEED,
                n_jobs=-1,
                tree_method="hist",
            ),
        ),
        (
            "random_forest",
            _ForestEnsemble(),
        ),
    ]


class _ForestEnsemble:
    """Average several entropy forests so one unlucky seed does not move the ranking."""

    def fit(self, features: np.ndarray, target: np.ndarray) -> "_ForestEnsemble":
        self.models = []
        for seed in (RANDOM_SEED, RANDOM_SEED + 7, RANDOM_SEED + 99):
            model = RandomForestClassifier(
                n_estimators=400,
                criterion="entropy",
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            )
            model.fit(features, target)
            self.models.append(model)
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        return np.mean([model.predict_proba(features) for model in self.models], axis=0)


def cross_validate(X: np.ndarray, y: np.ndarray, bidder_ids: pd.Series, tables: dict, positive_weight: float):
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED).split(X, y))
    names = [name for name, _ in _estimators(positive_weight)]
    oof = {name: np.zeros(len(y), dtype=np.float64) for name in names}
    for train_idx, valid_idx in folds:
        bot_ids = set(bidder_ids.iloc[train_idx][y[train_idx] == 1])
        extra = bot_feature_frame(bidder_ids, tables, bot_ids).to_numpy(dtype=np.float32)
        x_train = np.hstack([X[train_idx], extra[train_idx]])
        x_valid = np.hstack([X[valid_idx], extra[valid_idx]])
        for name, estimator in _estimators(positive_weight):
            estimator.fit(x_train, y[train_idx])
            oof[name][valid_idx] = estimator.predict_proba(x_valid)[:, 1]
    names = list(oof)
    ranked = np.column_stack([pd.Series(oof[name]).rank(pct=True).to_numpy() for name in names])
    oof["equal_rank_ensemble"] = ranked.mean(axis=1)
    weights = _blend_weights(ranked, y)
    oof["weighted_rank_ensemble"] = ranked @ weights
    # Choose blend weights for each fold without looking at that fold.
    nested = np.zeros(len(y), dtype=np.float64)
    for _, valid_idx in folds:
        seen = np.ones(len(y), dtype=bool)
        seen[valid_idx] = False
        nested[valid_idx] = ranked[valid_idx] @ _blend_weights(ranked[seen], y[seen])
    oof["nested_weighted_ensemble"] = nested
    rows = []
    for name, probabilities in oof.items():
        fold_auc = [roc_auc_score(y[valid_idx], probabilities[valid_idx]) for _, valid_idx in folds]
        rows.append(
            {
                "Model": name,
                "Mean fold ROC AUC": float(np.mean(fold_auc)),
                "Fold SD": float(np.std(fold_auc)),
                "Pooled ROC AUC": float(roc_auc_score(y, probabilities)),
                "Average precision": float(average_precision_score(y, probabilities)),
            }
        )
    return pd.DataFrame(rows), oof, weights


def _blend_weights(ranked: np.ndarray, target: np.ndarray) -> np.ndarray:
    best_score = -1.0
    best = np.full(ranked.shape[1], 1.0 / ranked.shape[1])
    for values in np.ndindex(*([11] * (ranked.shape[1] - 1))):
        allocated = np.array(values, dtype=np.float64) / 10
        if allocated.sum() > 1:
            continue
        weights = np.r_[allocated, 1 - allocated.sum()]
        if weights.shape[0] != ranked.shape[1]:
            continue
        if np.all(weights >= 0):
            score = roc_auc_score(target, ranked @ weights)
            if score > best_score:
                best_score = float(score)
                best = weights
    return best


def fit_and_submit(X, X_test, y, train_ids, test_ids, tables, positive_weight, weights: np.ndarray) -> None:
    bot_ids = set(train_ids[y == 1])
    train_extra = bot_feature_frame(train_ids, tables, bot_ids).to_numpy(dtype=np.float32)
    test_extra = bot_feature_frame(test_ids, tables, bot_ids).to_numpy(dtype=np.float32)
    x_train = np.hstack([X, train_extra])
    x_test = np.hstack([X_test, test_extra])
    ranks = []
    for _, estimator in _estimators(positive_weight):
        estimator.fit(x_train, y)
        ranks.append(pd.Series(estimator.predict_proba(x_test)[:, 1]).rank(pct=True).to_numpy())
    blended = np.clip(np.column_stack(ranks) @ weights, 0, 1)
    submission = pd.DataFrame({"bidder_id": test_ids.to_numpy(), "prediction": blended})
    if len(submission) != len(test_ids) or not submission["prediction"].between(0, 1).all():
        raise RuntimeError("Submission failed validation.")
    submission.to_csv(DATA_DIR / "submission.csv", index=False)


def run() -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    """Fit the submission model. Returns the comparison table, out-of-fold scores, and labels."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    bids = pd.read_csv(
        DATA_DIR / "bids.csv",
        usecols=["bidder_id", "auction", "merchandise", "device", "time", "country", "ip", "url"],
    )
    print(f"Loaded {len(train_df):,} train, {len(test_df):,} test, {len(bids):,} bids", flush=True)
    featured = build_static_features(train_df, test_df, bids)
    columns = [column for column in featured.columns if column != "bidder_id"]
    matrix = featured[columns].to_numpy(dtype=np.float32)
    X = matrix[: len(train_df)]
    X_test = matrix[len(train_df) :]
    y = train_df["outcome"].to_numpy(dtype=np.int8)
    print(f"Static features: {X.shape[1]:,}", flush=True)
    tables = _key_tables(bids)
    positive_weight = float((y == 0).sum() / max(int((y == 1).sum()), 1))
    comparison, oof, weights = cross_validate(X, y, train_df["bidder_id"], tables, positive_weight)
    print(comparison.round(4).to_string(index=False), flush=True)
    print(
        "Blend weights (LightGBM, XGBoost, random forest): "
        + ", ".join(f"{weight:.2f}" for weight in weights),
        flush=True,
    )
    fit_and_submit(
        X, X_test, y, train_df["bidder_id"], test_df["bidder_id"], tables, positive_weight, weights
    )
    print("Saved submission.csv", flush=True)
    return comparison, oof, y


def main() -> None:
    run()


if __name__ == "__main__":
    main()
