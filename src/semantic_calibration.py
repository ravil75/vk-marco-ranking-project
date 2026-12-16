#!/usr/bin/env python3
"""Learn a small listwise residual on top of the MiniLM/CatBoost blend."""

import argparse
import json
from pathlib import Path

from catboost import CatBoostRanker
from lightgbm import Dataset, Booster, train as lgb_train
import numpy as np
import pandas as pd

from .baseline_solution import load_data, ndcg_per_query, write_submission
from .semantic_fusion import fusion_scores, validated_scores
from .semantic_solution import experiment_rows, make_catalog, score_rows
from .solution import make_features, standardized

from .paths import ROOT, MODELS_DIR, RESULTS_DIR, CONFIGS_DIR


def inputs(pairs, features, scores):
    features = features.copy()
    for name in ("lexical", "minilm"):
        raw = pd.Series(scores[name], index=pairs.index)
        groups = raw.groupby(pairs["query_id"], sort=False)
        features[f"{name}_raw"] = raw
        features[f"{name}_zscore"] = standardized(pairs, raw.to_numpy())
        features[f"{name}_rank"] = groups.rank(pct=True)
        features[f"{name}_max_gap"] = groups.transform("max") - raw
        features[f"{name}_spread"] = groups.transform("std").fillna(0)
    return features


def fit(pairs, features, prior, rounds, threads):
    data = Dataset(
        features, label=pairs["label"].to_numpy(), init_score=prior,
        group=pairs.groupby("query_id", sort=False).size().to_numpy(),
    )
    return lgb_train({
        "objective": "lambdarank", "lambdarank_truncation_level": 13,
        "learning_rate": .035, "num_leaves": 9, "min_data_in_leaf": 110,
        "lambda_l2": 18, "num_threads": threads, "seed": 42, "verbosity": -1,
    }, data, num_boost_round=rounds)


def mean_score(pairs, scores):
    return float(np.mean(list(ndcg_per_query(pairs, scores).values())))


def dev_folds(query_ids):
    query_ids = np.random.default_rng(42).permutation(query_ids.unique())
    return np.array_split(query_ids, 5)


def train_residual(args):
    dataset = load_data(args.data_dir, include_train=True)
    full = dataset.pairs
    features, columns = make_features(dataset, args.data_dir, args.cache_dir)
    scores = validated_scores(args.cache_dir, "pilot", ["minilm"])
    base = json.loads(args.base_config.read_text())
    splits = experiment_rows(full, "pilot")
    partition = {}
    for split in ("dev", "holdout"):
        rows = splits[split]
        pairs = full.loc[rows]
        sub_scores = {key: values[rows] for key, values in scores.items()}
        prior = fusion_scores(pairs, sub_scores, base["weights"], base["normalization"])
        partition[split] = (pairs, inputs(pairs, features.loc[rows, columns["numeric"]], sub_scores), prior)
    dev, dev_x, dev_prior = partition["dev"]
    h, h_x, h_prior = partition["holdout"]
    levels = (25, 55, 100)
    scales = (.35, .7, 1.)
    oof = {count: np.zeros(len(dev), dtype=np.float64) for count in levels}
    for dev_ids in dev_folds(dev["query_id"]):
        validation = dev["query_id"].isin(dev_ids).to_numpy()
        model = fit(dev.loc[~validation], dev_x.loc[~validation], dev_prior[~validation], max(levels), args.threads)
        for count in levels:
            oof[count][validation] = model.predict(dev_x.loc[validation], num_iteration=count, num_threads=args.threads)
    candidates = {(0, 0.): mean_score(dev, dev_prior)}
    for count in levels:
        for scale in scales:
            candidates[count, scale] = mean_score(dev, dev_prior + scale * oof[count])
    best = max(candidates, key=candidates.get)
    count, scale = best
    result = {
        "selected_rounds": count, "selected_scale": scale,
        "oof_development": {
            f"rounds={r}, scale={s}": value for (r, s), value in candidates.items()
        },
        "holdout_prior": mean_score(h, h_prior),
        "holdout_calibrated": mean_score(h, h_prior),
    }
    if count > 0:
        model = fit(dev, dev_x, dev_prior, count, args.threads)
        result["holdout_calibrated"] = mean_score(h, h_prior + scale * model.predict(h_x, num_threads=args.threads))
        args.model_file.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(args.model_file))
        result["columns"] = list(dev_x.columns)
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "columns"}, indent=2), flush=True)


def predict_residual(args):
    base = json.loads(args.base_config.read_text())
    config = json.loads(args.config.read_text())
    if not config["selected_rounds"]:
        raise ValueError("The learned residual was not selected")
    dataset = load_data(args.data_dir, include_train=False)
    features, cols = make_features(dataset, args.data_dir, args.cache_dir)
    lexical = CatBoostRanker()
    lexical.load_model(str(MODELS_DIR / "v2" / "catboost_host.cbm"))
    scores = {"lexical": lexical.predict(features[lexical.feature_names_], thread_count=args.threads)}
    catalog = make_catalog(dataset, args.data_dir, args.cache_dir)
    scores["minilm"] = score_rows(
        dataset, catalog, "minilm", args.cache_dir / "minilm", args.cache_dir, dataset.pairs.index,
        args.threads, base["max_length"], base["batch_size"],
    )
    prior = fusion_scores(dataset.pairs, scores, base["weights"], base["normalization"])
    matrix = inputs(dataset.pairs, features[cols["numeric"]], scores)[config["columns"]]
    model = Booster(model_file=str(args.model_file))
    result = prior + config["selected_scale"] * model.predict(matrix, num_threads=args.threads)
    write_submission(args.submission_file, dataset.pairs["object_id"].to_numpy(), result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--base-config", type=Path, default=CONFIGS_DIR / "semantic_config.json")
    parser.add_argument("--config", type=Path, default=RESULTS_DIR / "v3" / "residual_metrics.json")
    parser.add_argument("--model-file", type=Path, default=MODELS_DIR / "v3" / "residual_lgb.txt")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--submission-file", type=Path, default=ROOT / "submission_v3_calibrated.csv")
    args = parser.parse_args()
    if args.predict:
        predict_residual(args)
    else:
        train_residual(args)


if __name__ == "__main__":
    main()
