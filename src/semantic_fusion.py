#!/usr/bin/env python3
"""Evaluate MiniLM/Horizon fusion or generate the semantic submission."""

import argparse
from itertools import product
import json
from pathlib import Path

from catboost import CatBoostRanker
import numpy as np
import pandas as pd

from .baseline_solution import load_data, ndcg_per_query, write_submission
from .semantic_solution import experiment_rows, make_catalog, score_rows
from .solution import make_features, standardized

from .paths import ROOT, MODELS_DIR, RESULTS_DIR, CONFIGS_DIR


def rank_scale(pairs, scores):
    return pd.Series(scores, index=pairs.index).groupby(pairs["query_id"]).rank(pct=True).to_numpy()


def fusion_scores(pairs, scores, weights, method):
    active = {name: weight for name, weight in weights.items() if weight > 0}
    if len(active) == 1:
        return scores[next(iter(active))]
    scale = standardized if method == "zscore" else rank_scale
    return sum(weight * scale(pairs, scores[name]) for name, weight in active.items())


def presets(models):
    result = {"CatBoost v2": ({"lexical": 1.0}, "zscore")}
    mixtures = ({models[0]: 1.0},) if len(models) == 1 else tuple(
        {models[0]: part, models[1]: 1 - part} for part in (1, .5, 0)
    )
    for neural, weight, method in product(mixtures, (.25, .50, .75, 1.0), ("zscore", "rank")):
        weights = {"lexical": 1.0 - weight, **{name: frac * weight for name, frac in neural.items()}}
        weights = {name: value for name, value in weights.items() if value}
        if method == "rank" and len(weights) == 1:
            continue
        nickname = " + ".join(f"{name} {value:.0%}" for name, value in weights.items())
        result[f"{nickname} [{method}]"] = (weights, method)
    return result


def validated_scores(cache_dir, stage, names):
    lexical = np.load(cache_dir / "v3_lexical_scores.npy", allow_pickle=False)
    scores = {"lexical": lexical}
    for model in names:
        filename = cache_dir / f"semantic_{model}_{stage}_ready.npz"
        # Pilot runs started before the two engines were generalized.
        if not filename.exists() and model == "minilm":
            old = cache_dir / f"semantic_{stage}_ready.npz"
            if old.exists():
                filename = old
        with np.load(filename, allow_pickle=False) as data:
            scores[model] = data["scores"]
    return scores


def evaluate(data_dir, args):
    pairs = load_data(data_dir, include_train=True).pairs
    partitions = experiment_rows(pairs, args.stage)
    scores = validated_scores(args.cache_dir, args.stage, args.models)
    report = {}
    per_query = {}
    for label, (weights, method) in presets(args.models).items():
        item = {"weights": weights, "normalization": method}
        for split in ("dev", "holdout"):
            rows = partitions[split]
            subset = pairs.loc[rows]
            values = {name: scores[name][rows] for name in weights}
            if not all(np.isfinite(v).all() for v in values.values()):
                raise ValueError(f"{split} has missing predictions for {label}")
            prediction = fusion_scores(subset, values, weights, method)
            by_query = ndcg_per_query(subset, prediction)
            item[split] = float(np.mean(list(by_query.values())))
            if split == "holdout":
                per_query[label] = by_query
        report[label] = item
    by_dev = sorted(report, key=lambda variant: report[variant]["dev"], reverse=True)
    best = by_dev[0]
    args.results_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": args.stage,
        "public_v2": 0.63088,
        "dev_queries": len(pairs.loc[partitions["dev"], "query_id"].unique()),
        "holdout_queries": len(pairs.loc[partitions["holdout"], "query_id"].unique()),
        "selected": best,
        "variants": report,
    }
    (args.results_dir / f"{args.stage}_metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    pd.DataFrame(per_query).rename_axis("query_id").to_csv(args.results_dir / f"{args.stage}_holdout.csv")
    print("Selected on dev:", best, flush=True)
    for name in by_dev[:10]:
        print(f"{report[name]['dev']:.5f} dev, {report[name]['holdout']:.5f} holdout | {name}", flush=True)
    for name in report:
        if name == "CatBoost v2" or len(report[name]["weights"]) == 1:
            print(f"{report[name]['dev']:.5f} dev, {report[name]['holdout']:.5f} holdout | {name}", flush=True)
    if args.emit_config:
        selected = report[best]
        config = {
            "selected": best, "weights": selected["weights"], "normalization": selected["normalization"],
            "max_length": args.max_length, "batch_size": args.batch_size,
        }
        args.config.write_text(json.dumps(config, indent=2) + "\n")


def inference(data_dir, args):
    config = json.loads(args.config.read_text())
    weights = config["weights"]
    dataset = load_data(data_dir, include_train=False)
    needed = dataset.pairs.index
    predictions = {}
    if "lexical" in weights:
        features, _ = make_features(dataset, data_dir, args.cache_dir)
        lexical = CatBoostRanker()
        lexical.load_model(str(args.lexical_model))
        predictions["lexical"] = lexical.predict(features[lexical.feature_names_], thread_count=args.threads)
    semantic_models = [name for name in weights if name != "lexical"]
    if semantic_models:
        catalog = make_catalog(dataset, data_dir, args.cache_dir)
        for name in semantic_models:
            predictions[name] = score_rows(
                dataset, catalog, name, args.cache_dir / name, args.cache_dir, needed, args.threads,
                config["max_length"], config["batch_size"],
            )
    scores = fusion_scores(dataset.pairs, predictions, weights, config["normalization"])
    write_submission(args.submission_file, dataset.pairs["object_id"].to_numpy(), scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--models", nargs="+", choices=("minilm", "horizon"), default=["minilm", "horizon"])
    parser.add_argument("--stage", choices=("pilot", "validation", "full"), default="pilot")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "v3")
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "semantic_config.json")
    parser.add_argument("--lexical-model", type=Path, default=MODELS_DIR / "v2" / "catboost_host.cbm")
    parser.add_argument("--submission-file", "--submission_file", type=Path, default=ROOT / "submission_v3.csv")
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--emit-config", action="store_true")
    parser.add_argument("--max-length", type=int, default=112)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=7)
    args = parser.parse_args()
    if args.predict:
        inference(args.data_dir, args)
    else:
        evaluate(args.data_dir, args)


if __name__ == "__main__":
    main()
