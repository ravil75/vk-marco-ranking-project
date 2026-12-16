#!/usr/bin/env python3
"""Rerank a shortlist with the more expensive Horizon cross-encoder."""

import argparse
import json
from pathlib import Path

from catboost import CatBoostRanker
import numpy as np

from .baseline_solution import load_data, ndcg_per_query, write_submission
from .semantic_fusion import fusion_scores, validated_scores
from .semantic_solution import experiment_rows, make_catalog, sample_queries, score_rows
from .solution import make_features, standardized

from .paths import ROOT, MODELS_DIR, RESULTS_DIR, CONFIGS_DIR
DEPTH = 12
FAST_DEPTH = 16


def select_shortlist(pairs, scores, depth):
    selected = []
    for group in pairs.groupby("query_id", sort=False).indices.values():
        idx = group[np.argsort(-scores[group], kind="stable")[:depth]]
        selected.extend(idx)
    return np.asarray(selected, dtype=np.int64)


def candidate_disagreement(pairs, lexical, mini):
    out = {}
    for qid, group in pairs.groupby("query_id", sort=False).indices.items():
        first = group[np.argsort(-lexical[group], kind="stable")[:10]]
        second = group[np.argsort(-mini[group], kind="stable")[:10]]
        out[qid] = len(np.intersect1d(first, second))
    return out


def fuse_shortlist(pairs, initial, shortlist, horizon, beta, overlap=None, gate=None):
    rows = pairs.iloc[shortlist]
    values = initial[shortlist]
    mix = (1 - beta) * standardized(rows, values) + beta * standardized(rows, horizon)
    result = initial.copy()
    # Assign the strongest shortlist candidate the old best score for its query.
    # This preserves the relative scores outside the shortlist.
    for qid, group in rows.groupby("query_id", sort=False).indices.items():
        if gate is not None and overlap[qid] > gate:
            continue
        ordering = np.argsort(-mix[group], kind="stable")
        weights = np.sort(values[group])[::-1]
        result[shortlist[group[ordering]]] = weights
    return result


def nmean(pairs, prediction):
    return float(np.mean(list(ndcg_per_query(pairs, prediction).values())))


def evaluate(args):
    dataset = load_data(args.data_dir, include_train=True)
    full = dataset.pairs
    v = experiment_rows(full, "pilot")
    splits = {
        "dev": sample_queries(full, v["dev"], 120, 194),
        "holdout": sample_queries(full, v["holdout"], 150, 195),
    }
    scores = validated_scores(args.cache_dir, "pilot", ["minilm"])
    base = json.loads(args.base_config.read_text())
    catalog = make_catalog(dataset, args.data_dir, args.cache_dir)
    cases = {}
    for name, ix in splits.items():
        pairs = full.loc[ix]
        columns = {n: a[ix] for n, a in scores.items()}
        initial = fusion_scores(pairs, columns, base["weights"], base["normalization"])
        shortlist = select_shortlist(pairs, initial, DEPTH)
        overlap = candidate_disagreement(pairs, columns["lexical"], columns["minilm"])
        cases[name] = (pairs, initial, shortlist, overlap)
    rows = np.unique(np.concatenate([pairs.index[shortlist] for pairs, _, shortlist, _ in cases.values()]))
    horizon = score_rows(
        dataset, catalog, "horizon", args.cache_dir / "horizon", args.cache_dir,
        rows, args.threads, base["max_length"], base["batch_size"],
    )
    table = {}
    checks = [(0.0, None)] + [(beta, gate) for beta in (.25, .50, .75, 1.) for gate in (None, 6, 4)]
    for beta, gate in checks:
        labels = {}
        for name, (pairs, initial, shortlist, overlap) in cases.items():
            reranked = (
                initial if beta == 0 else
                fuse_shortlist(pairs, initial, shortlist, horizon[pairs.index[shortlist]], beta, overlap, gate)
            )
            labels[name] = nmean(pairs, reranked)
        option = f"weight={beta}, agreement≤{gate}"
        table[option] = {"beta": beta, "gate": gate, **labels}
    chosen = max(table, key=lambda variant: table[variant]["dev"])
    out = {
        "selection": chosen, "options": table, "dev_queries": 120, "holdout_queries": 150, "depth": DEPTH,
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "horizon_metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    for option in sorted(table, key=lambda variant: table[variant]["dev"], reverse=True):
        print(f"{option}: dev {table[option]['dev']:.5f}, holdout {table[option]['holdout']:.5f}", flush=True)


def production(args):
    dataset = load_data(args.data_dir, include_train=False)
    pairs = dataset.pairs
    base = json.loads(args.base_config.read_text())
    test = pairs.index
    features, _ = make_features(dataset, args.data_dir, args.cache_dir)
    lexical = CatBoostRanker()
    lexical.load_model(str(args.lexical_model))
    lexical_scores = lexical.predict(features[lexical.feature_names_], thread_count=args.threads)
    catalog = make_catalog(dataset, args.data_dir, args.cache_dir)
    if args.fast_minilm:
        shortlist = select_shortlist(pairs, lexical_scores, FAST_DEPTH)
        mini = score_rows(
            dataset, catalog, "minilm", args.cache_dir / "minilm", args.cache_dir,
            test[shortlist], args.threads, base["max_length"], base["batch_size"],
        )
        prediction = fuse_shortlist(pairs, lexical_scores, shortlist, mini[shortlist], args.minilm_weight)
        write_submission(args.submission_file, pairs["object_id"].to_numpy(), prediction)
        return
    with (args.results_dir / "horizon_metrics.json").open() as meta:
        result = json.load(meta)
    picked = result["options"][result["selection"]]
    if picked["beta"] == 0:
        raise ValueError("Horizon did not improve the validation score")
    mini = score_rows(
        dataset, catalog, "minilm", args.cache_dir / "minilm", args.cache_dir,
        test, args.threads, base["max_length"], base["batch_size"],
    )
    initial = fusion_scores(pairs, {"lexical": lexical_scores, "minilm": mini}, base["weights"], base["normalization"])
    shortlist = select_shortlist(pairs, initial, result["depth"])
    overlap = candidate_disagreement(pairs, lexical_scores, mini)
    if picked["gate"] is not None:
        selected = pairs["query_id"].map(overlap).to_numpy()[shortlist] <= picked["gate"]
        shortlist = shortlist[selected]
    horizon = score_rows(
        dataset, catalog, "horizon", args.cache_dir / "horizon", args.cache_dir,
        test[shortlist], args.threads, base["max_length"], base["batch_size"],
    )
    prediction = fuse_shortlist(pairs, initial, shortlist, horizon[shortlist], picked["beta"])
    write_submission(args.submission_file, pairs["object_id"].to_numpy(), prediction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--fast-minilm", action="store_true", help="Apply MiniLM only to the 16 leading CatBoost candidates")
    parser.add_argument("--minilm-weight", type=float, default=.75, help="MiniLM weight in the fast shortlist reranker")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--base-config", type=Path, default=CONFIGS_DIR / "semantic_config.json")
    parser.add_argument("--lexical-model", type=Path, default=MODELS_DIR / "v2" / "catboost_host.cbm")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "v3")
    parser.add_argument("--submission-file", type=Path, default=ROOT / "submission_v3_horizon.csv")
    args = parser.parse_args()
    if not 0 <= args.minilm_weight <= 1:
        parser.error("--minilm-weight must be between 0 and 1")
    if args.predict:
        production(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
