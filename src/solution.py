#!/usr/bin/env python3
"""Compare passage-aware rankers and reproduce the selected VK MARCO submission."""

import argparse
from dataclasses import dataclass
import json
from itertools import combinations
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from catboost import CatBoostRanker, Pool
from lightgbm import Booster, Dataset, early_stopping, train as lgb_train
import numpy as np
import pandas as pd

from .neural_ranker import ListwiseMLP
from .baseline_solution import (
    CORPUS_NAME, SEED, extract_features, feature_cache_key, fit_mlp, load_data,
    model_features, ndcg_per_query, query_splits, ranker, write_requests, write_submission,
)

from .paths import ROOT, CPP_DIR, MODELS_DIR, RESULTS_DIR, CONFIGS_DIR
EXTRA_COLUMNS = [
    "title_trigram_coverage", "title_trigram_cosine", "url_trigram_coverage", "url_trigram_cosine",
    "head_trigram_coverage", "head_trigram_cosine", "title_number_coverage", "url_number_coverage",
    "head_number_coverage", "exact_local_coverage", "exact_local_saturation", "exact_local_location",
    "exact_passage_coverage", "exact_passage_saturation", "folded_local_coverage",
    "folded_local_saturation", "folded_local_location", "folded_passage_coverage",
    "folded_passage_saturation", "exact_shortest_span", "folded_shortest_span",
    "exact_head_coverage", "folded_head_coverage", "title_character_count", "url_character_count",
    "corpus_host_count",
]
RELATIVE_FEATURES = [
    "title_trigram_cosine", "head_trigram_cosine", "exact_local_saturation",
    "folded_local_saturation", "exact_passage_saturation", "folded_shortest_span",
]


@dataclass(frozen=True)
class Variant:
    family: str
    features: str
    loss: str = ""


VARIANTS = {
    "catboost_original": Variant("cat", "base", "YetiRank"),
    "lightgbm_original": Variant("lgb", "base", "rank_xendcg"),
    "lightgbm_passage": Variant("lgb", "numeric", "rank_xendcg"),
    "lambdarank_passage": Variant("lgb", "numeric", "lambdarank"),
    "catboost_passage": Variant("cat", "numeric", "YetiRank"),
    "catboost_host": Variant("cat", "with_host", "YetiRank"),
    "mlp_passage": Variant("mlp", "numeric"),
}


def cache_passages(target, raw_values, raw_hosts, rows):
    values = np.fromfile(raw_values, dtype=np.float32).reshape(rows, len(EXTRA_COLUMNS))
    with raw_hosts.open(encoding="utf-8") as source:
        hosts = [line.rstrip("\n") for line in source]
    if len(hosts) != rows:
        raise ValueError(f"Expected {rows} host names, got {len(hosts)}")
    host_ids, unique_hosts = pd.factorize(np.asarray(hosts, dtype=object))
    temporary = raw_values.with_name("passages.npz")
    np.savez(temporary, values=values, host_ids=host_ids.astype(np.int32), hosts=np.asarray(unique_hosts, dtype=str))
    temporary.replace(target)


def passage_cache_path(dataset, data_dir, cache_dir):
    source = CPP_DIR / "passage_features.cpp"
    return cache_dir / f"passages_{feature_cache_key(dataset, data_dir / CORPUS_NAME, source)}.npz"


def extract_passages(dataset, data_dir, cache_dir):
    source = CPP_DIR / "passage_features.cpp"
    corpus = data_dir / CORPUS_NAME
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = passage_cache_path(dataset, data_dir, cache_dir)
    if not target.is_file():
        started = perf_counter()
        with TemporaryDirectory(dir=cache_dir) as work_dir:
            work = Path(work_dir)
            manifest, values, hosts, program = (work / name for name in ("requests", "values", "hosts", "extract"))
            write_requests(dataset, manifest)
            subprocess.run(["c++", "-O3", "-std=c++17", str(source), "-o", str(program)], check=True)
            subprocess.run([str(program), str(corpus), str(manifest), str(values), str(hosts)], check=True)
            cache_passages(target, values, hosts, len(dataset.pairs))
        print(f"Extracted passage features in {perf_counter() - started:.1f} s", flush=True)
    with np.load(target, allow_pickle=False) as cache:
        return pd.DataFrame(cache["values"], columns=EXTRA_COLUMNS), pd.Series(cache["hosts"][cache["host_ids"]])


def make_features(dataset, data_dir, cache_dir):
    original = model_features(dataset, extract_features(dataset, data_dir, cache_dir))
    passage, host = extract_passages(dataset, data_dir, cache_dir)
    groups = passage[RELATIVE_FEATURES].groupby(dataset.pairs["query_id"], sort=False)
    percentiles = groups.rank(method="average", pct=True).add_suffix("_percentile").astype("float32")
    hosts = pd.DataFrame({"query_id": dataset.pairs["query_id"], "host": host})
    same_host = hosts.groupby(["query_id", "host"], sort=False)["host"].transform("size")
    passage["candidate_host_count"] = np.log1p(same_host.to_numpy(dtype=np.float32))
    features = pd.concat([original, passage, percentiles], axis=1)
    feature_sets = {
        "base": list(original),
        "numeric": list(features),
        "with_host": [*features.columns, "host"],
    }
    # Keep rare domains as a single category, using counts from the whole corpus.
    features["host"] = host.where(passage["corpus_host_count"].ge(np.log1p(20)), "__rare__")
    return features, feature_sets


def group_sizes(pairs, rows):
    return pairs.loc[rows].groupby("query_id", sort=False).size().to_numpy()


def avg_ndcg(pairs, scores):
    return float(np.mean(list(ndcg_per_query(pairs, scores).values())))


def make_rank_pool(pairs, features, rows):
    return Pool(
        features.loc[rows], label=pairs.loc[rows, "label"],
        group_id=pairs.loc[rows, "query_id"], cat_features=["host"] if "host" in features else [],
    )


def predict(model, family, features, rows, threads):
    data = features.loc[rows]
    if family == "mlp":
        return model.predict(data.to_numpy(dtype=np.float32))
    if family == "cat":
        return model.predict(data, thread_count=threads)
    return model.predict(data, num_threads=threads)


def fit_variant(spec, pairs, features, train_rows, validation, rounds, threads):
    if spec.family == "mlp":
        def quality(model):
            return avg_ndcg(pairs.loc[validation], predict(model, "mlp", features, validation, threads))
        return fit_mlp(pairs, features, train_rows, rounds, quality if validation is not None else None)

    if spec.family == "cat":
        model = ranker(threads, rounds)
        params = dict(loss_function=spec.loss)
        if "host" in features:
            params.update(one_hot_max_size=10, max_ctr_complexity=1)
        model.set_params(**params)
        fit_options = {}
        if validation is not None:
            fit_options.update(
                eval_set=make_rank_pool(pairs, features, validation), early_stopping_rounds=70, use_best_model=True,
            )
        model.fit(make_rank_pool(pairs, features, train_rows), verbose=False, **fit_options)
        return model, model.tree_count_

    config = dict(
        objective=spec.loss, metric="ndcg", ndcg_eval_at=[10], lambdarank_truncation_level=13,
        learning_rate=.045, num_leaves=31, min_data_in_leaf=80, lambda_l2=6,
        seed=SEED, num_threads=threads, verbosity=-1,
    )
    train_data = Dataset(
        features.loc[train_rows], label=pairs.loc[train_rows, "label"], group=group_sizes(pairs, train_rows),
    )
    validation_options = {}
    if validation is not None:
        dev_data = Dataset(
            features.loc[validation], label=pairs.loc[validation, "label"],
            group=group_sizes(pairs, validation), reference=train_data,
        )
        validation_options.update(valid_sets=[dev_data], callbacks=[early_stopping(70, verbose=False)])
    model = lgb_train(config, train_data, num_boost_round=rounds, **validation_options)
    return model, model.current_iteration()


def development_folds(pairs):
    labeled = pairs["label"].ge(0)
    train_ids, dev_ids, holdout_ids = query_splits(pairs.loc[labeled, "query_id"])
    second_dev = np.random.default_rng(SEED + 1).choice(train_ids, size=len(dev_ids), replace=False)
    devs = (dev_ids, second_dev)
    available = np.concatenate([train_ids, dev_ids])
    folds = [
        (
            pairs.index[labeled & pairs["query_id"].isin(np.setdiff1d(available, dev))],
            pairs.index[labeled & pairs["query_id"].isin(dev)],
        )
        for dev in devs
    ]
    return folds, pairs.index[labeled & pairs["query_id"].isin(holdout_ids)]


def standardized(pairs, scores):
    values = pd.Series(scores, index=pairs.index)
    grouped = values.groupby(pairs["query_id"], sort=False)
    center = grouped.transform("mean")
    scale = grouped.transform("std").fillna(0).clip(lower=1e-10)
    return np.clip(((values - center) / scale).to_numpy(), -5, 5)


def blend(pairs, scores):
    if len(scores) == 1:
        return scores[0]
    return np.mean([standardized(pairs, values) for values in scores], axis=0)


def run_experiments(pairs, features, feature_sets, args):
    folds, holdout = development_folds(pairs)
    holdout_pairs = pairs.loc[holdout]
    validations = [pairs.loc[dev] for _, dev in folds]
    durations, steps, dev_predictions, holdout_predictions = {}, {}, {}, {}
    for name, spec in VARIANTS.items():
        started = perf_counter()
        data = features[feature_sets[spec.features]]
        steps[name], dev_predictions[name], holdout_predictions[name] = [], [], []
        for index, (train_rows, dev_rows) in enumerate(folds, start=1):
            rounds = args.epochs if spec.family == "mlp" else args.rounds
            model, best_round = fit_variant(spec, pairs, data, train_rows, dev_rows, rounds, args.threads)
            dev = predict(model, spec.family, data, dev_rows, args.threads)
            held = predict(model, spec.family, data, holdout, args.threads)
            steps[name].append(best_round)
            dev_predictions[name].append(dev)
            holdout_predictions[name].append(held)
            print(f"{name}, dev {index}: {avg_ndcg(pairs.loc[dev_rows], dev):.6f} ({best_round} rounds)", flush=True)
        durations[name] = round(perf_counter() - started, 2)

    # The candidate pool is determined by development scores, before evaluating the holdout.
    estimates = {
        name: np.mean([avg_ndcg(subset, p) for subset, p in zip(validations, dev_predictions[name])])
        for name in VARIANTS
    }
    pool = sorted(estimates, key=estimates.get, reverse=True)[:5]
    candidates = {name: (name,) for name in VARIANTS}
    for size in (2, 3):
        for members in combinations(pool, size):
            if len({VARIANTS[name].family for name in members}) > 1:
                candidates[" + ".join(members)] = members
    result, holdout_per_query = {}, {}
    for name, members in candidates.items():
        dev_scores = [
            avg_ndcg(subset, blend(subset, [dev_predictions[member][index] for member in members]))
            for index, subset in enumerate(validations)
        ]
        # For a fair comparison, evaluate each set of models trained on the same fold.
        # The holdout column is the mean of the two models' nDCG, not a fold ensemble.
        fold_rows = [
            ndcg_per_query(holdout_pairs, blend(holdout_pairs, [holdout_predictions[m][i] for m in members]))
            for i in range(len(folds))
        ]
        per_query = pd.DataFrame(fold_rows).mean()
        holdout_per_query[name] = per_query
        result[name] = {
            "development": dev_scores,
            "development_mean": float(np.mean(dev_scores)),
            "holdout_mean": float(per_query.mean()),
        }
        if name in steps:
            result[name]["rounds"] = steps[name]
            result[name]["fit_seconds"] = durations[name]
    selected = max(candidates, key=lambda name: result[name]["development_mean"])
    return selected, candidates[selected], result, pd.DataFrame(holdout_per_query), steps


def save_model(model, family, path):
    if family == "mlp":
        model.save(path)
    else:
        model.save_model(str(path))


def load_model(family, path):
    if family == "mlp":
        return ListwiseMLP.load(path)
    if family == "lgb":
        return Booster(model_file=str(path))
    model = CatBoostRanker()
    model.load_model(str(path))
    return model


def config_location(directory):
    return directory / "config.json"


def fit_final(pairs, features, feature_sets, test_rows, args):
    selected, members, report, held, steps = run_experiments(pairs, features, feature_sets, args)
    train_rows = pairs.index[pairs["label"].ge(0)]
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    configs, outputs = [], []
    for name in members:
        variant = VARIANTS[name]
        data = features[feature_sets[variant.features]]
        rounds = max(1, round(float(np.median(steps[name]))))
        model, _ = fit_variant(variant, pairs, data, train_rows, None, rounds, args.threads)
        suffix = {"cat": ".cbm", "lgb": ".txt", "mlp": ".npz"}[variant.family]
        filename = name + suffix
        save_model(model, variant.family, args.model_dir / filename)
        configs.append({"name": name, "family": variant.family, "filename": filename, "columns": list(data), "rounds": rounds})
        outputs.append(predict(model, variant.family, data, test_rows, args.threads))
    config_location(args.model_dir).write_text(
        json.dumps({"selected": selected, "models": configs}, indent=2) + "\n", encoding="utf-8"
    )
    held.rename_axis("query_id").to_csv(args.results_dir / "holdout_per_query.csv")
    (args.results_dir / "metrics.json").write_text(json.dumps({
        "selected": selected, "members": list(members), "variants": report,
        "holdout_queries": len(held), "development_folds": 2,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {selected}: {report[selected]}", flush=True)
    return blend(pairs.loc[test_rows], outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--semantic", action="store_true", help="Apply MiniLM to the 16 leading CatBoost candidates")
    parser.add_argument("--minilm-weight", type=float, default=.75, help="MiniLM weight with --semantic")
    parser.add_argument("--model-dir", type=Path, default=MODELS_DIR / "v2")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "v2")
    parser.add_argument("--submission-file", "--submission_file", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    if args.semantic:
        if args.train:
            parser.error("--semantic uses trained CatBoost weights and cannot be combined with --train")
        if not 0 <= args.minilm_weight <= 1:
            parser.error("--minilm-weight must be between 0 and 1")
        from .semantic_shortlist import production

        args.base_config = CONFIGS_DIR / "semantic_config.json"
        args.lexical_model = args.model_dir / "catboost_host.cbm"
        args.fast_minilm = True
        args.submission_file = args.submission_file or ROOT / "submission_v3_minilm.csv"
        production(args)
        return
    dataset = load_data(args.data_dir, args.train)
    pairs = dataset.pairs
    features, feature_sets = make_features(dataset, args.data_dir, args.cache_dir)
    test = pairs.index[pairs["label"].lt(0)]
    if args.train:
        scores = fit_final(pairs, features, feature_sets, test, args)
    else:
        config = json.loads(config_location(args.model_dir).read_text(encoding="utf-8"))
        predictions = [
            predict(load_model(item["family"], args.model_dir / item["filename"]), item["family"],
                    features[item["columns"]], test, args.threads)
            for item in config["models"]
        ]
        scores = blend(pairs.loc[test], predictions)
    write_submission(args.submission_file or ROOT / "submission_v2.csv", pairs.loc[test, "object_id"].to_numpy(), scores)


if __name__ == "__main__":
    main()
