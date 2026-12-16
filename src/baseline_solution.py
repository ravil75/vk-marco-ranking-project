#!/usr/bin/env python3
"""Train and reproduce a VK MARCO ranking submission."""

import argparse
from dataclasses import dataclass
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from catboost import CatBoostRanker, Pool
import numpy as np
import pandas as pd

from .neural_ranker import ListwiseMLP, fit_neural
from .paths import ROOT, CPP_DIR, MODELS_DIR, RESULTS_DIR

SEED = 42
KEY_COLUMNS = ["query_id", "doc_id"]
LENGTH_NAMES = ["title_length", "body_length", "url_length", "query_length"]
MATCH_NAMES = [
    "bm25f", "bm25f_balanced", "bm25f_with_url",
    "bm25_title", "bm25_body", "bm25_url",
    "coverage_title", "coverage_body", "coverage_url",
    "idf_coverage_title", "idf_coverage_body", "idf_coverage_url",
    "log_tf_title", "log_tf_body", "log_tf_url",
    "coverage_any", "idf_coverage_text", "idf_coverage_title_and_body",
]
POSITION_NAMES = [
    f"{field}_{name}"
    for field in ("title", "body")
    for name in ("first_match", "early_coverage", "adjacent", "nearby", "phrase_exact", "phrase_folded")
] + ["exact_title"]
BASE_FEATURES = LENGTH_NAMES + [
    f"{view}_{name}" for view in ("exact", "folded") for name in MATCH_NAMES
] + POSITION_NAMES
GROUP_FEATURES = [
    "exact_bm25f", "exact_bm25_title", "exact_bm25_body",
    "folded_bm25f_balanced", "folded_bm25_title", "folded_bm25_body",
    "folded_idf_coverage_text", "folded_bm25_url",
]
CORPUS_NAME = "vkmarco-docs.tsv"


@dataclass
class Dataset:
    queries: dict
    pairs: pd.DataFrame


def read_queries(path):
    with path.open(encoding="utf-8") as source:
        return {
            int(query_id): query
            for query_id, query in (line.rstrip("\r\n").split("\t", 1) for line in source)
        }


def load_data(data_dir, include_train):
    # Input and output use the Kaggle object IDs, even when CSV rows are reordered.
    test_queries = read_queries(data_dir / "vkmarco-doceval-queries.tsv")
    test = pd.read_csv(data_dir / "objects.csv", dtype={"DocumentId": str}).rename(
        columns={"ObjectId": "object_id", "QueryId": "query_id", "DocumentId": "doc_id"}
    )
    test["label"] = -1
    test = test[KEY_COLUMNS + ["label", "object_id"]]
    if test["object_id"].duplicated().any():
        raise ValueError("Duplicate ObjectId in objects.csv")
    if not include_train:
        return Dataset(test_queries, test)
    train_queries = read_queries(data_dir / "vkmarco-doctrain-queries.tsv")
    if train_queries.keys() & test_queries.keys():
        raise ValueError("Train and test QueryId overlap")
    train = pd.read_csv(
        data_dir / "vkmarco-doctrain-qrels.tsv", sep=r"\s+", header=None,
        names=["query_id", "unused", "doc_id", "label"], dtype={"doc_id": str},
    ).drop(columns="unused")
    train["object_id"] = -1
    train = train.sort_values(KEY_COLUMNS, kind="stable")
    if train.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate query-document pair in qrels")
    if not train["label"].between(0, 3).all():
        raise ValueError("Expected labels from 0 to 3")
    return Dataset({**train_queries, **test_queries}, pd.concat([train, test], ignore_index=True))


def feature_cache_key(dataset, corpus, source):
    stat = corpus.stat()
    digest = hashlib.sha256(source.read_bytes())
    digest.update(source.with_name("utf8_words.hpp").read_bytes())
    digest.update(f"{corpus.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    digest.update(pd.util.hash_pandas_object(dataset.pairs[KEY_COLUMNS], index=False).to_numpy().tobytes())
    for query_id, text in sorted(dataset.queries.items()):
        digest.update(f"{query_id}\t{text}\n".encode())
    return digest.hexdigest()[:20]


def write_requests(dataset, manifest):
    query_ids = {query_id: row for row, query_id in enumerate(dataset.queries)}
    with manifest.open("w", encoding="utf-8", newline="\n") as dest:
        dest.write(f"{len(query_ids)} {len(dataset.pairs)}\n")
        for query in dataset.queries.values():
            dest.write(query + "\n")
        for query_id, doc_id in dataset.pairs[KEY_COLUMNS].itertuples(index=False, name=None):
            dest.write(f"{query_ids[query_id]}\t{doc_id}\n")


def extract_features(dataset, data_dir, cache_dir):
    source = CPP_DIR / "lexical_features.cpp"
    corpus = data_dir / CORPUS_NAME
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"features_{feature_cache_key(dataset, corpus, source)}.npy"
    if target.exists():
        print(f"Reading {target}", flush=True)
        return np.load(target, allow_pickle=False)
    start = perf_counter()
    with TemporaryDirectory(dir=cache_dir) as work_dir:
        work = Path(work_dir)
        manifest = work / "requests.txt"
        output = work / "features.bin"
        program = work / "lexical_features"
        write_requests(dataset, manifest)
        subprocess.run(["c++", "-O3", "-std=c++17", str(source), "-o", str(program)], check=True)
        subprocess.run([str(program), str(corpus), str(manifest), str(output)], check=True)
        values = np.fromfile(output, dtype=np.float32).reshape(len(dataset.pairs), len(BASE_FEATURES))
        temp_cache = work / "features.npy"
        np.save(temp_cache, values, allow_pickle=False)
        temp_cache.replace(target)
    print(f"Extracted {values.shape[1]} features for {len(values):,} pairs in {perf_counter() - start:.1f} s", flush=True)
    return values


def model_features(dataset, values):
    features = pd.DataFrame(values, columns=BASE_FEATURES)
    query_ids = dataset.pairs["query_id"]
    grouped = features[GROUP_FEATURES].groupby(query_ids, sort=False)
    percentile = grouped.rank(method="average", pct=True).add_suffix("_percentile")
    delta = (features[GROUP_FEATURES] - grouped.transform("max")).add_suffix("_from_max")
    return pd.concat([features, percentile.astype("float32"), delta.astype("float32")], axis=1)


def query_splits(query_ids):
    query_ids = np.random.default_rng(SEED).permutation(np.unique(query_ids))
    n_test = max(1, round(0.15 * len(query_ids)))
    n_dev = max(1, round(0.10 * len(query_ids)))
    if len(query_ids) < n_test + n_dev + 1:
        raise ValueError("At least three labeled queries are needed")
    return query_ids[n_test + n_dev:], query_ids[n_test:n_test + n_dev], query_ids[:n_test]


def ndcg_per_query(pairs, scores):
    results = {}
    discounts = 1.0 / np.log2(np.arange(2, 12))
    for query_id, indices in pairs.groupby("query_id", sort=False).indices.items():
        labels = pairs["label"].to_numpy()[indices]
        order = np.argsort(-scores[indices], kind="stable")[:10]
        gains = np.exp2(labels) - 1
        weights = discounts[:len(order)]
        ideal = np.sort(gains)[::-1][:10] @ weights
        results[int(query_id)] = float((gains[order] @ weights) / ideal) if ideal else 0.0
    return results


def make_pool(pairs, features, indices, names):
    return Pool(
        features.loc[indices, names], label=pairs.loc[indices, "label"],
        group_id=pairs.loc[indices, "query_id"],
    )


def ranker(threads, iterations, depth=6):
    return CatBoostRanker(
        loss_function="YetiRank", eval_metric="NDCG:top=10;type=Exp",
        depth=depth, iterations=iterations, learning_rate=0.075, l2_leaf_reg=6,
        random_seed=SEED, thread_count=threads, allow_writing_files=False,
    )


def fit_mlp(pairs, features, indices, epochs, dev_score=None):
    labeled = pairs.loc[indices]
    return fit_neural(
        features.loc[indices].to_numpy(dtype=np.float32), labeled["label"].to_numpy(),
        list(labeled.groupby("query_id", sort=False).indices.values()),
        np.random.default_rng(SEED), epochs, dev_score,
    )


def percentile_ranks(pairs, scores):
    return (
        pd.Series(scores, index=pairs.index)
        .groupby(pairs["query_id"], sort=False)
        .rank(method="average", pct=True)
        .to_numpy()
    )


def score_models(pairs, features, cat_model, mlp, neural_weight, threads):
    if neural_weight == 1:
        return mlp.predict(features.to_numpy(dtype=np.float32))
    cat_scores = cat_model.predict(features[cat_model.feature_names_], thread_count=threads)
    if neural_weight == 0:
        return cat_scores
    mlp_scores = mlp.predict(features.to_numpy(dtype=np.float32))
    return (
        (1 - neural_weight) * percentile_ranks(pairs, cat_scores)
        + neural_weight * percentile_ranks(pairs, mlp_scores)
    )


def write_submission(path, object_ids, scores):
    if len(object_ids) != len(scores):
        raise ValueError("Expected one score for every ObjectId")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite submission score")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["ObjectId", "Score"])
        writer.writerows((object_id, format(score, ".12g")) for object_id, score in zip(object_ids, scores))
    print(f"Wrote {len(scores):,} scores to {path}", flush=True)


def train_and_evaluate(dataset, features, args):
    pairs = dataset.pairs
    labeled = pairs["label"].ge(0)
    train_ids, dev_ids, holdout_ids = query_splits(pairs.loc[labeled, "query_id"])
    train = pairs.index[labeled & pairs["query_id"].isin(train_ids)]
    dev = pairs.index[labeled & pairs["query_id"].isin(dev_ids)]
    holdout = pairs.index[labeled & pairs["query_id"].isin(holdout_ids)]
    variants = {
        "catboost_exact": [
            name for name in features if name.startswith("exact_") and name != "exact_title"
        ] + LENGTH_NAMES,
        "catboost_multifield": [name for name in features if name not in POSITION_NAMES],
        "catboost_positional": list(features.columns),
    }
    start = perf_counter()
    metrics = {}
    per_query = {}
    dev_pairs = pairs.loc[dev]
    held_pairs = pairs.loc[holdout]
    cat_predictions = {}
    for name, score_col in [
        ("bm25f_hw2", "exact_bm25f"),
        ("bm25f_balanced", "exact_bm25f_balanced"),
        ("bm25f_folded", "folded_bm25f_balanced"),
    ]:
        val_scores = features.loc[dev, score_col].to_numpy()
        held_scores = features.loc[holdout, score_col].to_numpy()
        per_query[name] = ndcg_per_query(held_pairs, held_scores)
        metrics[name] = {
            "development_ndcg10": float(np.mean(list(ndcg_per_query(dev_pairs, val_scores).values()))),
            "holdout_ndcg10": float(np.mean(list(per_query[name].values()))),
        }
        print(f"{name}: dev {metrics[name]['development_ndcg10']:.6f}, holdout {metrics[name]['holdout_ndcg10']:.6f}", flush=True)
    for name, names in variants.items():
        stage_start = perf_counter()
        model = ranker(args.threads, args.iterations)
        model.fit(
            make_pool(pairs, features, train, names), eval_set=make_pool(pairs, features, dev, names),
            use_best_model=True, early_stopping_rounds=100, verbose=100,
        )
        val_scores = model.predict(features.loc[dev, names], thread_count=args.threads)
        held_scores = model.predict(features.loc[holdout, names], thread_count=args.threads)
        cat_predictions[name] = (val_scores, held_scores)
        per_query[name] = ndcg_per_query(held_pairs, held_scores)
        metrics[name] = {
            "development_ndcg10": float(np.mean(list(ndcg_per_query(dev_pairs, val_scores).values()))),
            "holdout_ndcg10": float(np.mean(list(per_query[name].values()))),
            "trees": model.tree_count_,
            "seconds": round(perf_counter() - stage_start, 2),
        }
        print(f"{name}: dev {metrics[name]['development_ndcg10']:.6f}, holdout {metrics[name]['holdout_ndcg10']:.6f}", flush=True)

    def development_score(mlp):
        prediction = mlp.predict(features.loc[dev].to_numpy(dtype=np.float32))
        return float(np.mean(list(ndcg_per_query(dev_pairs, prediction).values())))

    neural_start = perf_counter()
    mlp, epochs = fit_mlp(pairs, features, train, args.epochs, development_score)
    neural_dev = mlp.predict(features.loc[dev].to_numpy(dtype=np.float32))
    neural_holdout = mlp.predict(features.loc[holdout].to_numpy(dtype=np.float32))
    per_query["mlp_listwise"] = ndcg_per_query(held_pairs, neural_holdout)
    metrics["mlp_listwise"] = {
        "development_ndcg10": development_score(mlp),
        "holdout_ndcg10": float(np.mean(list(per_query["mlp_listwise"].values()))),
        "epochs": epochs,
        "seconds": round(perf_counter() - neural_start, 2),
    }

    best_cat = max(variants, key=lambda name: metrics[name]["development_ndcg10"])
    cat_dev, cat_holdout = cat_predictions[best_cat]
    ranks_dev = [percentile_ranks(dev_pairs, scores) for scores in (cat_dev, neural_dev)]
    ranks_holdout = [percentile_ranks(held_pairs, scores) for scores in (cat_holdout, neural_holdout)]
    blend_weights = {best_cat: 0.0, "mlp_listwise": 1.0}
    for neural_weight in (0.25, 0.50, 0.75):
        name = f"blend_mlp_{int(neural_weight * 100)}"
        blend_weights[name] = neural_weight
        dev_blend = (1 - neural_weight) * ranks_dev[0] + neural_weight * ranks_dev[1]
        holdout_blend = (1 - neural_weight) * ranks_holdout[0] + neural_weight * ranks_holdout[1]
        per_query[name] = ndcg_per_query(held_pairs, holdout_blend)
        metrics[name] = {
            "development_ndcg10": float(np.mean(list(ndcg_per_query(dev_pairs, dev_blend).values()))),
            "holdout_ndcg10": float(np.mean(list(per_query[name].values()))),
            "neural_weight": neural_weight,
        }
        print(f"{name}: dev {metrics[name]['development_ndcg10']:.6f}, holdout {metrics[name]['holdout_ndcg10']:.6f}", flush=True)
    chosen = max(blend_weights, key=lambda name: metrics[name]["development_ndcg10"])
    neural_weight = blend_weights[chosen]
    names = variants[best_cat]
    args.model_file.parent.mkdir(parents=True, exist_ok=True)
    final_cat = None
    importance = {}
    if neural_weight < 1:
        final_cat = ranker(args.threads, metrics[best_cat]["trees"])
        final_cat.fit(make_pool(pairs, features, pairs.index[labeled], names), verbose=100)
        final_cat.save_model(str(args.model_file))
        values = final_cat.get_feature_importance(type="PredictionValuesChange")
        importance = dict(zip(names, values.tolist()))
    final_mlp = None
    if neural_weight > 0:
        final_mlp, _ = fit_mlp(pairs, features, pairs.index[labeled], epochs)
        final_mlp.save(args.model_file.with_suffix(".npz"))
    args.model_file.with_suffix(".json").write_text(
        json.dumps({"selected": chosen, "neural_weight": neural_weight}, indent=2) + "\n",
        encoding="utf-8",
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_query).rename_axis("query_id").to_csv(args.results_dir / "holdout_per_query.csv")
    report = {
        "seed": SEED,
        "train_queries": len(train_ids), "development_queries": len(dev_ids), "holdout_queries": len(holdout_ids),
        "test_queries": int(pairs.loc[~labeled, "query_id"].nunique()),
        "train_pairs": int(labeled.sum()), "test_pairs": int((~labeled).sum()),
        "selected": chosen,
        "best_catboost": best_cat,
        "variants": metrics,
        "feature_importance": importance,
        "training_seconds_including_comparisons": round(perf_counter() - start, 2),
    }
    (args.results_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {chosen} on the development split", flush=True)
    return final_cat, final_mlp, neural_weight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--train", action="store_true", help="Evaluate variants and retrain the best on all judgments")
    parser.add_argument("--baseline", action="store_true", help="Write predictions from the HW2 BM25F formula")
    parser.add_argument("--features-only", action="store_true", help="Populate the training feature cache")
    parser.add_argument("--model-file", type=Path, default=MODELS_DIR / "v1" / "model.cbm")
    parser.add_argument("--submission-file", "--submission_file", type=Path, default=Path("submission.csv"))
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "v1")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=650)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if sum((args.train, args.baseline, args.features_only)) > 1:
        parser.error("--train, --baseline and --features-only are mutually exclusive")
    dataset = load_data(args.data_dir, args.train or args.features_only)
    values = extract_features(dataset, args.data_dir, args.cache_dir)
    if args.features_only:
        return
    test = dataset.pairs["label"].lt(0)
    object_ids = dataset.pairs.loc[test, "object_id"].to_numpy()
    if args.baseline:
        write_submission(args.submission_file, object_ids, values[test.to_numpy(), BASE_FEATURES.index("exact_bm25f")])
        return
    features = model_features(dataset, values)
    if args.train:
        cat_model, mlp, neural_weight = train_and_evaluate(dataset, features, args)
    else:
        config = json.loads(args.model_file.with_suffix(".json").read_text(encoding="utf-8"))
        neural_weight = config["neural_weight"]
        cat_model = None
        mlp = None
        if neural_weight < 1:
            cat_model = CatBoostRanker()
            cat_model.load_model(str(args.model_file))
        if neural_weight > 0:
            mlp = ListwiseMLP.load(args.model_file.with_suffix(".npz"))
    scores = score_models(dataset.pairs.loc[test], features.loc[test], cat_model, mlp, neural_weight, args.threads)
    write_submission(args.submission_file, object_ids, scores)


if __name__ == "__main__":
    main()
