#!/usr/bin/env python3
"""Score VK MARCO candidates with an offline multilingual MiniLM cross-encoder."""

import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from .baseline_solution import CORPUS_NAME, feature_cache_key, load_data, write_requests
from .solution import development_folds

from .paths import ROOT, CPP_DIR
MODEL_FILES = {"minilm": "model_qint8_arm64.onnx", "horizon": "model_quantized.onnx"}
MODEL_CHECKSUMS = {
    "minilm": "1825907d6c1a9001ff78124780bbde20a614a8c3df3b63409cf3c72c6fe5c8b4",
    "horizon": "f913154682468bfe92d6a7e02ed4e994e548c112fddc74452b573b17c949046e",
}
TOKENIZER_CHECKSUMS = {
    "minilm": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
    "horizon": "7925f638b5444897efe3b4608eed56c1652f0ed39c2662c8302de1bc264c6088",
}


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def catalog_path(dataset, data_dir, cache_dir):
    source = CPP_DIR / "semantic_texts.cpp"
    fingerprint = feature_cache_key(dataset, data_dir / CORPUS_NAME, source)
    return cache_dir / f"semantic_catalog_{fingerprint}.tsv"


def make_catalog(dataset, data_dir, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = catalog_path(dataset, data_dir, cache_dir)
    if target.is_file():
        return target
    source = CPP_DIR / "semantic_texts.cpp"
    with TemporaryDirectory(dir=cache_dir) as work_dir:
        work = Path(work_dir)
        program, manifest, output = (work / name for name in ("extract", "requests", "catalog.tsv"))
        write_requests(dataset, manifest)
        subprocess.run(["c++", "-O3", "-std=c++17", str(source), "-o", str(program)], check=True)
        subprocess.run([str(program), str(data_dir / CORPUS_NAME), str(manifest), str(output)], check=True)
        output.replace(target)
    return target


def sample_queries(pairs, rows, limit, seed):
    queries = pairs.loc[rows, "query_id"]
    unique = np.sort(queries.unique())
    chosen = np.random.default_rng(seed).permutation(unique)[:limit]
    return queries.index[queries.isin(chosen)]


def experiment_rows(pairs, stage):
    folds, holdout = development_folds(pairs)
    train, dev = folds[0]
    # The pilot is a deterministic subset of all three final experiment splits.
    sizes = [0, 250, 300] if stage == "pilot" else [0, 620, 850]
    return {
        "train": sample_queries(pairs, train, sizes[0], 801),
        "dev": sample_queries(pairs, dev, sizes[1], 802),
        "holdout": sample_queries(pairs, holdout, sizes[2], 803),
        "test": pairs.index[pairs["label"].lt(0)] if stage == "full" else pairs.index[:0],
    }


def composite_text(title, passage):
    title = title.strip()[:190]
    passage = passage.strip()
    if not title or passage.casefold().startswith(title.casefold()):
        return passage
    return f"{title}. {passage}"


def selected_texts(catalog, requested, dataset):
    lookup = np.zeros(len(dataset.pairs), dtype=bool)
    lookup[requested] = True
    pairs = dataset.pairs["query_id"].to_numpy()
    cols = ("row", "title", "head", "passage")
    chunks = pd.read_csv(
        catalog, sep="\t", names=cols, header=None, quoting=csv.QUOTE_NONE, encoding_errors="replace",
        keep_default_na=False, dtype={"row": np.int64}, chunksize=4800,
    )
    for chunk in chunks:
        sub = chunk.loc[lookup[chunk["row"].to_numpy()]]
        if sub.empty:
            continue
        indices = sub["row"].to_numpy()
        yield indices, [(dataset.queries[pairs[row]], body) for row, body in zip(indices, (
            composite_text(title, passage) for title, passage in zip(sub["title"], sub["passage"])
        ))]


class CrossEncoder:
    def __init__(self, onnx_file, tokenizer_file, threads, length):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.tokenizer.enable_truncation(max_length=length, strategy="longest_first")
        self.pad_id = next(
            (i for token in ("<pad>", "[PAD]") if (i := self.tokenizer.token_to_id(token)) is not None),
            None,
        )
        if self.pad_id is None:
            raise ValueError(f"No padding token in {tokenizer_file}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_file), options, providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}
        unknown = self.inputs - {"input_ids", "attention_mask", "token_type_ids"}
        if unknown:
            raise ValueError(f"Unsupported ONNX inputs: {unknown}")

    def score(self, texts, batch_size):
        tokens = self.tokenizer.encode_batch(texts, add_special_tokens=True)
        order = sorted(range(len(tokens)), key=lambda index: len(tokens[index].ids))
        result = np.empty(len(tokens), dtype=np.float32)
        for start in range(0, len(tokens), batch_size):
            batch = order[start:start + batch_size]
            width = len(tokens[batch[-1]].ids)
            shape = (len(batch), width)
            ids = np.full(shape, self.pad_id, dtype=np.int64)
            mask = np.zeros(shape, dtype=np.int64)
            types = np.zeros(shape, dtype=np.int64)
            for i, index in enumerate(batch):
                values = tokens[index].ids
                ids[i, :len(values)] = values
                mask[i, :len(values)] = 1
                types[i, :len(values)] = tokens[index].type_ids
            inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
            values = self.session.run(None, {key: inputs[key] for key in self.inputs})[0].ravel()
            result[batch] = values
        return result


def cache_scores(path, scores):
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, scores, allow_pickle=False)
    tmp.replace(path)


def score_rows(dataset, catalog, model_name, model_dir, cache_dir, rows, threads, length, batch_size):
    onnx_file = model_dir / MODEL_FILES[model_name]
    tokenizer_file = model_dir / "tokenizer.json"
    checksum = file_digest(onnx_file)
    if checksum != MODEL_CHECKSUMS[model_name] or file_digest(tokenizer_file) != TOKENIZER_CHECKSUMS[model_name]:
        raise ValueError(f"Unexpected checkpoint or tokenizer in {model_dir}")
    fingerprint = hashlib.sha256(
        f"{catalog.stem}:{catalog.stat().st_size}:{checksum}:{length}".encode()
    ).hexdigest()[:16]
    path = cache_dir / f"{model_name}_{fingerprint}.npy"
    scores = np.load(path, allow_pickle=False) if path.is_file() else np.full(len(dataset.pairs), np.nan, np.float32)
    missing = rows[~np.isfinite(scores[rows])]
    if not len(missing):
        return scores
    model = CrossEncoder(onnx_file, tokenizer_file, threads, length)
    started = perf_counter()
    done = 0
    print(f"{model_name}: scoring {len(missing):,} pairs", flush=True)
    for indices, texts in selected_texts(catalog, missing, dataset):
        scores[indices] = model.score(texts, batch_size)
        done += len(indices)
        cache_scores(path, scores)
        print(f"{model_name}: {done:,}/{len(missing):,} pairs, {done / (perf_counter() - started):.1f}/s", flush=True)
    if not np.isfinite(scores[rows]).all():
        raise ValueError(f"{model_name} scores are incomplete or non-finite")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--stage", choices=("pilot", "validation", "full", "test"), default="pilot")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--model", choices=tuple(MODEL_FILES), default="minilm")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--threads", type=int, default=7)
    parser.add_argument("--max-length", type=int, default=112)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    dataset = load_data(args.data_dir, args.stage != "test")
    catalog = make_catalog(dataset, args.data_dir, args.cache_dir)
    splits = (
        experiment_rows(dataset.pairs, args.stage)
        if args.stage != "test"
        else {"test": dataset.pairs.index}
    )
    rows = np.unique(np.concatenate([indices.to_numpy() for indices in splits.values()]))
    model_dir = args.model_dir or args.cache_dir / args.model
    scores = score_rows(
        dataset, catalog, args.model, model_dir, args.cache_dir, rows, args.threads, args.max_length, args.batch_size
    )
    filename = args.cache_dir / f"semantic_{args.model}_{args.stage}_ready.npz"
    np.savez(filename, scores=scores, **{name: index.to_numpy() for name, index in splits.items()})
    print(f"Saved semantic scores to {filename}", flush=True)


if __name__ == "__main__":
    main()
