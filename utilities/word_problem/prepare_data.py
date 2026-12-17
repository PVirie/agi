"""
Train / test sets of the group word problems in utilities/word_problem/environments.py, for supervised training.

Split, as upstream's src/main.py get_dataset (strict_len=False): train holds every word of lengths 2..k-1 plus
train_size of the (deduplicated) length-k words; test holds the remaining length-k words, so no test word is in train.

Tasks
  tagging:  Merrill et al.'s prefix products of a group (any upstream group name). Words come from upstream's
            data/{group}={L}.csv (missing lengths below k are skipped, as upstream does), or with --generate from
            our own sampler, like upstream's generate_data.py: unique words, every word when num_samples >= n^L.
  identity: PaTH's A5 identity check, sampled by Identity_Word_Environment (balanced per length; words of lengths
            below k are drawn independently, so short ones repeat).

Each split is saved as {root}/{name}/{train,test}.npz, with meta.json alongside:
  inputs  (N, k) int64: token = element (tagging) or letter (identity) index + 1, TOKEN_PAD (0) past the word's end,
          the same observations as the RL environments
  targets (N, k) int64: tagging the prefix product at every step; identity -1 except 1/0 (identity or not) at the
          word's last step; IGNORE_INDEX (-1) past the end, e.g. cross_entropy(..., ignore_index=IGNORE_INDEX)
  lengths (N,)   int64: word lengths
meta.json holds the vocabulary sizes (num_tokens with pad, num_classes) and the arguments that built the sets.

Run inside docker (APP_ROOT, abstract_algebra), e.g.
  python3 -m utilities.word_problem.prepare_data --task tagging --group A5 --length 10
  python3 -m utilities.word_problem.prepare_data --task identity --length 10 --num-samples 100000
or from a training script: train, test, meta = load_dataset("tagging", "A5", 10)
"""
import os
import json
import argparse
import itertools
import urllib.error

import numpy as np

from utilities.word_problem.environments import (
    DATA_CACHE, TOKEN_PAD, PATH_GENERATORS, cayley_table, load_upstream_data, Identity_Word_Environment,
)

IGNORE_INDEX = -1
FORMAT_VERSION = 1


def dataset_name(task, group, k, generate):
    if task == "identity":
        return f"identity_A5_k_{k}"
    return f"tagging_{group}_k_{k}_{'generated' if generate else 'upstream'}"


def _pad(words, targets, k):
    """words, targets: (N, L) -> inputs, targets, lengths padded to k"""
    n, length = words.shape
    inputs = np.full((n, k), TOKEN_PAD, dtype=np.int64)
    padded = np.full((n, k), IGNORE_INDEX, dtype=np.int64)
    inputs[:, :length] = words + 1
    padded[:, :length] = targets
    return {"inputs": inputs, "targets": padded, "lengths": np.full(n, length, dtype=np.int64)}


def _from_examples(examples, length, k):
    words = np.array([w for w, _ in examples], dtype=np.int64).reshape(-1, length)
    targets = np.array([t for _, t in examples], dtype=np.int64).reshape(-1, length)
    return _pad(words, targets, k)


def _concat(parts):
    return {key: np.concatenate([p[key] for p in parts]) for key in ("inputs", "targets", "lengths")}


def _select(data, index):
    return {key: value[index] for key, value in data.items()}


def _dedupe(data):
    # a word fixes its targets, so unique inputs are unique examples; keep first occurrences in order
    _, first = np.unique(data["inputs"], axis=0, return_index=True)
    return _select(data, np.sort(first))


def _upstream_tagging(group, length, k, max_samples):
    try:
        examples = load_upstream_data(group, length, max_samples=max_samples)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    return _from_examples(examples, length, k)


def _generated_tagging(table, length, k, num_samples, rng):
    n = table.shape[0]
    if num_samples >= n ** length:
        words = np.array(list(itertools.product(range(n), repeat=length)), dtype=np.int64)
    else:
        # draw until num_samples unique words, as upstream's generate_data.py
        words = np.empty((0, length), dtype=np.int64)
        while len(words) < num_samples:
            words = np.concatenate([words, rng.integers(0, n, size=(num_samples - len(words), length))])
            _, first = np.unique(words, axis=0, return_index=True)
            words = words[np.sort(first)]
    targets = np.empty_like(words)
    acc = np.zeros(len(words), dtype=np.int64)  # upstream's scan starts at element 0, the identity
    for t in range(length):
        acc = table[acc, words[:, t]]
        targets[:, t] = acc
    return _pad(words, targets, k)


def _generated_identity(length, k, num_samples, seed):
    env = Identity_Word_Environment(batch_size=1, lengths=[length], seed=seed)
    return _from_examples([env._next_word() for _ in range(num_samples)], length, k)


def prepare(task="tagging", group="A5", k=10, train_size=0.8, generate=False, num_samples=100000,
            max_samples=None, seed=20261217, root=DATA_CACHE):
    """
    Build and save the train / test sets; returns their directory.
    generate (tagging only): sample words instead of reading upstream's csv files; identity always samples.
    num_samples: words per length when sampling; max_samples: cap on the words read per upstream file.
    """
    if task not in ("tagging", "identity"):
        raise ValueError(f"unknown task {task}")
    if task == "identity" and group != "A5":
        raise ValueError("the identity task is PaTH's A5 task; group applies to the tagging task only")
    if k < 2:
        raise ValueError("k must be at least 2")
    if not 0 < train_size < 1:
        raise ValueError("train_size must be in (0, 1)")
    sampled = generate or task == "identity"

    rng = np.random.default_rng(seed)
    per_length = {}
    missing = []
    for length in range(2, k + 1):
        if task == "identity":
            data = _generated_identity(length, k, num_samples, seed + length)
        elif generate:
            data = _generated_tagging(cayley_table(group), length, k, num_samples, rng)
        else:
            data = _upstream_tagging(group, length, k, max_samples)
        if data is None:
            if length == k:
                raise FileNotFoundError(f"upstream has no data for {group}={k}; pick another k or use --generate")
            missing.append(length)
            continue
        per_length[length] = data

    last = _dedupe(per_length.pop(k))
    order = rng.permutation(len(last["lengths"]))
    num_train = int(round(train_size * len(order)))
    if num_train == 0 or num_train == len(order):
        raise ValueError(f"{len(order)} unique length-{k} words cannot be split by train_size {train_size}")
    train = _concat(list(per_length.values()) + [_select(last, order[:num_train])])
    train = _select(train, rng.permutation(len(train["lengths"])))
    test = _select(last, order[num_train:])

    if task == "identity":
        num_tokens, num_classes = 2 * len(PATH_GENERATORS) + 1, 2
    else:
        num_classes = cayley_table(group).shape[0]
        num_tokens = num_classes + 1

    meta = {
        "version": FORMAT_VERSION,
        "task": task, "group": group, "k": k, "train_size": train_size,
        "source": "generated" if sampled else "upstream",
        "num_samples": num_samples if sampled else None,
        "max_samples": None if sampled else max_samples,
        "seed": seed,
        "num_tokens": num_tokens, "num_classes": num_classes,
        "pad_token": TOKEN_PAD, "ignore_index": IGNORE_INDEX,
        "train_lengths": sorted(set(train["lengths"].tolist())),
        "missing_lengths": missing,
        "num_train": int(len(train["lengths"])), "num_test": int(len(test["lengths"])),
    }

    path = os.path.join(root, dataset_name(task, group, k, generate))
    os.makedirs(path, exist_ok=True)
    for split, data in (("train", train), ("test", test)):
        part = os.path.join(path, f"{split}.npz.part")
        with open(part, "wb") as f:
            np.savez_compressed(f, **data)
        os.replace(part, os.path.join(path, f"{split}.npz"))
    # meta last: its presence marks a complete set
    part = os.path.join(path, "meta.json.part")
    with open(part, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(part, os.path.join(path, "meta.json"))
    return path


def load_dataset(task="tagging", group="A5", k=10, train_size=0.8, generate=False, num_samples=100000,
                 max_samples=None, seed=20261217, root=DATA_CACHE):
    """
    returns train, test (dicts of inputs, targets, lengths arrays) and meta,
    preparing them first if they are missing or were built with other arguments
    """
    path = os.path.join(root, dataset_name(task, group, k, generate))
    meta_path = os.path.join(path, "meta.json")
    sampled = generate or task == "identity"
    wanted = {
        "version": FORMAT_VERSION, "train_size": train_size, "seed": seed,
        "num_samples": num_samples if sampled else None,
        "max_samples": None if sampled else max_samples,
    }
    meta = None
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    if meta is None or any(meta.get(key) != value for key, value in wanted.items()):
        prepare(task, group, k, train_size, generate, num_samples, max_samples, seed, root)
        with open(meta_path) as f:
            meta = json.load(f)
    splits = []
    for split in ("train", "test"):
        with np.load(os.path.join(path, f"{split}.npz")) as data:
            splits.append({key: data[key] for key in data.files})
    return splits[0], splits[1], meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task",        "-t",  type=str, default="tagging", choices=["tagging", "identity"])
    parser.add_argument("--group",       "-g",  type=str, default="A5", help="Group of the tagging task, upstream naming. Default is 'A5'.")
    parser.add_argument("--length",      "-k",  type=int, default=10, help="Longest word length k; train mixes 2..k, test is length k. Default is 10.")
    parser.add_argument("--train-size",  "-ts", type=float, default=0.8, help="Fraction of the length-k words in train. Default is 0.8.")
    parser.add_argument("--generate",           action="store_true", help="Tagging: sample words instead of reading upstream's csv files.")
    parser.add_argument("--num-samples", "-n",  type=int, default=100000, help="Words per length when sampling. Default is 100000.")
    parser.add_argument("--max-samples",        type=int, default=None, help="Cap on the words read per upstream file. Default is all.")
    parser.add_argument("--seed",               type=int, default=20261217)
    parser.add_argument("--root",               type=str, default=DATA_CACHE, help=f"Output root. Default is {DATA_CACHE}.")
    args = parser.parse_args()

    path = prepare(args.task, args.group, args.length, args.train_size, args.generate, args.num_samples,
                   args.max_samples, args.seed, args.root)
    with open(os.path.join(path, "meta.json")) as f:
        print(f"Saved to {path}\n{f.read()}")
