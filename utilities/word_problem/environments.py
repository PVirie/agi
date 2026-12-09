"""
Group word problem environment (Merrill, Petty & Sabharwal, "The Illusion of State in State-Space Models", 2024),
built on the upstream implementation https://github.com/jopetty/word-problem.

Word_Problem_Environment is the paper's token tagging: given a word g_0 g_1 ... g_{n-1} of group elements, the label
at step t is the prefix product g_0 g_1 ... g_t. A5 (non-solvable, NC1-complete) is the hard case; A4_x_Z5 (solvable,
non-abelian) and Z60 (abelian) are the same-size baselines.

Identity_Word_Environment is the A5 task as described by PaTH (Yang et al., "PaTH Attention", 2025, sec. 4.1): a word
over the generators (1 2 3), (1 2 4), (1 2 5) and their inverses, labeled once, at its end, by whether it is the identity.

Groups are built exactly as upstream's src/generate_data.py does (abstract_algebra, the same library), so element
indices, and hence tokens and targets, match upstream's data/{group}={k}.csv files, which can also be loaded directly.
"""
import os
import csv
from functools import reduce

import numpy as np

from utilities.package_install import install

try:
    import abstract_algebra  # noqa: F401
except ImportError:
    # upstream pins this fork (git+https://github.com/jopetty/abstract_algebra); the archive needs no git
    install("https://github.com/jopetty/abstract_algebra/archive/refs/heads/main.zip")

from abstract_algebra.finite_algebras import generate_cyclic_group, generate_symmetric_group

APP_ROOT = os.getenv("APP_ROOT", "/app")
DATA_CACHE = f"{APP_ROOT}/cache/word_problem"
UPSTREAM_DATA_URL = "https://media.githubusercontent.com/media/jopetty/word-problem/main/data/{group}={k}.csv"

# observations are element index + 1; 0 is the pad token (the observation of an idle env slot)
TOKEN_PAD = 0

_group_cache = {}


def _generate_group(kind, n):
    # same as upstream generate_data.generate_group
    if kind == "S":
        return generate_symmetric_group(n)
    if kind == "Z":
        return generate_cyclic_group(n)
    if kind == "A":
        a_n = generate_symmetric_group(n).commutator_subalgebra()
        a_n.name = f"A{n}"
        return a_n
    raise ValueError("Group must be one of S, Z, or A")


def cayley_table(group):
    """
    group: upstream group string, e.g. "A5", "Z60", "S5", or a direct product "A4_x_Z5"
    returns table (n, n) int64 with table[a, b] = index of elements[a] * elements[b], in upstream's element order
    """
    if group not in _group_cache:
        parts = [(g[0], int(g[1:])) for g in group.split("_x_")]
        G = reduce(lambda x, y: x * y, [_generate_group(*p) for p in parts])
        index = {e: i for i, e in enumerate(G.elements)}
        n = len(G.elements)
        table = np.empty((n, n), dtype=np.int64)
        for a, ea in enumerate(G.elements):
            for b, eb in enumerate(G.elements):
                table[a, b] = index[G.op(ea, eb)]
        _group_cache[group] = table
    return _group_cache[group]


def prefix_products(table, word):
    # upstream scan: acc starts at element 0 and acc <- acc * x, so targets match upstream's csv exactly
    targets = np.empty(len(word), dtype=np.int64)
    acc = 0
    for t, x in enumerate(word):
        acc = table[acc, x]
        targets[t] = acc
    return targets


def load_upstream_data(group, k, max_samples=None, download=True):
    """
    Read upstream's data/{group}={k}.csv (columns seed, input, target; space-separated element indices),
    downloading it into DATA_CACHE on first use. Upstream ships A5, A4_x_Z5 and Z60 (k = 2..20, some k missing).
    returns a list of (word, targets) int64 array pairs
    """
    path = os.path.join(DATA_CACHE, f"{group}={k}.csv")
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(path)
        import urllib.request
        import urllib.error
        os.makedirs(DATA_CACHE, exist_ok=True)
        # the larger files (tens of MB) are occasionally cut short; retry before giving up
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(UPSTREAM_DATA_URL.format(group=group, k=k), path + ".part")
                break
            except urllib.error.ContentTooShortError:
                if attempt == 2:
                    raise
        os.replace(path + ".part", path)

    examples = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if max_samples is not None and len(examples) >= max_samples:
                break
            examples.append((
                np.array(row["input"].split(), dtype=np.int64),
                np.array(row["target"].split(), dtype=np.int64),
            ))
    return examples


class Word_Problem_Environment:
    """
    Farama-style batched RL environment over group word problems, in the tagging form of the paper.

    Each episode is one word. At step t:
    Observation: np.array([g_t + 1], dtype=int64), the t-th element of the word (0 is reserved for padding)
    Action:      integer in 0..num_actions-1 (num_actions = num_elements), the predicted prefix product g_0 ... g_t;
                 None idles the env (no step, zero reward, same observation), e.g. for an agent's thought steps
    Reward:      np.array([correct_reward or wrong_reward], dtype=float32) on graded steps (here every step), 0 otherwise
    Termination: after the action on the word's last element; the env then auto-resets to the next word
                 and returns its first element. Episode stats are in info["episode"]:
                 r: return, l: length, acc: fraction of correct graded steps,
                 s: whether every graded step is correct (full-sequence accuracy, the paper's metric)

    Words come from either
      examples: a fixed list of (word, targets) pairs (e.g. load_upstream_data), dealt round-robin;
                with loop=False each env stops (has_more) once the list is exhausted, for one-pass evaluation
      or, if examples is None, fresh random words of a length drawn uniformly from lengths (an int or a list of ints),
      sampled with the env's own rng (seeded by seed / reset(seed)).
    """

    def __init__(self, batch_size, group="A5", lengths=10, examples=None, loop=True,
                 correct_reward=1.0, wrong_reward=0.0, seed=None):
        self.group = group
        self.table = cayley_table(group)
        self.num_elements = self.table.shape[0]
        self._init_common(batch_size, self.num_elements + 1, self.num_elements, lengths, examples, loop,
                          correct_reward, wrong_reward, seed)

    def _init_common(self, batch_size, num_tokens, num_actions, lengths, examples, loop, correct_reward, wrong_reward, seed):
        self.batch_size = batch_size
        self.num_tokens = num_tokens  # observation vocabulary, pad included
        self.num_actions = num_actions
        self.lengths = [lengths] if np.isscalar(lengths) else list(lengths)
        if examples is None and min(self.lengths) < 1:
            raise ValueError("word lengths must be at least 1")
        self.examples = examples
        self.loop = loop
        self.correct_reward = np.float32(correct_reward)
        self.wrong_reward = np.float32(wrong_reward)
        self.reward_size = 1
        self.has_intrinsic_reward = False
        self.seed = seed

        self._available_actions = [list(range(self.num_actions))] * batch_size
        self.reset(seed=seed)

    def _next_word(self):
        if self.examples is not None:
            index = self._next_index % len(self.examples)
            self._next_index += 1
            return self.examples[index]
        length = int(self.rng.choice(self.lengths))
        word = self.rng.integers(0, self.num_elements, size=length)
        return word, prefix_products(self.table, word)

    def _start_episode(self, i):
        self._words[i], self._targets[i] = self._next_word()
        self._positions[i] = 0
        self._returns[i] = 0.0
        self._correct[i] = 0
        self._graded[i] = 0
        self._obs[i] = np.array([self._words[i][0] + 1], dtype=np.int64)

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self._next_index = 0
        self._env_steps = 0
        self._words = [None] * self.batch_size
        self._targets = [None] * self.batch_size
        self._positions = [0] * self.batch_size
        self._returns = [0.0] * self.batch_size
        self._correct = [0] * self.batch_size
        self._graded = [0] * self.batch_size
        self._obs = [None] * self.batch_size
        # with loop=False, envs that would start past the end of the examples are invalid from the start
        self.valid = [self.loop or self.examples is None or i < len(self.examples) for i in range(self.batch_size)]
        for i in range(self.batch_size):
            self._start_episode(i)
        return list(self._obs), [{} for _ in range(self.batch_size)]

    def step(self, actions):
        rewards = []
        terminations = []
        truncations = [False] * self.batch_size
        infos = []
        for i in range(self.batch_size):
            if actions[i] is None:
                rewards.append(np.zeros(self.reward_size, dtype=np.float32))
                terminations.append(False)
                infos.append({})
                continue

            self._env_steps += 1
            pos = self._positions[i]
            target = int(self._targets[i][pos])
            if target >= 0:
                correct = int(actions[i]) == target
                reward = self.correct_reward if correct else self.wrong_reward
                self._correct[i] += int(correct)
                self._graded[i] += 1
            else:
                # ungraded step (target -1): the action has no effect
                reward = np.float32(0.0)
            self._returns[i] += float(reward)
            rewards.append(np.array([reward], dtype=np.float32))

            length = len(self._words[i])
            if pos == length - 1:
                terminations.append(True)
                infos.append({
                    "episode": {
                        "r": self._returns[i],
                        "l": length,
                        "acc": self._correct[i] / max(self._graded[i], 1),
                        "s": float(self._correct[i] == self._graded[i]),
                        "valid": self.valid[i],
                    }
                })
                if not self.loop and self.examples is not None and self._next_index >= len(self.examples):
                    self.valid[i] = False
                self._start_episode(i)
            else:
                terminations.append(False)
                infos.append({})
                self._positions[i] = pos + 1
                self._obs[i] = np.array([self._words[i][pos + 1] + 1], dtype=np.int64)

        return list(self._obs), rewards, terminations, truncations, infos

    def get_available_actions(self):
        return self._available_actions

    def total_env_steps(self):
        return self._env_steps

    def has_more(self):
        return any(self.valid)

    def close(self):
        pass


# PaTH's A5 generators, as cycles on 1..5
PATH_GENERATORS = [(1, 2, 3), (1, 2, 4), (1, 2, 5)]


def _cycle_to_permutation(cycle, n):
    # permutation as a tuple p with p[i] the image of i (0-based)
    p = list(range(n))
    for a, b in zip(cycle, cycle[1:] + cycle[:1]):
        p[a - 1] = b - 1
    return tuple(p)


def generator_group(generators, n=5):
    """
    The group generated by the given cycles on 1..n, with the generators and their inverses as letters.
    returns elements (list of permutation tuples, index 0 the identity),
            letters (list of permutation tuples: the generators, then their inverses in the same order),
            step (num_elements, num_letters) int64: step[s, a] = index of the state s followed by letter a
    A word is read left to right: the state after letters a_1 ... a_t is "apply a_1, then a_2, ..., then a_t".
    """
    gens = [_cycle_to_permutation(tuple(c), n) for c in generators]
    letters = gens + [tuple(np.argsort(g).tolist()) for g in gens]
    identity = tuple(range(n))
    elements = [identity]
    index = {identity: 0}
    frontier = [identity]
    while frontier:
        new = []
        for e in frontier:
            for g in letters:
                f = tuple(g[e[i]] for i in range(n))
                if f not in index:
                    index[f] = len(elements)
                    elements.append(f)
                    new.append(f)
        frontier = new
    step = np.array([[index[tuple(g[e[i]] for i in range(n))] for g in letters] for e in elements], dtype=np.int64)
    return elements, letters, step


class Identity_Word_Environment(Word_Problem_Environment):
    """
    PaTH's A5 word problem (sec. 4.1): is a word over the generators and their inverses the identity?

    Each episode is one word a_1 ... a_n over the letters g_1, g_2, g_3, g_1^-1, g_2^-1, g_3^-1. At step t:
    Observation: np.array([a_t + 1], dtype=int64), letter index + 1 in 1..6 (0 is padding)
    Action:      0 (not the identity) or 1 (the identity); None idles as in Word_Problem_Environment
    Reward:      only the action on the last letter is graded (correct_reward / wrong_reward); earlier actions have
                 no effect and get 0, so a policy that answers "is the word so far the identity?" at every step is optimal
    Episode stats as Word_Problem_Environment; acc and s are both the correctness of the final answer.

    Random words of uniform length are almost never the identity (~1/60), which a constant "no" would exploit, so each
    word is the identity with probability identity_prob (default balanced): identity words are drawn uniformly among
    the identity words of that length (exactly, by counting paths), the others uniformly among the rest.
    Lengths with no identity word (e.g. 1) always give non-identity words.
    """

    def __init__(self, batch_size, lengths=10, identity_prob=0.5, generators=PATH_GENERATORS, n=5,
                 correct_reward=1.0, wrong_reward=0.0, seed=None):
        self.group = "A5" if (list(generators) == PATH_GENERATORS and n == 5) else "generated"
        self.elements, self.letters, self.step_table = generator_group(generators, n)
        self.num_elements = len(self.elements)
        self.num_letters = len(self.letters)
        self.identity_prob = identity_prob
        # predecessor[s, a] = the state that letter a moves to s
        self.predecessor = np.empty_like(self.step_table)
        for s in range(self.num_elements):
            for a in range(self.num_letters):
                self.predecessor[self.step_table[s, a], a] = s
        self._counts = [np.eye(1, self.num_elements, 0, dtype=np.float64)[0]]  # _counts[t][s]: words of length t reaching s
        self._init_common(batch_size, self.num_letters + 1, 2, lengths, None, True, correct_reward, wrong_reward, seed)

    def _path_counts(self, length):
        while len(self._counts) <= length:
            previous = self._counts[-1]
            counts = np.zeros(self.num_elements, dtype=np.float64)
            for a in range(self.num_letters):
                np.add.at(counts, self.step_table[:, a], previous)
            self._counts.append(counts)
        return self._counts

    def reduce(self, word):
        state = 0
        for a in word:
            state = self.step_table[state, a]
        return state

    def _next_word(self):
        length = int(self.rng.choice(self.lengths))
        counts = self._path_counts(length)
        if counts[length][0] > 0 and self.rng.random() < self.identity_prob:
            # walk back from the identity, each letter weighted by the number of words reaching its predecessor
            word = np.empty(length, dtype=np.int64)
            state = 0
            for t in range(length, 0, -1):
                weights = counts[t - 1][self.predecessor[state]]
                a = int(self.rng.choice(self.num_letters, p=weights / weights.sum()))
                word[t - 1] = a
                state = self.predecessor[state, a]
            label = 1
        else:
            while True:
                word = self.rng.integers(0, self.num_letters, size=length)
                if self.reduce(word) != 0:
                    break
            label = 0
        targets = np.full(length, -1, dtype=np.int64)
        targets[-1] = label
        return word, targets


if __name__ == "__main__":
    import itertools

    for group, n in [("A5", 60), ("Z60", 60), ("A4_x_Z5", 60), ("S3", 6)]:
        T = cayley_table(group)
        assert T.shape == (n, n), group
        assert (T[0] == np.arange(n)).all() and (T[:, 0] == np.arange(n)).all(), f"{group}: element 0 must be the identity"
        assert all((np.sort(row) == np.arange(n)).all() for row in T), f"{group}: rows must be permutations (latin square)"
        a, b, c = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
        assert (T[T[a, b], c] == T[a, T[b, c]]).all(), f"{group} is not associative"
        commutative = (T == T.T).all()
        assert commutative == (group == "Z60"), f"{group}: commutativity"

    # the tagging labels reproduce upstream's data files exactly
    for group, k in [("A5", 2), ("A5", 3), ("A4_x_Z5", 3), ("Z60", 3)]:
        examples = load_upstream_data(group, k)
        assert len(examples) > 0
        T = cayley_table(group)
        for word, targets in examples:
            assert len(word) == k and (prefix_products(T, word) == targets).all(), f"{group}={k}: {word} -> {targets}"

    # random words: an oracle gets every step right, idling neither steps nor rewards, stats per episode
    env = Word_Problem_Environment(batch_size=4, group="A5", lengths=[3, 5], seed=7)
    obs, _ = env.reset()
    episodes = []
    for t in itertools.count():
        idle = t % 3 == 2
        targets = [None if (idle and i % 2 == 0) else int(env._targets[i][env._positions[i]]) for i in range(4)]
        before = [o.copy() for o in obs]
        obs, rewards, dones, truncs, infos = env.step(targets)
        for i in range(4):
            if targets[i] is None:
                assert rewards[i][0] == 0 and not dones[i] and (obs[i] == before[i]).all()
            else:
                assert rewards[i][0] == 1.0
            if dones[i]:
                episodes.append(infos[i]["episode"])
        if len(episodes) >= 20:
            break
    assert all(e["s"] == 1.0 and e["acc"] == 1.0 and e["l"] in (3, 5) and e["r"] == e["l"] for e in episodes)
    assert {e["l"] for e in episodes} == {3, 5}

    # same seed, same words
    a = Word_Problem_Environment(batch_size=3, lengths=6, seed=1)
    b = Word_Problem_Environment(batch_size=3, lengths=6, seed=1)
    assert all((x == y).all() for x, y in zip(a._words, b._words))

    # a constant guess fails the full sequence; fixed examples run once with loop=False
    examples = load_upstream_data("A5", 3, max_samples=10)
    env = Word_Problem_Environment(batch_size=4, group="A5", examples=examples, loop=False)
    env.reset()
    finished = []
    while env.has_more():
        _, rewards, dones, _, infos = env.step([0] * 4)
        finished += [info["episode"] for info in infos if "episode" in info and info["episode"]["valid"]]
    assert len(finished) == 10 and all(e["l"] == 3 for e in finished)
    assert sum(e["s"] for e in finished) < 10

    # PaTH's generators give all of A5; the identity check is right and balanced, the walk-back sampler is uniform
    env = Identity_Word_Environment(batch_size=8, lengths=[1, 2, 5, 12], seed=3)
    assert env.num_elements == 60 and env.num_tokens == 7 and env.num_actions == 2
    assert all(sum(p[i] > p[j] for i in range(5) for j in range(i + 1, 5)) % 2 == 0 for p in env.elements), "PaTH's generators are even"

    def compose(word):
        state = tuple(range(5))
        for a in word:
            g = env.letters[a]
            state = tuple(g[state[i]] for i in range(5))
        return state

    labels = {k: [] for k in env.lengths}
    for _ in range(4000):
        word, targets = env._next_word()
        assert (targets[:-1] == -1).all() and targets[-1] == int(compose(word) == tuple(range(5)))
        labels[len(word)].append(targets[-1])
    assert sum(labels[1]) == 0, "no single letter is the identity"
    for k in (2, 5, 12):
        assert abs(np.mean(labels[k]) - 0.5) < 0.06, (k, np.mean(labels[k]))
    assert env._path_counts(2)[2][0] == 6, "the identity words of length 2 are g g^-1 and g^-1 g"
    seen = {}
    for _ in range(6000):
        word, targets = env._next_word()
        if len(word) == 2 and targets[-1] == 1:
            seen[tuple(word)] = seen.get(tuple(word), 0) + 1
    assert len(seen) == 6 and max(seen.values()) < 2 * min(seen.values()), seen

    # only the last answer is graded; an oracle that answers "identity so far" at every step solves every word
    obs, _ = env.reset()
    prefixes = [[] for _ in range(8)]
    finished = []
    while len(finished) < 50:
        actions = []
        for i in range(8):
            prefixes[i].append(int(obs[i][0]) - 1)
            actions.append(int(env.reduce(prefixes[i]) == 0))
        obs, rewards, dones, _, infos = env.step(actions)
        for i in range(8):
            if dones[i]:
                finished.append(infos[i]["episode"])
                prefixes[i] = []
            else:
                assert rewards[i][0] == 0
    assert all(e["s"] == 1.0 and e["acc"] == 1.0 and e["r"] == 1.0 for e in finished)

    print("All tests passed!")
