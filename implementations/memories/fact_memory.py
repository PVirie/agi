import numpy as np

from interfaces.memory import Fact_Memory, Fact_Memory_Operation_Type


OP = Fact_Memory_Operation_Type
HEAD_OPS = OP.BACK | OP.FORWARD | OP.DONE


class NP_Fact_Memory(Fact_Memory):
    """
    Append-only store of facts (an observation plus the action that led to it), read through a window of
    window_size facts that ends at a movable head. Facts get absolute indices 0, 1, ... since the last reset and
    live in a ring buffer of `capacity` slots; once full, the oldest facts are dropped.

    Head ops (one per row per step): BACK / FORWARD jump the head by `stride` facts (default window_size: adjacent,
    non-overlapping blocks; smaller strides overlap; jumps are clipped at the oldest / latest fact), DONE returns it to the latest
    fact and closes the look-back. While the head is at the latest fact it follows new writes.

    Credit: each fact is stamped with the caller's cause_time when written. get_cause_times() is the earliest stamp
    read since the look-back opened (first successful BACK) or, with no open look-back, the oldest stamp in the
    current window. All steps from that stamp to now share the action's return. -1 = before the training window.

    Cache: facts never change after being written, so per-fact encodings (numpy or torch, any trailing shape) can be
    stored next to them and reused while the fact is retained. They are invalidated when the slot is overwritten,
    on reset, and by clear_cache() (call it whenever the encoder's weights change).
    """

    def __init__(self, num_batches, capacity, window_size, fact_dim, stride=None, empty_value=0.0):
        if not 1 <= window_size <= capacity:
            raise ValueError(f"window_size must be in [1, capacity], got {window_size} for capacity {capacity}")
        if stride is None:
            stride = window_size
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        self.capacity = capacity
        self.window_size = window_size
        self.stride = stride
        self.empty_value = empty_value

        self.facts = np.full((num_batches, capacity, fact_dim), empty_value, dtype=np.float32)
        self.stamps = np.full((num_batches, capacity), -1, dtype=np.int64)
        self.count = np.zeros((num_batches,), dtype=np.int64)   # facts written since reset
        self.head = np.zeros((num_batches,), dtype=np.int64)    # absolute index of the newest fact in the window

        self.looking_back = np.zeros((num_batches,), dtype=bool)
        self.earliest = np.full((num_batches,), -1, dtype=np.int64)

        self.cache = None   # (num_batches, capacity, ...) allocated on the first write_cache
        self.cache_valid = np.zeros((num_batches, capacity), dtype=bool)


    @property
    def num_batches(self):
        return self.facts.shape[0]


    def oldest(self):
        return np.maximum(self.count - self.capacity, 0)


    def head_lag(self):
        # how many facts the head is behind the latest one; 0 = live
        return np.where(self.count > 0, self.count - 1 - self.head, 0)


    def _window(self):
        # absolute indices (B, W) of the window, oldest first; ring slots; validity
        indices = self.head[:, None] - (self.window_size - 1) + np.arange(self.window_size)[None, :]
        valid = (indices >= self.oldest()[:, None]) & (indices < self.count[:, None])
        slots = np.where(valid, indices, 0) % self.capacity
        return indices, slots, valid


    def read(self):
        indices, slots, valid = self._window()
        batch_idx = np.arange(self.num_batches)[:, None]
        facts = np.where(valid[:, :, None], self.facts[batch_idx, slots], self.empty_value).astype(np.float32)
        ages = np.where(valid, self.count[:, None] - 1 - indices, 0)
        return facts, valid, ages


    def _window_min_stamp(self):
        # facts are written in time order, so the oldest valid fact holds the window's earliest stamp
        _, slots, valid = self._window()
        first = np.argmax(valid, axis=1)
        batch_idx = np.arange(self.num_batches)
        stamps = self.stamps[batch_idx, slots[batch_idx, first]]
        return np.where(valid.any(axis=1), stamps, -1)


    def get_cause_times(self):
        return self.earliest[:, None].copy()


    def reset_timestamp(self):
        # the caller restarted its step indexing: everything stored now predates the training window
        self.stamps.fill(-1)
        self.earliest.fill(-1)


    def reset(self, batch_indices):
        batch_indices = np.asarray(batch_indices, dtype=np.int64)
        self.facts[batch_indices] = self.empty_value
        self.stamps[batch_indices] = -1
        self.count[batch_indices] = 0
        self.head[batch_indices] = 0
        self.looking_back[batch_indices] = False
        self.earliest[batch_indices] = -1
        self.cache_valid[batch_indices] = False
        return np.ones(len(batch_indices), dtype=bool)


    def back(self, batch_indices):
        # fails once the window already shows the oldest retained fact
        b = np.asarray(batch_indices, dtype=np.int64)
        oldest = self.oldest()[b]
        ok = (self.count[b] > 0) & (self.head[b] - (self.window_size - 1) > oldest)
        moved = b[ok]
        lowest_head = np.minimum(oldest[ok] + self.window_size - 1, self.count[moved] - 1)
        self.head[moved] = np.maximum(self.head[moved] - self.stride, lowest_head)
        self.looking_back[moved] = True
        return ok


    def forward(self, batch_indices):
        b = np.asarray(batch_indices, dtype=np.int64)
        ok = (self.count[b] > 0) & (self.head[b] < self.count[b] - 1)
        moved = b[ok]
        self.head[moved] = np.minimum(self.head[moved] + self.stride, self.count[moved] - 1)
        return ok


    def done(self, batch_indices):
        b = np.asarray(batch_indices, dtype=np.int64)
        self.head[b] = np.maximum(self.count[b] - 1, 0)
        self.looking_back[b] = False
        return np.ones(len(b), dtype=bool)


    def write(self, batch_indices, write_value, cause_time):
        b = np.asarray(batch_indices, dtype=np.int64)
        if len(b) == 0:
            return np.ones(0, dtype=bool)
        live = self.head[b] >= self.count[b] - 1
        slots = self.count[b] % self.capacity
        self.facts[b, slots] = write_value
        self.stamps[b, slots] = cause_time
        self.cache_valid[b, slots] = False
        self.count[b] += 1
        self.head[b] = np.where(live, self.count[b] - 1, np.maximum(self.head[b], self.oldest()[b]))
        return np.ones(len(b), dtype=bool)


    def peek(self, operations):
        """
        operations: list of head ops (IDLE / BACK / FORWARD / DONE), each applied to every row
        returns, per op, read() of the window that op would show if executed now (without a write); the state is unchanged
        """
        rows = np.arange(self.num_batches)
        head, looking_back = self.head.copy(), self.looking_back.copy()
        windows = []
        for op in operations:
            if op & ~HEAD_OPS or len([f for f in (OP.BACK, OP.FORWARD, OP.DONE) if op & f]) > 1:
                raise ValueError(f"peek takes a single head op, got {op!r}")
            for flag, op_fn in ((OP.BACK, self.back), (OP.FORWARD, self.forward), (OP.DONE, self.done)):
                if op & flag:
                    op_fn(rows)
            windows.append(self.read())
            self.head[:], self.looking_back[:] = head, looking_back
        return windows


    def execute(self, operations, write_value, cause_time):
        """
        operations: list (B) of Fact_Memory_Operation_Type; at most one of BACK / FORWARD / DONE per row,
                    optionally combined with RESET and WRITE. Applied in order RESET, head op, WRITE.
        write_value: (B, fact_dim), used by WRITE rows
        cause_time: step index (scalar or (B,)) stamped on the facts written now
        returns success (B,) bool
        """
        batch_size = len(operations)
        batch_indices = np.arange(batch_size)
        success = np.ones(batch_size, dtype=bool)
        write_value = np.asarray(write_value)
        cause_time = np.broadcast_to(np.asarray(cause_time, dtype=np.int64), (batch_size,))

        def rows_with(flag):
            return batch_indices[np.array([bool(op & flag) for op in operations], dtype=bool)]

        unknown = [op for op in operations if op & ~(HEAD_OPS | OP.RESET | OP.WRITE)]
        if unknown:
            raise ValueError(f"unhandled fact memory operation: {unknown[0]!r}")
        conflicting = [op for op in operations if len([f for f in (OP.BACK, OP.FORWARD, OP.DONE) if op & f]) > 1]
        if conflicting:
            raise ValueError(f"at most one head op per step, got {conflicting[0]!r}")

        reset_rows = rows_with(OP.RESET)
        if len(reset_rows) > 0:
            self.reset(reset_rows)
        for flag, op_fn in ((OP.BACK, self.back), (OP.FORWARD, self.forward), (OP.DONE, self.done)):
            rows = rows_with(flag)
            if len(rows) > 0:
                success[rows] &= op_fn(rows)
        write_rows = rows_with(OP.WRITE)
        if len(write_rows) > 0:
            self.write(write_rows, write_value[write_rows], cause_time[write_rows])

        window_min = self._window_min_stamp()
        self.earliest = np.where(self.looking_back, np.minimum(self.earliest, window_min), window_min)

        return success


    # ------------------------------------------------------------------ cache

    def _to_backend(self, index):
        # numpy indices for numpy caches, device tensors for torch caches
        if isinstance(self.cache, np.ndarray):
            return index
        import torch
        return torch.as_tensor(index, device=self.cache.device)


    def read_cache(self):
        """returns (cache (B, W, ...) or None, cache_valid (B, W) bool) aligned with read(); invalid entries are stale"""
        _, slots, valid = self._window()
        batch_idx = np.arange(self.num_batches)[:, None]
        cache_valid = valid & self.cache_valid[batch_idx, slots]
        if self.cache is None:
            return None, cache_valid
        rows = np.repeat(batch_idx, self.window_size, axis=1)
        values = self.cache[self._to_backend(rows), self._to_backend(slots)]
        return values, cache_valid


    def write_cache(self, values, mask=None):
        """values: (B, W, ...) encodings aligned with read(); mask: optional (B, W) bool of entries to store"""
        _, slots, valid = self._window()
        target = valid if mask is None else valid & np.asarray(mask, dtype=bool)
        if self.cache is None:
            shape = (self.num_batches, self.capacity) + tuple(values.shape[2:])
            self.cache = np.zeros(shape, dtype=values.dtype) if isinstance(values, np.ndarray) else values.new_zeros(shape)
        if not isinstance(values, np.ndarray):
            values = values.detach()
        rows, cols = np.nonzero(target)
        self.cache[self._to_backend(rows), self._to_backend(slots[rows, cols])] = values[self._to_backend(rows), self._to_backend(cols)]
        self.cache_valid[rows, slots[rows, cols]] = True


    def clear_cache(self):
        self.cache_valid.fill(False)



if __name__ == "__main__":

    def assert_equal(name, actual, expected):
        if not np.array_equal(actual, expected):
            raise AssertionError(f"FAIL [{name}]\n  expected: {expected}\n  actual:   {actual}")
        print(f"  PASS  {name}")

    def fact(*values):
        return np.array([[v] for v in values], dtype=np.float32)

    print("TEST 1: live window follows writes, oldest first, padded on the left")
    m = NP_Fact_Memory(num_batches=1, capacity=8, window_size=3, fact_dim=1, stride=1)
    for t in range(2):
        m.execute([OP.WRITE], fact(t + 1), cause_time=t)
    facts, valid, ages = m.read()
    assert_equal("facts", facts[0, :, 0], [0, 1, 2])
    assert_equal("valid", valid[0], [False, True, True])
    assert_equal("ages", ages[0], [0, 1, 0])
    assert_equal("cause = oldest stamp in window", m.get_cause_times(), [[0]])
    for t in range(2, 5):
        m.execute([OP.WRITE], fact(t + 1), cause_time=t)
    assert_equal("window slides", m.read()[0][0, :, 0], [3, 4, 5])
    assert_equal("cause slides with the window when not looking back", m.get_cause_times(), [[2]])

    print("TEST 2: BACK opens a look-back, FORWARD keeps it, DONE closes it")
    ok = m.execute([OP.BACK], fact(0), cause_time=5)
    assert_equal("back ok", ok, [True])
    assert_equal("window moved back", m.read()[0][0, :, 0], [2, 3, 4])
    assert_equal("cause = earliest read", m.get_cause_times(), [[1]])
    m.execute([OP.BACK], fact(0), cause_time=6)
    m.execute([OP.FORWARD], fact(0), cause_time=7)
    assert_equal("forward moves", m.read()[0][0, :, 0], [2, 3, 4])
    assert_equal("cause keeps the earliest of the look-back", m.get_cause_times(), [[0]])
    m.execute([OP.BACK], fact(0), cause_time=8)
    assert_equal("back fails when the window shows the oldest fact", m.execute([OP.BACK], fact(0), cause_time=9), [False])
    m.execute([OP.DONE], fact(0), cause_time=10)
    assert_equal("done returns to latest", m.read()[0][0, :, 0], [3, 4, 5])
    assert_equal("done closes the look-back", m.get_cause_times(), [[2]])
    assert_equal("forward fails at latest", m.execute([OP.FORWARD], fact(0), cause_time=11), [False])

    print("TEST 3: writes do not drag a head that is looking back; DONE|WRITE shows the new fact")
    m.execute([OP.BACK], fact(0), cause_time=12)
    m.execute([OP.WRITE], fact(6), cause_time=13)
    assert_equal("head stays", m.read()[0][0, :, 0], [2, 3, 4])
    assert_equal("lag", m.head_lag(), [2])
    m.execute([OP.DONE | OP.WRITE], fact(7), cause_time=14)
    assert_equal("latest visible", m.read()[0][0, :, 0], [5, 6, 7])
    assert_equal("cause", m.get_cause_times(), [[4]])

    print("TEST 4: ring buffer drops the oldest facts")
    m = NP_Fact_Memory(num_batches=1, capacity=4, window_size=2, fact_dim=1, stride=1)
    for t in range(6):
        m.execute([OP.WRITE], fact(t + 1), cause_time=t)
    assert_equal("oldest", m.oldest(), [2])
    m.execute([OP.BACK], fact(0), cause_time=6)
    m.execute([OP.BACK], fact(0), cause_time=7)
    assert_equal("window at the oldest retained", m.read()[0][0, :, 0], [3, 4])
    assert_equal("cannot go further back", m.execute([OP.BACK], fact(0), cause_time=8), [False])
    for t in range(9, 12):
        m.execute([OP.WRITE], fact(t), cause_time=t)
    facts, valid, _ = m.read()
    assert_equal("head clamped to the retained range", m.head - m.oldest(), [0])
    assert_equal("overwritten facts are hidden", valid[0], [False, True])

    print("TEST 5: per-row ops, RESET, stride, and stamp invalidation")
    m = NP_Fact_Memory(num_batches=3, capacity=8, window_size=2, fact_dim=1, stride=3)
    for t in range(5):
        m.execute([OP.WRITE] * 3, fact(t + 1, t + 1, t + 1), cause_time=t)
    ok = m.execute([OP.BACK, OP.RESET | OP.WRITE, OP.IDLE], fact(9, 9, 9), cause_time=5)
    assert_equal("ok", ok, [True, True, True])
    facts, valid, _ = m.read()
    assert_equal("stride 3 clipped at the oldest", facts[0, :, 0], [1, 2])
    assert_equal("reset row holds only the new fact", (facts[1, :, 0], valid[1]), (np.array([0, 9]), np.array([False, True])))
    assert_equal("idle row", facts[2, :, 0], [4, 5])
    assert_equal("cause per row", m.get_cause_times()[:, 0], [0, 5, 3])
    assert_equal("no further back", m.execute([OP.BACK, OP.IDLE, OP.IDLE], fact(0, 0, 0), cause_time=6), [False, True, True])
    m.reset_timestamp()
    assert_equal("stamps predate the window", m.get_cause_times()[:, 0], [-1, -1, -1])
    m.execute([OP.DONE, OP.WRITE, OP.WRITE], fact(0, 7, 7), cause_time=0)
    assert_equal("windows holding pre-window facts report -1", m.get_cause_times()[:, 0], [-1, -1, -1])
    m.execute([OP.WRITE] * 3, fact(8, 8, 8), cause_time=1)
    assert_equal("new stamps once the window holds only new facts", m.get_cause_times()[:, 0], [-1, 0, 0])

    print("TEST 5b: block jumps (default stride = window_size) and overlapping jumps")
    m = NP_Fact_Memory(num_batches=2, capacity=16, window_size=3, fact_dim=1)
    m2 = NP_Fact_Memory(num_batches=1, capacity=16, window_size=3, fact_dim=1, stride=2)
    for t in range(10):
        m.execute([OP.WRITE] * 2, fact(t + 1, t + 1), cause_time=t)
        m2.execute([OP.WRITE], fact(t + 1), cause_time=t)
    m.execute([OP.BACK, OP.IDLE], fact(0, 0), cause_time=10)
    assert_equal("adjacent block", m.read()[0][0, :, 0], [5, 6, 7])
    m.execute([OP.BACK, OP.IDLE], fact(0, 0), cause_time=11)
    assert_equal("next block", m.read()[0][0, :, 0], [2, 3, 4])
    m.execute([OP.BACK, OP.IDLE], fact(0, 0), cause_time=12)
    assert_equal("last jump clipped at the oldest", m.read()[0][0, :, 0], [1, 2, 3])
    assert_equal("span covers the whole look-back", m.get_cause_times()[0, 0], 0)
    m.execute([OP.FORWARD, OP.IDLE], fact(0, 0), cause_time=13)
    assert_equal("forward by a block", m.read()[0][0, :, 0], [4, 5, 6])
    m2.execute([OP.BACK], fact(0), cause_time=10)
    assert_equal("overlapping jump", m2.read()[0][0, :, 0], [6, 7, 8])

    print("TEST 5c: peek shows each head op's window without changing the state")
    import copy
    m = NP_Fact_Memory(num_batches=2, capacity=16, window_size=3, fact_dim=1)
    for t in range(8):
        m.execute([OP.WRITE] * 2, fact(t + 1, t + 1), cause_time=t)
    m.execute([OP.BACK, OP.IDLE], fact(0, 0), cause_time=8)
    ops = [OP.IDLE, OP.BACK, OP.FORWARD, OP.DONE]
    before = copy.deepcopy(m)
    windows = m.peek(ops)
    for name in ("head", "looking_back", "earliest", "count"):
        assert_equal(f"peek keeps {name}", getattr(m, name), getattr(before, name))
    for op, window in zip(ops, windows):
        executed = copy.deepcopy(before)
        executed.execute([op, op], fact(0, 0), cause_time=9)
        for part, expected in zip(window, executed.read()):
            assert_equal(f"peek {op!r} == execute", part, expected)

    print("TEST 6: invalid op combinations raise")
    for bad in (OP.BACK | OP.FORWARD, OP.DONE | OP.BACK):
        try:
            m.execute([bad, OP.IDLE, OP.IDLE], fact(0, 0, 0), cause_time=0)
        except ValueError:
            print(f"  PASS  {bad!r} rejected")
        else:
            raise AssertionError(f"FAIL {bad!r} accepted")

    def check_cache(make, to_np):
        m = NP_Fact_Memory(num_batches=2, capacity=4, window_size=2, fact_dim=1)
        cache, cache_valid = m.read_cache()
        assert_equal("empty cache", (cache is None, cache_valid.any()), (True, False))
        m.execute([OP.WRITE] * 2, fact(1, 1), cause_time=0)
        m.execute([OP.WRITE, OP.IDLE], fact(2, 0), cause_time=1)
        assert_equal("only written facts are cacheable", m.read_cache()[1], [[False, False], [False, False]])
        facts, _, _ = m.read()
        m.write_cache(make(facts * 10))       # pretend encoding = 10 * fact
        cache, cache_valid = m.read_cache()
        assert_equal("cache valid where facts exist", cache_valid, [[True, True], [False, True]])
        assert_equal("cache values", to_np(cache)[cache_valid][:, 0], [10, 20, 10])
        m.execute([OP.WRITE, OP.BACK], fact(3, 0), cause_time=2)
        cache, cache_valid = m.read_cache()
        assert_equal("new fact uncached, older ones reused", cache_valid, [[True, False], [False, True]])
        assert_equal("reused value follows its fact", to_np(cache)[0, 0, 0], 20)
        for t in range(3):
            m.execute([OP.WRITE, OP.RESET | OP.WRITE], fact(4 + t, 4 + t), cause_time=3 + t)
        assert_equal("overwritten slots and reset rows are invalidated", m.read_cache()[1].any(), False)
        m.write_cache(make(m.read()[0]), mask=np.array([[True, False], [True, True]]))
        assert_equal("masked write, only where facts exist", m.read_cache()[1], [[True, False], [False, True]])
        m.clear_cache()
        assert_equal("clear_cache", m.read_cache()[1].any(), False)

    print("TEST 7: numpy cache")
    check_cache(lambda x: x, lambda x: x)
    try:
        import torch
    except ImportError:
        print("TEST 8: torch cache skipped (torch not installed)")
    else:
        print("TEST 8: torch cache")
        check_cache(lambda x: torch.tensor(x, requires_grad=True), lambda x: x.detach().cpu().numpy())

    print("ALL TESTS PASSED")
