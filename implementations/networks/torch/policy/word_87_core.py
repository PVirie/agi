import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from implementations.networks.torch.components.base import init_weights
from implementations.networks.torch.components.std_lstm import make_recurrent_stack
from utilities.safe_torch_module import Safe_nn_Module


INPUT_SOURCE = 0
OUTPUT_SOURCE = 1


def bandwidth_weights(scores, valid, bandwidth, hard=False, iterations=30):
    """
    Attention weights reading at most `bandwidth` items:
        sum_i a_i = n, 0 <= a_i <= 1, a_i = 0 on invalid items, where n = min(bandwidth, number of valid items)
    soft: a_i = sigmoid(z_i - tau), tau set so the weights sum to n; the maximizer of <a, z> + sum_i H(a_i) over that set
          (H the binary entropy), so it tends to the hard top-n selection as the scores spread apart.
          tau is found by bisection without gradients, then one Newton step with gradients from the root gives
          tau's implicit-function gradient (d tau / d z_j = a_j' / sum_i a_i'), so the weights' gradient keeps sum = n.
    hard: weight 1 on the n highest-scoring valid items, 0 elsewhere (no gradient).
    scores (..., M) float, valid (..., M) bool -> weights (..., M) float32, n (...) float32
    """
    scores = scores.float()
    n_valid = valid.sum(dim=-1).float()
    n = torch.clamp(n_valid, max=float(bandwidth))
    # with no more valid items than the bandwidth every valid item is read in full
    full = n_valid <= bandwidth

    if hard:
        masked = scores.masked_fill(~valid, float("-inf"))
        order = masked.argsort(dim=-1, descending=True)
        ranks = order.argsort(dim=-1)
        return ((ranks < n.unsqueeze(-1)) & valid).float(), n

    with torch.no_grad():
        # at tau = min - 20 every valid sigmoid is ~1 (sum ~ n_valid >= n), at max + 20 ~0 (sum ~ 0 <= n)
        lo = scores.masked_fill(~valid, float("inf")).amin(dim=-1) - 20.0
        hi = scores.masked_fill(~valid, float("-inf")).amax(dim=-1) + 20.0
        lo = torch.where(full, torch.zeros_like(lo), lo)
        hi = torch.where(full, torch.ones_like(hi), hi)
        for _ in range(iterations):
            mid = (lo + hi) / 2
            total = (torch.sigmoid(scores - mid.unsqueeze(-1)) * valid).sum(dim=-1)
            above = total > n
            lo = torch.where(above, mid, lo)
            hi = torch.where(above, hi, mid)
        root = (lo + hi) / 2

    s = torch.sigmoid(scores - root.unsqueeze(-1)) * valid
    slope = (s * (1 - s)).sum(dim=-1)
    # saturated weights have no slope (already a hard selection); skip the step there
    tau = root + (s.sum(dim=-1) - n) / slope.clamp_min(1e-6) * (slope > 1e-6)
    weights = torch.sigmoid(scores - tau.unsqueeze(-1)) * valid
    weights = torch.where(full.unsqueeze(-1), valid.float(), weights)
    return weights, n


def binary_entropy(weights, eps=1e-6):
    w = weights.clamp(eps, 1 - eps)
    return -(w * torch.log(w) + (1 - w) * torch.log(1 - w))


class Word_87_Core(nn.Module, Safe_nn_Module):

    def __init__(self,
                 num_tokens, num_classes,
                 max_len,
                 node_dim,
                 hidden_size, layers,
                 bandwidth=4,
                 num_heads=1,
                 steps_per_token=1,
                 memory_dim=None,
                 pad_token_id=0,
                 cell="gru",
                 solver_iterations=30,
                 device=None,
                 persistence_path=None, first_load_path=None):
        """
        model_87's core, trained by supervised learning: a hybrid RNN that attends, with a bounded bandwidth,
        over the input and all of its own past external outputs.
            context items: the input tokens (fixed, positioned by index) + the external outputs written so far
                           (positioned by the step that wrote them)
            step t:  query from the memory state s_{t-1} and step t
                     -> each head reads the items with weights a: sum a = bandwidth, 0 <= a <= 1 (see bandwidth_weights)
                     -> read, step t, s_{t-1} -> recurrent stack -> output, s_t
                     -> output -> class logits (classifier)
                     -> output -> external output e_t (external_output), written to the context for later steps
        Weights are shared over steps, as an RNN cell; the recurrence never sees the input except through its reads.
        Unlike a transformer, a step reads only a finite amount of context: in eval mode (hard) exactly the top-bandwidth
        items per head, in training mode a relaxation of that (soft) whose binary entropy (focus_entropy) can be
        penalized to pull the weights towards 0 / 1, i.e. to a limited context.
        num_tokens: input vocabulary, pad included; pad positions are not attendable
        max_len: longest input
        steps_per_token r: a word of length L runs S = ceil(r * L) recurrent steps, and its token i is answered at step
                           ceil((i + 1) * S / L) - 1 (spread over the steps, the last token at the last step);
                           see num_steps_for and align_targets
        memory_dim: per-layer recurrent state width (default hidden_size)
        """
        nn.Module.__init__(self)
        Safe_nn_Module.__init__(self, name="word_87_core", device=device, persistence_path=persistence_path)
        self.device = device

        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")
        if bandwidth < 1:
            raise ValueError("bandwidth must be at least 1")
        if steps_per_token < 1:
            raise ValueError("steps_per_token must be at least 1: a word needs a step to answer each token")

        self.num_tokens = num_tokens
        self.num_classes = num_classes
        self.max_len = max_len
        self.steps_per_token = steps_per_token
        self.max_steps = self.num_steps_for(max_len)
        self.node_dim = node_dim
        self.hidden_size = hidden_size
        self.bandwidth = bandwidth
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.pad_token_id = pad_token_id
        self.solver_iterations = solver_iterations
        self.cell = cell
        self.memory_dim = memory_dim if memory_dim is not None else hidden_size
        self.memory_size = len(layers) * self.memory_dim

        self.token_embedding = nn.Embedding(num_tokens, node_dim, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_len, node_dim)
        self.step_embedding = nn.Embedding(self.max_steps, node_dim)
        self.source_embedding = nn.Embedding(2, node_dim)
        self.item_norm = nn.LayerNorm(node_dim)
        # lstm / residual states are unbounded; normalize before they form the query
        self.state_norm = nn.LayerNorm(self.memory_size)

        self.query = nn.Linear(self.memory_size + node_dim, hidden_size)
        self.key = nn.Linear(node_dim, hidden_size)
        self.value = nn.Linear(node_dim, hidden_size)
        self.read_projection = nn.Linear(hidden_size, hidden_size)

        self.recurrent = make_recurrent_stack(
            cell,
            output_dims=hidden_size,
            input_dims=hidden_size + node_dim,
            hidden_dims=self.memory_dim,
            layers=[hidden_size for _ in layers],
        )

        self.external_output = nn.Linear(hidden_size, node_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, num_classes),
        )

        self.reset_parameters()
        self.load(override_persistence_path=first_load_path)
        self.eval()


    def reset_parameters(self):
        for embedding in (self.token_embedding, self.position_embedding, self.step_embedding, self.source_embedding):
            nn.init.normal_(embedding.weight, std=0.02)
        with torch.no_grad():
            self.token_embedding.weight[self.pad_token_id].zero_()
        self.item_norm.reset_parameters()
        self.state_norm.reset_parameters()
        # unit gain keeps the initial scores O(1), so the soft weights start spread rather than saturated
        for layer in (self.query, self.key):
            nn.init.orthogonal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)
        self.value.apply(init_weights)
        self.read_projection.apply(init_weights)
        self.recurrent.reset_parameters()
        self.external_output.apply(init_weights)
        self.classifier.apply(init_weights)
        nn.init.orthogonal_(self.classifier[-1].weight, gain=0.01)


    def _heads(self, x):
        # (batch, items, hidden_size) -> (batch, heads, items, head_dim)
        return x.reshape(*x.shape[:-1], self.num_heads, self.head_dim).transpose(-3, -2)


    def num_steps_for(self, length):
        """recurrent steps of a word of length L: ceil(steps_per_token * L); length an int or an int tensor"""
        # the epsilon keeps float error (1.1 * 10 = 11.000000000000002) from adding a step
        if torch.is_tensor(length):
            return torch.ceil(length * self.steps_per_token - 1e-6).long()
        return math.ceil(length * self.steps_per_token - 1e-6)


    def answer_steps(self, lengths, width):
        """
        the step answering each token: ceil((i + 1) * S / L) - 1 for a word of length L running S steps
        lengths (batch,) int tensor, width: tokens per row -> (batch, width) long; positions past a word's end get -1
        """
        lengths = lengths.long()[:, None]
        steps = self.num_steps_for(lengths)
        i = torch.arange(width, device=lengths.device)[None]
        answer = ((i + 1) * steps + lengths - 1).div(lengths.clamp_min(1), rounding_mode="floor") - 1
        return torch.where(i < lengths, answer, torch.full_like(answer, -1))


    def align_targets(self, inputs, targets, ignore_index=-1):
        """
        Move the per-token targets to the steps answering them (answer_steps); the other steps are ignore_index.
        inputs, targets: (batch, width), each word's tokens first and pad_token_id after
        returns step_targets (batch, num_steps_for(width)) and step_mask (batch, same): the steps inside each word,
                the ones whose reads the focus penalty covers
        """
        lengths = (inputs != self.pad_token_id).sum(dim=-1)
        num_steps = self.num_steps_for(inputs.shape[1])
        answer = self.answer_steps(lengths, inputs.shape[1])
        # tokens past a word's end go to a spare last column, dropped below
        answer = torch.where(answer < 0, torch.full_like(answer, num_steps), answer)
        step_targets = torch.full((inputs.shape[0], num_steps + 1), ignore_index, dtype=torch.long, device=inputs.device)
        step_targets.scatter_(1, answer, targets.long())
        step_mask = torch.arange(num_steps, device=inputs.device)[None] < self.num_steps_for(lengths)[:, None]
        return step_targets[:, :num_steps], step_mask


    def forward(self, inputs, num_steps=None, hard=None):
        """
        inputs: (batch, length) token ids, pad_token_id past each word's end
        num_steps: recurrent steps (default num_steps_for(length)); hard: top-bandwidth reads (default: in eval mode)
        returns
            logits (batch, num_steps, num_classes): the class of every step's external output
            focus_entropy (batch, num_steps): per step, the binary entropy of its weights per unit of bandwidth,
                          averaged over heads; 0 for hard reads (and for steps with no more items than the bandwidth)
            weights (batch, num_steps, heads, length + num_steps): the read weights over [inputs, outputs by step];
                    outputs not yet written at a step have weight 0
        """
        batch_size, length = inputs.shape
        num_steps = self.num_steps_for(length) if num_steps is None else num_steps
        if length > self.max_len:
            raise ValueError(f"input length {length} exceeds max_len {self.max_len}")
        if num_steps > self.max_steps:
            raise ValueError(f"num_steps {num_steps} exceeds max_steps {self.max_steps}")
        hard = not self.training if hard is None else hard
        device = inputs.device

        inputs = inputs.long()
        positions = torch.arange(length, device=device)
        input_items = (
            self.token_embedding(inputs.clamp(0, self.num_tokens - 1))
            + self.position_embedding(positions)
            + self.source_embedding.weight[INPUT_SOURCE]
        )
        input_items = self.item_norm(input_items)
        keys = [self._heads(self.key(input_items))]
        values = [self._heads(self.value(input_items))]
        valid = [inputs != self.pad_token_id]
        step_embeddings = self.step_embedding(torch.arange(num_steps, device=device))

        state = torch.zeros(batch_size, self.memory_size, device=device)
        all_logits, all_entropy, all_weights = [], [], []
        for t in range(num_steps):
            step = step_embeddings[t].expand(batch_size, -1)
            query = self.query(torch.concat([self.state_norm(state), step], dim=-1))
            query = query.reshape(batch_size, self.num_heads, 1, self.head_dim)

            key = torch.concat(keys, dim=2)  # (batch, heads, items, head_dim)
            value = torch.concat(values, dim=2)
            item_valid = torch.concat(valid, dim=1)[:, None].expand(-1, self.num_heads, -1)
            scores = (query @ key.transpose(-1, -2)).squeeze(-2) / self.head_dim ** 0.5  # (batch, heads, items)

            weights, n = bandwidth_weights(scores, item_valid, self.bandwidth, hard=hard, iterations=self.solver_iterations)
            # the read averages the selected items, so its scale does not depend on how many there are
            read = (weights.unsqueeze(-2) @ value.float()).squeeze(-2) / n.clamp_min(1).unsqueeze(-1)
            read = self.read_projection(read.to(value.dtype).reshape(batch_size, self.hidden_size))

            output, state = self.recurrent.step(torch.concat([read, step], dim=-1), state)
            external = self.external_output(output)
            all_logits.append(self.classifier(output))

            if hard:
                all_entropy.append(torch.zeros(batch_size, device=device))
            else:
                entropy = binary_entropy(weights) * item_valid
                all_entropy.append((entropy.sum(dim=-1) / n.clamp_min(1)).mean(dim=-1))
            all_weights.append(F.pad(weights, (0, length + num_steps - weights.shape[-1])))

            output_item = self.item_norm(external + step_embeddings[t] + self.source_embedding.weight[OUTPUT_SOURCE])
            keys.append(self._heads(self.key(output_item[:, None])))
            values.append(self._heads(self.value(output_item[:, None])))
            valid.append(torch.ones(batch_size, 1, dtype=torch.bool, device=device))

        return torch.stack(all_logits, dim=1), torch.stack(all_entropy, dim=1), torch.stack(all_weights, dim=1)


    def loss_from_outputs(self, logits, focus_entropy, targets, step_mask=None, focus_coef=0.0, ignore_index=-1):
        """
        Cross entropy over the graded steps (targets != ignore_index) + focus_coef * the mean focus_entropy over the
        steps in step_mask (default: the graded steps). Pass the steps inside each word as step_mask when only some are
        graded (the identity task grades the last), so every read the model makes is pulled towards a hard selection.
        logits (batch, steps, num_classes), focus_entropy and targets (batch, steps), step_mask (batch, steps) bool
        returns loss and detached on-device totals (no host sync, so they can be summed over batches; see summarize):
            ce (summed over graded steps), graded, correct (graded steps), focus_entropy (summed over step_mask), steps,
            success (words whose graded steps are all correct), words
        """
        targets = targets.long()
        graded = targets != ignore_index
        step_mask = graded if step_mask is None else step_mask
        ce = F.cross_entropy(logits.float().reshape(-1, self.num_classes), targets.reshape(-1),
                             ignore_index=ignore_index, reduction="sum")
        entropy = (focus_entropy.float() * step_mask).sum()
        loss = ce / graded.sum().clamp_min(1) + focus_coef * entropy / step_mask.sum().clamp_min(1)

        with torch.no_grad():
            correct = (logits.argmax(dim=-1) == targets) | ~graded
            totals = {
                "ce": ce.detach(),
                "graded": graded.sum(),
                "correct": (correct & graded).sum(),
                "focus_entropy": entropy.detach(),
                "steps": step_mask.sum(),
                "success": correct.all(dim=-1).sum(),
                "words": torch.tensor(targets.shape[0], device=targets.device),
            }
        return loss, totals


    @staticmethod
    def summarize(totals):
        """totals of loss_from_outputs, possibly summed over batches -> ce, focus_entropy, accuracy, success (floats)"""
        totals = {key: float(value) for key, value in totals.items()}
        return {
            "ce": totals["ce"] / max(totals["graded"], 1),
            "focus_entropy": totals["focus_entropy"] / max(totals["steps"], 1),
            "accuracy": totals["correct"] / max(totals["graded"], 1),
            "success": totals["success"] / max(totals["words"], 1),
        }


    def supervised_loss(self, inputs, targets, focus_coef=0.0, ignore_index=-1, hard=None):
        """
        loss_from_outputs over this core's outputs, targets aligned to their answering steps (align_targets) and
        the focus penalty on every step inside a word.
        inputs, targets: (batch, length), as utilities.word_problem.prepare_data builds them
        returns loss and stats (summarize): ce, focus_entropy, accuracy (graded steps), success (all of a word's graded steps)
        """
        step_targets, step_mask = self.align_targets(inputs, targets, ignore_index)
        logits, focus_entropy, _ = self.forward(inputs, num_steps=step_targets.shape[1], hard=hard)
        loss, totals = self.loss_from_outputs(logits, focus_entropy, step_targets, step_mask, focus_coef, ignore_index)
        return loss, self.summarize(totals)


if __name__ == "__main__":
    torch.manual_seed(0)

    # bandwidth_weights: the constraint, its gradient, and the hard limit
    scores = torch.randn(64, 3, 9).requires_grad_(True)
    valid = torch.rand(64, 3, 9) > 0.3
    weights, n = bandwidth_weights(scores, valid, 4)
    assert torch.allclose(weights.sum(-1), n, atol=1e-4), "weights must sum to min(bandwidth, valid items)"
    assert (weights >= 0).all() and (weights <= 1).all() and (weights[~valid] == 0).all()
    weights.sum(-1).sum().backward()
    assert scores.grad.abs().max() < 1e-4, "the sum is fixed, so it must carry no gradient"
    probe = torch.randn(9)
    def weighted(z):
        return (bandwidth_weights(z[None], torch.ones(1, 9, dtype=torch.bool), 3)[0][0] * probe).sum()
    z = torch.randn(9).requires_grad_(True)
    weighted(z).backward()
    numeric = torch.stack([(weighted(z.detach() + e) - weighted(z.detach() - e)) / 2e-3 for e in torch.eye(9) * 1e-3])
    assert torch.allclose(z.grad, numeric, atol=2e-3), f"implicit gradient mismatch:\n{z.grad}\n{numeric}"
    # distinct ranks spaced 50 apart: the soft weights saturate to the selection
    ranked = torch.rand(64, 3, 9).argsort(dim=-1).float()
    sharp, _ = bandwidth_weights(ranked * 50, valid, 4)
    hard, _ = bandwidth_weights(ranked, valid, 4, hard=True)
    assert torch.allclose(sharp, hard, atol=1e-3), "sharp soft weights must match the hard selection"
    assert torch.equal(hard.sum(-1), n)
    print("bandwidth_weights OK")

    # steps_per_token 1.5: L = 4 runs 6 steps answering at 1, 2, 4, 5; L = 3 runs 5 steps answering at 1, 3, 4
    spread = Word_87_Core(num_tokens=5, num_classes=30, max_len=4, node_dim=8, hidden_size=8, layers=[1], steps_per_token=1.5)
    step_targets, step_mask = spread.align_targets(torch.tensor([[1, 2, 3, 4], [1, 2, 3, 0]]),
                                                   torch.tensor([[10, 11, 12, 13], [20, 21, 22, -1]]))
    assert step_targets.tolist() == [[-1, 10, 11, -1, 12, 13], [-1, 20, -1, 21, 22, -1]], step_targets
    assert step_mask.tolist() == [[True] * 6, [True] * 5 + [False]], step_mask
    assert spread.max_steps == 6 and spread(torch.tensor([[1, 2, 3, 4]]))[0].shape == (1, 6, 30)
    assert spread.num_steps_for(torch.tensor([10])).item() == spread.num_steps_for(10) == 15
    print("steps_per_token OK")

    # the core: shapes, causality of the written outputs, and a short fit of a prefix-sum task
    num_classes, length = 5, 6
    core = Word_87_Core(num_tokens=num_classes + 1, num_classes=num_classes, max_len=length,
                        node_dim=32, hidden_size=64, layers=[1], bandwidth=2, num_heads=2)
    words = torch.randint(0, num_classes, (256, length))
    targets = words.cumsum(dim=1) % num_classes
    lengths = torch.randint(2, length + 1, (256,))
    past = torch.arange(length)[None] >= lengths[:, None]
    inputs = (words + 1).masked_fill(past, 0)
    targets = targets.masked_fill(past, -1)

    core.train()
    logits, focus_entropy, weights = core(inputs)
    assert logits.shape == (256, length, num_classes) and focus_entropy.shape == (256, length)
    assert weights.shape == (256, length, 2, 2 * length)
    assert (weights[..., :length][past[:, None, None].expand_as(weights[..., :length])] == 0).all(), "pads are read"
    for t in range(length):
        assert (weights[:, t, :, length + t:] == 0).all(), "a step reads an output not yet written"
    core.eval()
    _, eval_entropy, eval_weights = core(inputs)
    assert (eval_entropy == 0).all() and ((eval_weights == 0) | (eval_weights == 1)).all()
    assert (eval_weights.sum(-1) <= 2).all()

    optimizer = torch.optim.Adam(core.parameters(), lr=2e-3)
    core.train()
    # the focus penalty is what lets the hard (finite-context) eval match the soft training reads;
    # 0.01 leaves them diffuse (hard accuracy ~0.7), 0.5 commits before the task is learned
    for i in range(1201):
        loss, stats = core.supervised_loss(inputs, targets, focus_coef=0.1)
        optimizer.zero_grad()
        loss.backward()
        # hardening reads switch items in and out abruptly; without clipping the fit can collapse mid-run
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        optimizer.step()
        if i % 300 == 0:
            print(i, {k: round(v, 4) for k, v in stats.items()})
    core.eval()
    with torch.no_grad():
        _, hard_stats = core.supervised_loss(inputs, targets)
    print("hard eval", {k: round(v, 4) for k, v in hard_stats.items()})
    assert stats["accuracy"] > 0.9, "the core failed to fit a small prefix-sum set"
    assert hard_stats["accuracy"] > 0.9, "the focus penalty failed to carry the fit over to hard reads"
    print("Word_87_Core OK")
