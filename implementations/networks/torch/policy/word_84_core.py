import torch
import torch.nn as nn
import numpy as np

from interfaces.network import Actor_Network, Policy_Value_Network
from implementations.networks.torch.components.base import Categorical_With_Mask
from implementations.networks.torch.components.std_lstm import Sample_Type, Straight_Through_Recurrent_Cell
from implementations.networks.torch.components.transformer import InstructionTransformer
from utilities.safe_torch_module import Safe_nn_Module


class Policy_Core(nn.Module, Safe_nn_Module, Actor_Network, Policy_Value_Network):

    def __init__(self,
                 int_action_size, ext_action_size,
                 num_tokens,
                 window_size, max_age,
                 node_dim,
                 hidden_size, layers,
                 memory_dim=None,
                 pad_token_id=0,
                 nhead=4, encoder_layers=2,
                 value_size=1,
                 cell="gru",
                 component_flags=None,
                 device=None,
                 persistence_path=None, first_load_path=None):
        """
        model_84's core for the group word problem: a recurrent agent reading a window of facts from a fact memory.
        Pipeline per step t:
            window facts [token, ext action that led to it] -> token + action embeddings (node_dim)
                + age embedding (facts are positioned by how far behind the latest fact they are)
            -> transformer over the valid facts, conditioned on the memory state the step starts from
               (an extra token; CLS pooled) -> latent
            latent, prev int action (straight-through feedback), prev memory state
                -> Straight_Through_Recurrent_Cell -> int head (IDLE / BACK / FORWARD / DONE), memory state, hidden
            hidden -> ext head, value head
        The encoder runs inside the recurrence, so learning backpropagates through the condition into earlier steps.
        Straight-through read: the context carries, per int flag, the window the previous int action would have shown
        (model_84.execute_and_read). The step reads the taken one; while learning (gradients enabled) it reads all of them
        and mixes their latents by the previous int action's straight-through feedback (one-hot + p - p.detach()):
            latent = sum_a feedback[a] * latent(window_a)   (forward: the taken window's latent)
        so a later loss trains the int head by what each head move would have shown, not only by the label it fed back.
        Training signals (as babyai_rnn_splitmem, model 81):
            ext head: RL; the log-prob is the ext action's, counted only on the int flags that execute it
                      (component_flags[1], model_84.COMPONENT_FLAGS: DONE only)
            int head: backpropagation only, straight-through the sampled one-hot fed into later steps and the window it read
            entropy: int head + the ext head where it is counted, so the learner's ent_coef covers both; no aux loss
        num_tokens: observation vocabulary, pad included; facts' empty slots hold the pad token
        window_size: the fact memory's window; max_age: its capacity (ages are in [0, max_age))
        ext_action_size: env actions; fact action ext_action_size means "no previous action" (an episode's first fact)
        memory_dim: per-layer recurrent state width (default hidden_size)
        component_flags: {1: int flags on which the ext action is used}; None: on every flag
        content: int_action_size candidate windows, in flag order, each [facts (window_size * 2), valid (window_size),
                 ages (window_size)], as model_84.execute_and_read packs them
        """
        nn.Module.__init__(self)
        Safe_nn_Module.__init__(self, name="word_84_core", device=device, persistence_path=persistence_path)
        self.device = device

        self.int_action_size = int_action_size
        self.ext_action_size = ext_action_size
        self.num_tokens = num_tokens
        self.pad_token_id = pad_token_id
        self.window_size = window_size
        self.max_age = max_age
        self.node_dim = node_dim
        self.hidden_size = hidden_size
        # 1 for single-stream PPO (values squeezed to (batch, context))
        self.value_size = value_size

        self.fact_dim = 2
        self.window_content_size = window_size * (self.fact_dim + 2)
        self.content_size = int_action_size * self.window_content_size
        self.cell = cell
        self.memory_dim = memory_dim if memory_dim is not None else hidden_size
        self.memory_size = len(layers) * self.memory_dim
        # action: [int flag, ext, memory stack (not sampled)]
        self.packed_action_size = 2 + self.memory_size
        # context: [reward, prev int flag, memory reset, memory stack, content]
        self.packed_context_size = 3 + self.memory_size + self.content_size

        self.int_pos = 1
        self.memory_reset_pos = 2
        self.memory_pos = 3
        self.content_pos = self.memory_pos + self.memory_size

        # (int_action_size,) bool: on which flags the ext action is used; not saved, so changing it keeps checkpoints loadable
        uses_ext = torch.ones(int_action_size, dtype=torch.bool)
        if component_flags is not None and component_flags.get(1) is not None:
            uses_ext[:] = False
            uses_ext[list(component_flags[1])] = True
        self.register_buffer("uses_ext", uses_ext, persistent=False)

        self.token_embedding = nn.Embedding(num_tokens, node_dim, padding_idx=pad_token_id)
        self.action_embedding = nn.Embedding(ext_action_size + 1, node_dim)  # + "no previous action"
        self.age_embedding = nn.Embedding(max_age, node_dim)
        # lstm / residual states are unbounded; normalize before they condition the encoder
        self.condition_norm = nn.LayerNorm(self.memory_size)
        self.encoder = InstructionTransformer(
            input_dim=node_dim,
            d_model=hidden_size,
            nhead=nhead,
            num_layers=encoder_layers,
            dropout=0.0,
            max_len=window_size,
            use_pe=False,  # positions come from the age embedding, which also tells how far back the window is
            pooling="cls",
            cond_dim=self.memory_size,
        )

        # the int head lives in the cell: its sample feeds back into the recurrence (straight-through)
        self.recurrent_cell = Straight_Through_Recurrent_Cell(
            output_dims=hidden_size,
            input_dims=hidden_size,
            hidden_dims=self.memory_dim,
            layers=[hidden_size for _ in layers],
            heads=[(Sample_Type.CATEGORICAL, int_action_size)],
            cell=cell,
        )

        def make_head(output_dims):
            return nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, output_dims)
            )

        self.head_ext = make_head(ext_action_size)
        self.head_value = make_head(value_size)

        self.reset_parameters()
        self.load(override_persistence_path=first_load_path)
        self.eval()


    def reset_parameters(self):
        self.token_embedding.reset_parameters()
        self.action_embedding.reset_parameters()
        self.age_embedding.reset_parameters()
        self.condition_norm.reset_parameters()
        self.encoder.reset_parameters()
        self.recurrent_cell.reset_parameters()

        def init_actor_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.head_ext.apply(init_actor_weights)
        for head in self.recurrent_cell.heads:
            head.apply(init_actor_weights)

        def init_value_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.head_value.apply(init_value_weights)


    def encode_facts(self, facts):
        # facts: (..., fact_dim) [token, prev ext]; position-free per-fact encoding (..., node_dim)
        token = facts[..., 0].long().clamp(0, self.num_tokens - 1)
        action = facts[..., 1].long().clamp(0, self.ext_action_size)
        return self.token_embedding(token) + self.action_embedding(action)


    def embed_window(self, window):
        # window: (..., window_content_size) -> fact tokens (..., window_size, node_dim), valid (..., window_size) bool
        offset = self.window_size * self.fact_dim
        facts = window[..., :offset].reshape(*window.shape[:-1], self.window_size, self.fact_dim)
        valid = window[..., offset: offset + self.window_size] > 0.5
        ages = window[..., offset + self.window_size:].long().clamp(0, self.max_age - 1)
        return self.encode_facts(facts) + self.age_embedding(ages), valid


    def read_windows(self, fact_tokens, valid, state):
        # fact_tokens (batch, num_windows, window_size, node_dim), valid (batch, num_windows, window_size),
        # state (batch, memory_size) conditions every window -> latents (batch, num_windows, hidden_size)
        condition = self.condition_norm(state)[:, None].expand(-1, fact_tokens.shape[1], -1)
        return self.encoder(fact_tokens.contiguous(), valid.float().contiguous(), cond=condition)


    def compute(self, context, available_flags=None, sample=False):
        # context: (batch, context_size, packed_context_size); available_flags: int-flag valid mask or None
        # sample: also draw the int action at every step; the ext action is sampled from the returned ext logits
        # returns ext logits, int params [(batch, context_size, int_action_size)], memory state, values, int samples
        batch_size, context_size = context.shape[:2]
        prev_internal = context[:, :, self.int_pos: self.int_pos + 1]
        memory_reset = context[:, :, self.memory_reset_pos] > 0.5
        prev_memory_state = context[:, :, self.memory_pos: self.content_pos].float()

        # the per-fact part is position- and state-free, so it is batched over time
        windows = context[:, :, self.content_pos:].reshape(batch_size, context_size, self.int_action_size, self.window_content_size)
        fact_tokens, valid = self.embed_window(windows)  # (batch, context, int_action_size, window_size, ...)
        taken = prev_internal[..., 0].long().clamp(0, self.int_action_size - 1)  # the window each step actually shows
        rows = torch.arange(batch_size, device=context.device)

        def window_latent(t, state, feedback):
            if t == 0 or not torch.is_grad_enabled():
                # no gradient to carry (acting, or the first step whose feedback is a constant): read the taken window only
                return self.read_windows(fact_tokens[rows, t, taken[:, t]][:, None], valid[rows, t, taken[:, t]][:, None], state)[:, 0]
            latents = self.read_windows(fact_tokens[:, t], valid[:, t], state)
            return (feedback[:, :self.int_action_size, None] * latents).sum(dim=1)

        internal_params, memory_state, hidden, internal_samples = self.recurrent_cell(
            context.new_zeros(batch_size, context_size, 0), prev_internal, prev_memory_state, memory_reset,
            masks=[available_flags], sample=sample, input_fn=window_latent
        )

        values = self.head_value(hidden)
        if self.value_size == 1:
            values = values.squeeze(-1)

        return self.head_ext(hidden), internal_params, memory_state, values, internal_samples


    def _split_valid_actions(self, valid_actions):
        if valid_actions is None:
            return None, None
        if isinstance(valid_actions, np.ndarray):
            valid_actions = torch.tensor(valid_actions, dtype=torch.bool)
        valid_actions = valid_actions.to(self.device)
        # valid_actions has shape (batch, context_size, int_action_size + ext_action_size)
        return valid_actions[:, :, :self.int_action_size], valid_actions[:, :, self.int_action_size:]


    def get_action(self, context, valid_actions=None):
        if isinstance(context, np.ndarray):
            context = torch.tensor(context, dtype=torch.float32).to(self.device)

        available_flags, available_actions = self._split_valid_actions(valid_actions)

        with torch.no_grad():
            ext_logits, _, memory_state, _, internal_samples = self.compute(context, available_flags, sample=True)
            ext_action = Categorical_With_Mask(logits=ext_logits, mask=available_actions).sample()

        action = torch.concat([internal_samples, ext_action.unsqueeze(-1).float(), memory_state], dim=-1)
        return action.cpu().numpy().astype(float)


    def get_log_prob_with_value_aux(self, context, selected_action, valid_actions=None):
        # no aux loss: the int head's entropy is part of the entropy
        return (*self._evaluate(context, selected_action, valid_actions), None)


    def get_log_probability_with_value(self, context, selected_action, valid_actions=None):
        return self._evaluate(context, selected_action, valid_actions)


    def _evaluate(self, context, selected_action, valid_actions=None):
        # context: (batch, context_size + 1, packed_context_size); selected_action: (batch, context_size, packed_action_size)
        # returns the ext action's log-prob (batch, context_size), zero on the flags that do not execute it,
        # the entropy (batch, context_size): the int head's + the ext head's where it is counted, and values (batch, context_size + 1).
        # the int head has no log-prob: it is trained by the gradient of these terms (and the value loss)
        # flowing back straight-through the sampled int action that the recurrence feeds into later steps
        if isinstance(context, np.ndarray):
            context = torch.tensor(context, dtype=torch.float32).to(self.device)
        if isinstance(selected_action, np.ndarray):
            selected_action = torch.tensor(selected_action, dtype=torch.float32).to(self.device)

        available_flags, available_actions = self._split_valid_actions(valid_actions)

        ext_logits, internal_params, _, values, _ = self.compute(context, available_flags)

        # values keep all contexts: the last one is the bootstrap value
        probs_ext = Categorical_With_Mask(logits=ext_logits[:, :-1], mask=available_actions)
        internal_entropy = self.recurrent_cell.entropy([p[:, :-1] for p in internal_params], [available_flags])

        uses_ext = self.uses_ext[selected_action[:, :, 0].long()]
        zeros = torch.zeros_like(uses_ext, dtype=ext_logits.dtype)
        log_probs = torch.where(uses_ext, probs_ext.log_prob(selected_action[:, :, 1]), zeros)
        ext_entropy = torch.where(uses_ext, probs_ext.entropy(), zeros)
        # logged separately by the learner (ppo_graph reads last_entropy_parts); the int head is uniform at ln(int_action_size)
        self.last_entropy_parts = {"int_entropy": internal_entropy.detach(), "ext_entropy": ext_entropy.detach()}
        return log_probs, internal_entropy + ext_entropy, values


    def unpack_action(self, packed_action):
        # packed_action (batch, packed_action_size) -> int flag (batch,), ext action (batch, 1)
        return packed_action[:, 0].astype(int), packed_action[:, 1:2].astype(int)


    def unpack_memory(self, packed_action):
        # (batch, memory_size): every recurrent layer's state, bottom layer first
        return packed_action[:, 2:].astype(float)


    def pack_context(self, b_reward=None, b_int=None, b_memory_reset=None, b_memory=None, b_content=None):
        # b_memory_reset: (batch,) bool, True where the recurrence restarts from b_memory (e.g. an episode start with zeros)
        batch_size = next(b.shape[0] for b in (b_reward, b_int, b_memory_reset, b_memory, b_content) if b is not None)
        if b_reward is None:
            b_reward = np.zeros((batch_size,), dtype=float)
        if b_int is None:
            b_int = np.zeros((batch_size,), dtype=int)
        if b_content is None:
            b_content = np.zeros((batch_size, self.content_size), dtype=float)
        if b_memory is None:
            b_memory = np.zeros((batch_size, self.memory_size), dtype=float)
            b_memory_reset = np.ones((batch_size,), dtype=bool)
        if b_memory_reset is None:
            b_memory_reset = np.zeros((batch_size,), dtype=bool)
        return np.concatenate([
            np.reshape(b_reward, (batch_size, 1)),
            np.reshape(b_int, (batch_size, 1)),
            np.reshape(b_memory_reset, (batch_size, 1)),
            np.reshape(b_memory, (batch_size, self.memory_size)),
            np.reshape(b_content, (batch_size, self.content_size)),
        ], axis=-1).astype(float)


if __name__ == "__main__":
    import os
    import tempfile
    from implementations.agents import model_84
    from implementations.memories.fact_memory import NP_Fact_Memory, OP

    torch.manual_seed(0)
    np.random.seed(0)

    B, T, W, N, V, E, F = 4, 16, 3, 16, 7, 2, 4
    DONE = model_84.EXTERNAL_FLAGS[0]
    kwargs = dict(
        int_action_size=F, ext_action_size=E, num_tokens=V,
        window_size=W, max_age=N,
        node_dim=16, hidden_size=32, layers=[1, 1], memory_dim=24,
        component_flags=model_84.COMPONENT_FLAGS,
        device=torch.device("cpu"),
    )
    core = Policy_Core(**kwargs)

    # contents come from a real fact memory so the layout matches model_84's packing
    memory = NP_Fact_Memory(B, capacity=N, window_size=W, fact_dim=2)

    # act one step at a time as model_84 does: the context carries the executed int action and the memory
    contexts, actions = [], []
    last_action = np.zeros((B, core.packed_action_size))
    for t in range(T + 1):
        last_int, last_ext = core.unpack_action(last_action)
        ops = [OP.WRITE if t == 0 else (model_84.INT_FLAG_OPS[int(f)] | (OP.WRITE if f == DONE else OP.IDLE)) for f in last_int]
        fact = np.concatenate([np.random.randint(1, V, (B, 1)), np.where(t == 0, E, last_ext)], axis=-1)
        _, content = model_84.execute_and_read(memory, ops, fact, t - 1, last_int, np.full(B, t == 0))
        context = core.pack_context(
            b_reward=np.zeros(B), b_int=last_int, b_memory_reset=np.full(B, t == 0),
            b_memory=core.unpack_memory(last_action), b_content=content,
        )
        last_action = core.get_action(context[:, None])[:, -1]
        contexts.append(context)
        actions.append(last_action)
    contexts = torch.tensor(np.stack(contexts, axis=1), dtype=torch.float32)
    actions = torch.tensor(np.stack(actions, axis=1), dtype=torch.float32)
    assert memory.count.max() > W, "the test should overflow the window"

    # learning slides through time yet reproduces acting exactly
    ext_logits, internal_params, memory_state, values, _ = core.compute(contexts)
    assert torch.allclose(memory_state, actions[:, :, 2:], atol=1e-5), "unrolled memory differs from the acted memory"
    with torch.no_grad():
        for t in range(T + 1):
            step = core.compute(contexts[:, t:t + 1])
            assert torch.allclose(ext_logits[:, t], step[0][:, 0], atol=1e-5), f"unrolled ext logits differ at step {t}"
            assert torch.allclose(internal_params[0][:, t], step[1][0][:, 0], atol=1e-5), f"unrolled int logits differ at step {t}"
    assert values.shape == (B, T + 1)

    log_probs, entropy, values, aux = core.get_log_prob_with_value_aux(contexts, actions[:, :T])
    assert log_probs.shape == (B, T) and entropy.shape == (B, T) and aux is None
    assert torch.isfinite(log_probs).all() and torch.isfinite(entropy).all()

    # the ext action counts only on DONE; the int action is never in the log-prob (it is not trained by RL),
    # but its entropy always is in the entropy
    forced = actions[:, :T].clone()
    with torch.no_grad():
        int_entropy = core.recurrent_cell.entropy([p[:, :-1] for p in core.compute(contexts)[1]])
        for flag in range(F):
            forced[:, :, 0] = flag
            shifted = forced.clone()
            shifted[:, :, 1] = (shifted[:, :, 1] + 1) % E
            a = core.get_log_probability_with_value(contexts, forced)
            b = core.get_log_probability_with_value(contexts, shifted)
            if flag == DONE:
                assert not torch.equal(a[0], b[0]) and (a[1] > int_entropy + 1e-6).all(), "DONE counts the ext action"
            else:
                assert (a[0] == 0).all() and torch.allclose(a[1], int_entropy, atol=1e-6), f"flag {flag} must not count the ext action"

    # a later step's loss trains the int head straight-through, and the encoder through the latent and the condition
    forced[:, :, 0] = DONE
    core.zero_grad()
    core.get_log_probability_with_value(contexts, forced)[0][:, -1].sum().backward()
    for module in [core.head_ext, core.encoder, core.condition_norm, core.token_embedding, core.age_embedding] + list(core.recurrent_cell.heads):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()), f"{module.__class__.__name__} gets no gradient"

    # straight-through read: the windows of the moves not taken change no forward value, only the int head's gradient
    def window_slot(flag):
        return slice(core.content_pos + flag * core.window_content_size, core.content_pos + (flag + 1) * core.window_content_size)

    taken = contexts[:, :, core.int_pos].long()
    other = contexts.clone()
    for flag in range(F):
        not_taken = (taken != flag)[..., None] & ~(contexts[:, :, core.memory_reset_pos:core.memory_reset_pos + 1] > 0.5)
        slot = other[:, :, window_slot(flag)]
        tokens = slot[..., :W * 2:2]
        slot[..., :W * 2:2] = torch.where(not_taken, (tokens % (V - 1)) + 1, tokens)
        other[:, :, window_slot(flag)] = slot
    assert not torch.equal(other, contexts), "the test should change some candidate window"

    def int_head_grad(contexts):
        core.zero_grad()
        log_probs, _, values = core.get_log_probability_with_value(contexts, forced)
        (log_probs[:, -1].sum() + values[:, -1].sum()).backward()
        return torch.cat([p.grad.flatten() for p in core.recurrent_cell.heads[0].parameters()])

    with torch.no_grad():
        for a, b in zip(core.compute(contexts)[:4], core.compute(other)[:4]):
            a, b = (a[0], b[0]) if isinstance(a, list) else (a, b)
            assert torch.equal(a, b), "a window not taken must not change any forward value"
    with_grad = [core.compute(c)[3] for c in (contexts, other)]
    assert torch.allclose(with_grad[0], with_grad[1], atol=0), "the mixed read must keep the taken window's value"
    assert not torch.allclose(int_head_grad(contexts), int_head_grad(other)), "the int head must be trained by what the other moves would have shown"

    with torch.no_grad():
        probe = contexts[:, -1]
        window = probe[:, window_slot(0)].reshape(B, 1, -1)
        fact_tokens, valid = core.embed_window(window)
        state = probe[:, core.memory_pos: core.content_pos]
        latent = core.read_windows(fact_tokens, valid, state)

        # the window read is conditioned on the memory state
        assert not torch.allclose(core.read_windows(fact_tokens, valid, state + torch.randn_like(state)), latent, atol=1e-6), "the state does not condition the read"

        # every valid window slot reaches the latent, empty slots do not
        for slot in range(W):
            perturbed = window.clone()
            perturbed[0, 0, slot * 2] = (perturbed[0, 0, slot * 2] % (V - 1)) + 1
            tokens, _ = core.embed_window(perturbed)
            changed = not torch.allclose(core.read_windows(tokens, valid, state)[0], latent[0], atol=1e-6)
            assert changed == bool(valid[0, 0, slot]), f"slot {slot}: valid={bool(valid[0, 0, slot])} but changed={changed}"

    # checkpoints are saved and reloaded under this core's own name
    with tempfile.TemporaryDirectory() as path:
        core.persistence_path = path
        core.save()
        assert all(f.startswith("word_84_core") for f in os.listdir(path))
        reloaded = Policy_Core(persistence_path=path, **kwargs)
        assert all(torch.equal(a, b) for a, b in zip(core.state_dict().values(), reloaded.state_dict().values()))

    print("All tests passed!")
