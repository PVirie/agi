import torch
import torch.nn as nn
import numpy as np

from implementations.networks.torch.components.transformer import InstructionTransformer
from implementations.networks.torch.policy.babyai_rnn_splitmem import Policy_Core as Splitmem_Policy_Core


class Policy_Core(Splitmem_Policy_Core):

    def __init__(self,
                 int_action_size, ext_action_size,
                 node_dim,
                 internal_state_size,
                 num_tokens,
                 hidden_size, layers,
                 memory_dim=None,
                 pad_token_id=0,
                 nhead=4, encoder_layers=2,
                 value_size=1,
                 cell="gru",
                 reinmax=False,
                 device=None,
                 persistence_path=None, first_load_path=None):
        """
        babyai_rnn_splitmem for the group word problem (utilities/word_problem): the same recurrence, heads, split memory
        and context/action layout, with the BabyAI encoder (instruction transformer, FiLM CNN, cross-modal fusion)
        replaced by a single transformer over the observed token and the graph nodes.
        Pipeline per step:
            observed token -> embedding (node_dim) --+
            graph context (head + edge nodes) -------+-> transformer (PE tells the slots apart, CLS pooled) -> latent
            latent (+ prev ext action), prev memory state, prev internal output
                -> Straight_Through_Recurrent_Cell -> internal output (int flag, edge_1, edge_2), memory state, hidden
            hidden -> ext head, value head
            memory state -> first node_dim entries of the top layer -> graph write value
        Training signals are babyai_rnn_splitmem's (ext head by RL, internal heads straight-through + entropy aux loss).
        num_tokens: observation vocabulary, pad included (Word_Problem_Environment.num_tokens)
        nhead, encoder_layers: the encoder transformer's (no dropout)
        content: [graph nodes (internal_state_size * node_dim), token (1)]
        """
        # read by _build_encoder, which the parent constructor calls
        self.encoder_nhead = nhead
        self.encoder_layers = encoder_layers
        # the parent's observation collapses to the token: no goal or inventory, a 1x1x1 "grid"
        super().__init__(
            int_action_size=int_action_size, ext_action_size=ext_action_size,
            node_dim=node_dim,
            internal_state_size=internal_state_size,
            goal_size=0, inventory_size=0,
            width=1, height=1, channel=1,
            dict_size=num_tokens, embedding_dim=node_dim, pad_token_id=pad_token_id,
            hidden_size=hidden_size, layers=layers,
            memory_dim=memory_dim,
            value_size=value_size,
            cell=cell,
            reinmax=reinmax,
            device=device,
            persistence_path=None,  # loaded below, under this core's own checkpoint name
        )
        self.name = "word_81_core"
        self.saved_modules = {self.name: self}
        self.persistence_path = persistence_path
        self.load(override_persistence_path=first_load_path)
        self.eval()


    def _build_encoder(self, cnn_channels, cnn_blocks, fusion_queries, fusion_layers):
        # the parent's CNN and fusion arguments are unused
        self.obs_embedding = nn.Embedding(self.dict_size, self.node_dim, padding_idx=self.pad_token_id)
        self.encoder = InstructionTransformer(
            input_dim=self.node_dim,
            d_model=self.hidden_size,
            nhead=self.encoder_nhead,
            num_layers=self.encoder_layers,
            dropout=0.0,
            max_len=1 + self.internal_state_size,
            use_pe=True,
            pooling="cls",
        )


    def _reset_encoder_parameters(self):
        self.obs_embedding.reset_parameters()
        self.encoder.reset_parameters()


    def encode(self, internal_state, goal, inv, obs):
        # internal_state: (batch, context_size, internal_state_size * node_dim); goal, inv: empty; obs: (batch, context_size, 1) token
        # returns the latent (batch, context_size, hidden_size)
        batch_size, context_size = internal_state.shape[:2]
        graph_nodes = internal_state.reshape(batch_size, context_size, self.internal_state_size, self.node_dim)
        token = self.obs_embedding(obs[..., 0].long()).unsqueeze(2)  # (batch_size, context_size, 1, node_dim)
        tokens = torch.concat([token, graph_nodes], dim=2)  # (batch_size, context_size, 1 + internal_state_size, node_dim)
        return self.encoder(tokens, tokens.new_ones(batch_size, context_size, 1 + self.internal_state_size))


if __name__ == "__main__":
    import os
    import tempfile

    torch.manual_seed(0)
    np.random.seed(0)

    C, B, T, D, V = 3, 4, 5, 12, 61
    kwargs = dict(
        int_action_size=6, ext_action_size=V,
        node_dim=D, internal_state_size=1 + C,
        num_tokens=V,
        hidden_size=32, layers=[1, 1], memory_dim=48,
        device=torch.device("cpu"),
    )
    core = Policy_Core(**kwargs)
    assert core.content_size == (1 + C) * D + 1
    assert not hasattr(core, "conv_layers") and not hasattr(core, "fusion") and not hasattr(core, "goal_feature_extraction")

    def random_content():
        return np.concatenate([
            np.random.uniform(-1, 1, (B, (1 + C) * D)),
            np.random.randint(1, V, (B, 1)),
        ], axis=-1)

    def encode_context(context):
        return core.encode(
            context[:, :, core.internal_state_pos: core.goal_pos], context[:, :, core.goal_pos: core.inv_pos],
            context[:, :, core.inv_pos: core.obs_pos], context[:, :, core.obs_pos:]
        )

    # every graph slot and the token reach the latent
    with torch.no_grad():
        probe = torch.tensor(core.pack_context(b_content=random_content()), dtype=torch.float32)[:, None]
        for slot in range(1 + C):
            perturbed = probe.clone()
            perturbed[:, :, core.internal_state_pos + slot * D] += 1.0
            assert not torch.allclose(encode_context(probe), encode_context(perturbed), atol=1e-6), f"graph slot {slot} does not reach the latent"
        perturbed = probe.clone()
        perturbed[:, :, core.obs_pos] = (perturbed[:, :, core.obs_pos] % (V - 1)) + 1
        assert not torch.allclose(encode_context(probe), encode_context(perturbed), atol=1e-6), "the token does not reach the latent"

    # act one step at a time as model_81 does, then check the unrolled recurrence reproduces it
    valid = np.random.rand(B, T + 1, 6 + V) > 0.3
    valid[:, :, 0] = True
    valid[:, :, 6] = True
    contexts, actions = [], []
    last_action = np.zeros((B, core.packed_action_size))
    for t in range(T + 1):
        last_int, last_ext, last_position, last_write = core.unpack_action(last_action)
        context = core.pack_context(
            b_reward=np.zeros(B), b_int=last_int, b_ext=last_ext, b_position=last_position, b_write=last_write,
            b_memory_reset=np.full(B, t == 0), b_memory=core.unpack_memory(last_action), b_content=random_content(),
        )
        last_action = core.get_action(context[:, None], valid[:, t:t + 1])[:, -1]
        contexts.append(context)
        actions.append(last_action)
    contexts = torch.tensor(np.stack(contexts, axis=1), dtype=torch.float32)
    actions = torch.tensor(np.stack(actions, axis=1), dtype=torch.float32)
    valid = torch.tensor(valid)

    flags = core._split_valid_actions(valid[:, :T])[0]
    _, _, memory_state, values, _ = core.compute(contexts, flags)
    assert torch.allclose(memory_state, actions[:, :, 4:], atol=1e-5), "unrolled memory differs from the acted memory"
    assert values.shape == (B, T + 1)

    log_probs, entropy, values, aux = core.get_log_prob_with_value_aux(contexts, actions[:, :T], valid[:, :T])
    assert log_probs.shape == (B, T) and torch.isfinite(log_probs).all() and (aux < 0).all()

    # a later step's loss trains the embedding, the encoder and the internal heads
    core.zero_grad()
    core.get_log_probability_with_value(contexts, actions[:, :T], valid[:, :T])[0][:, 1].sum().backward()
    for module in [core.obs_embedding, core.encoder] + list(core.recurrent_cell.heads):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()), f"{module.__class__.__name__} gets no gradient"

    # checkpoints are saved and reloaded under this core's own name
    with tempfile.TemporaryDirectory() as path:
        core.persistence_path = path
        core.save()
        assert all(f.startswith("word_81_core") for f in os.listdir(path))
        reloaded = Policy_Core(persistence_path=path, **kwargs)
        assert all(torch.equal(a, b) for a, b in zip(core.state_dict().values(), reloaded.state_dict().values()))


    print("All tests passed!")
