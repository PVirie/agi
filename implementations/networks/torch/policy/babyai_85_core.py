import torch
import torch.nn as nn
import numpy as np

from implementations.networks.torch.components.base import Categorical_With_Mask
from implementations.networks.torch.components.std_lstm import Sample_Type, Straight_Through_Recurrent_Cell
from implementations.networks.torch.policy.babyai_rnn_splitmem import Policy_Core as Splitmem_Policy_Core
from utilities.safe_torch_module import Safe_nn_Module


class Policy_Core(Splitmem_Policy_Core):

    def __init__(self, 
                 int_action_size, ext_action_size,
                 node_dim,
                 internal_state_size,
                 goal_size,
                 inventory_size,
                 width, height, channel,
                 dict_size, embedding_dim, pad_token_id,
                 hidden_size, layers, 
                 memory_dim=None,
                 cnn_channels=128, cnn_blocks=2,
                 value_size=1,
                 cell="lstm",
                 reinmax=False,
                 fusion_queries=4, fusion_layers=1,
                 device=None, 
                 persistence_path=None, first_load_path=None):
        """
        babyai_rnn_splitmem with the ext and internal actions treated symmetrically: every action is a head of the
        straight-through recurrent cell, and every one is also trained by RL.
        Pipeline per step:
            graph context, instruction, inventory, obs -> encoder (as babyai_rnn_splitmem) -> latent
            latent, prev memory state, prev outputs (ext, int flag, edge_1, edge_2)
                -> Straight_Through_Recurrent_Cell -> outputs (ext, int flag, edge_1, edge_2), memory state, hidden
            hidden -> value head
            memory state -> first node_dim entries of the top layer -> graph write value (split memory, not sampled)
        Training signals:
            all heads: RL on the joint log-prob of the taken outputs (ext + int flag + edge_1 + edge_2), and
                backpropagation straight-through each taken output fed into later steps
            entropy: all heads, under the learner's single ent_coef; there is no aux loss
            write value: a slice of the recurrent state, trained by backpropagation through time
        The context and action layouts are babyai_rnn_splitmem's, so the same agents (e.g. model_81) drive it.
        logged: int_entropy, ext_entropy, int_choice_entropy (see babyai_rnn_splitmem)
        """
        memory_dim = memory_dim if memory_dim is not None else hidden_size
        if node_dim > memory_dim:
            raise ValueError(f"node_dim ({node_dim}) must not exceed memory_dim ({memory_dim}): the write value is a slice of the recurrent state")
        nn.Module.__init__(self)
        Safe_nn_Module.__init__(self, name="babyai_85_core", device=device, persistence_path=persistence_path)
        self.device = device

        self.int_action_size = int_action_size
        self.ext_action_size = ext_action_size
        self.internal_state_size = internal_state_size
        self.edge_size = internal_state_size - 1
        self.goal_size = goal_size
        self.inventory_size = inventory_size
        self.width = width
        self.height = height
        self.channel = channel
        self.dict_size = dict_size
        self.embedding_dim = embedding_dim
        self.node_dim = node_dim
        self.pad_token_id = pad_token_id
        self.hidden_size = hidden_size
        self.value_size = value_size
        self.position_size = 2
        self.content_size = internal_state_size * node_dim + goal_size + inventory_size + width * height * channel
        self.cell = cell
        self.memory_dim = memory_dim
        self.memory_size = len(layers) * self.memory_dim
        self.internal_output_size = 1 + self.position_size
        # action: [ext, int flag, edge_1, edge_2, memory stack]; context: [reward, ext, int flag, edge_1, edge_2, memory reset, memory stack, content]
        # [ext, int flag, edge_1, edge_2] are contiguous in both, in the recurrent cell's head order
        self.packed_action_size = 1 + self.internal_output_size + self.memory_size
        self.packed_context_size = 1 + 1 + self.internal_output_size + 1 + self.memory_size + self.content_size

        self.ext_pos = 1
        self.internal_pos = self.ext_pos + 1
        self.position_pos = self.internal_pos + 1
        self.memory_reset_pos = self.position_pos + self.position_size
        self.memory_pos = self.memory_reset_pos + 1
        self.internal_state_pos = self.memory_pos + self.memory_size
        self.goal_pos = self.internal_state_pos + self.internal_state_size * node_dim
        self.inv_pos = self.goal_pos + goal_size
        self.obs_pos = self.inv_pos + inventory_size

        self._build_encoder(cnn_channels, cnn_blocks, fusion_queries, fusion_layers)

        self.recurrent_cell = Straight_Through_Recurrent_Cell(
            output_dims=hidden_size,
            input_dims=hidden_size,
            hidden_dims=self.memory_dim,
            layers=[hidden_size for _ in layers],
            heads=[
                (Sample_Type.CATEGORICAL, ext_action_size),
                (Sample_Type.CATEGORICAL, int_action_size),
                (Sample_Type.CATEGORICAL, self.edge_size),
                (Sample_Type.CATEGORICAL, self.edge_size),
            ],
            cell=cell,
            reinmax=reinmax,
        )

        self.head_value = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, value_size)
        )

        self.reset_parameters()
        self.load(override_persistence_path=first_load_path)
        self.eval()


    def reset_parameters(self):
        self._reset_encoder_parameters()
        self.recurrent_cell.reset_parameters()

        def init_actor_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        for head in self.recurrent_cell.heads:
            head.apply(init_actor_weights)

        def init_value_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.head_value.apply(init_value_weights)


    def _masks(self, valid_actions):
        available_flags, available_actions = self._split_valid_actions(valid_actions)
        return [available_actions, available_flags, None, None]


    def compute(self, context, masks=None, sample=False):
        # context (batch, context_size, packed_context_size); masks: per-head valid masks [ext, int flag, edge_1, edge_2] or None
        # returns params list (4) of (batch, context_size, size), memory state, values, samples (batch, context_size, 4) or None
        prev_outputs = context[:, :, self.ext_pos: self.memory_reset_pos]  # [ext, int flag, edge_1, edge_2]
        memory_reset = context[:, :, self.memory_reset_pos] > 0.5
        prev_memory_state = context[:, :, self.memory_pos: self.internal_state_pos]
        internal_state = context[:, :, self.internal_state_pos: self.goal_pos]
        goal = context[:, :, self.goal_pos: self.inv_pos]
        inv = context[:, :, self.inv_pos: self.obs_pos]
        obs = context[:, :, self.obs_pos:]

        latent = self.encode(internal_state, goal, inv, obs)

        params, memory_state, hidden, samples = self.recurrent_cell(
            latent, prev_outputs, prev_memory_state, memory_reset, masks=masks, sample=sample
        )

        values = self.head_value(hidden)
        if self.value_size == 1:
            values = values.squeeze(-1)

        return params, memory_state, values, samples


    def get_action(self, context, valid_actions=None):
        if isinstance(context, np.ndarray):
            context = torch.tensor(context, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            _, memory_state, _, samples = self.compute(context, self._masks(valid_actions), sample=True)

        action = torch.concat([samples, memory_state], dim=-1)
        return action.cpu().numpy().astype(float)


    def _evaluate(self, context, selected_action, valid_actions=None):
        # context (batch, context_size + 1, packed_context_size); selected_action (batch, context_size, packed_action_size)
        # returns the joint log-prob of the taken [ext, int flag, edge_1, edge_2] (batch, context_size),
        # the summed entropy of all heads (batch, context_size), and values (batch, context_size + 1)
        if isinstance(context, np.ndarray):
            context = torch.tensor(context, dtype=torch.float32).to(self.device)
        if isinstance(selected_action, np.ndarray):
            selected_action = torch.tensor(selected_action, dtype=torch.float32).to(self.device)

        masks = self._masks(valid_actions)
        params, _, values, _ = self.compute(context, masks)

        # drop the last context: it is the observation after the last action (values keep it for bootstrapping)
        log_prob = 0
        entropies = []
        for h, (p, m) in enumerate(zip(params, masks)):
            d = Categorical_With_Mask(logits=p[:, :-1, :], mask=m)
            log_prob = log_prob + d.log_prob(selected_action[:, :, h].long())
            entropies.append(d.entropy())
        ext_entropy = entropies[0]
        internal_entropy = sum(entropies[1:])

        with torch.no_grad():
            taken = selected_action[:, :, 1].long().clamp(0, self.int_action_size - 1)
            frequency = nn.functional.one_hot(taken, num_classes=self.int_action_size).float().mean(dim=(0, 1))
            choice_entropy = -(frequency * torch.log(frequency.clamp_min(1e-12))).sum()
        self.last_entropy_parts = {
            "int_entropy": internal_entropy.detach(),
            "ext_entropy": ext_entropy.detach(),
            "int_choice_entropy": choice_entropy.expand_as(ext_entropy),
        }
        return log_prob, ext_entropy + internal_entropy, values


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)

    C, B, T, D = 3, 4, 5, 12
    core = Policy_Core(
        int_action_size=6, ext_action_size=8,
        node_dim=D, internal_state_size=1 + C,
        goal_size=5, inventory_size=3,
        width=7, height=7, channel=3,
        dict_size=32, embedding_dim=8, pad_token_id=0,
        hidden_size=32, layers=[1, 1], memory_dim=48,
        cnn_channels=16, cnn_blocks=1,
        cell="gru",
        device=torch.device("cpu"),
    )

    def random_content():
        return np.concatenate([
            np.random.uniform(-1, 1, (B, (1 + C) * D)),
            np.random.randint(0, 32, (B, 5 + 3)),
            np.random.randint(0, 10, (B, 7 * 7 * 3)),
        ], axis=-1)

    valid = np.random.rand(B, T + 1, 6 + 8) > 0.3
    valid[:, :, 0] = True
    valid[:, :, 6] = True

    # act one step at a time as model_81 does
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
    assert (valid[..., :6].gather(-1, actions[..., 1:2].long()).all() and valid[..., 6:].gather(-1, actions[..., 0:1].long()).all()), "sampled actions must be valid"

    # learning slides through time with straight-through feedback, yet reproduces acting exactly
    masks = core._masks(valid[:, :T])
    params, memory_state, values, _ = core.compute(contexts, masks)
    assert len(params) == 4 and values.shape == (B, T + 1)
    assert torch.allclose(memory_state, actions[:, :, 4:], atol=1e-5), "unrolled memory differs from the acted memory"
    with torch.no_grad():
        for t in range(T + 1):
            step_params = core.compute(contexts[:, t:t + 1])[0]
            for head, step_head in zip(params, step_params):
                assert torch.allclose(head[:, t], step_head[:, 0], atol=1e-5), f"unrolled logits differ from acting at step {t}"

    # the log-prob is the joint of all four heads, the entropy their sum; there is no aux loss
    log_probs, entropy, values, aux = core.get_log_prob_with_value_aux(contexts, actions[:, :T], valid[:, :T])
    assert log_probs.shape == (B, T) and entropy.shape == (B, T) and aux is None
    assert torch.isfinite(log_probs).all(), "acted actions must have finite log-probs"
    with torch.no_grad():
        expected_log_prob = sum(
            Categorical_With_Mask(logits=p[:, :-1], mask=m).log_prob(actions[:, :T, h].long())
            for h, (p, m) in enumerate(zip(params, masks))
        )
        assert torch.allclose(log_probs, expected_log_prob, atol=1e-5), "log-prob must be ext + internal"
        ext_only = Categorical_With_Mask(logits=params[0][:, :-1], mask=masks[0]).log_prob(actions[:, :T, 0].long())
        assert not torch.allclose(log_probs, ext_only), "internal heads must contribute to the log-prob"
        parts = core.last_entropy_parts
        assert torch.allclose(entropy, parts["ext_entropy"] + parts["int_entropy"], atol=1e-5)
    assert torch.equal(core.get_log_probability_with_value(contexts, actions[:, :T], valid[:, :T])[0], log_probs)

    # every head gets an RL gradient from its own log-prob
    core.zero_grad()
    core.get_log_probability_with_value(contexts, actions[:, :T], valid[:, :T])[0][:, 0].sum().backward()
    assert all(sum(p.grad.abs().sum() for p in head.parameters()) > 0 for head in core.recurrent_cell.heads), \
        "every head must be trained by its own log-prob"

    # the value at step 2 depends on the heads (ext included) only straight-through the outputs fed back from earlier steps
    def value_head_grads(contexts):
        core.zero_grad()
        core.get_log_probability_with_value(contexts, actions[:, :T], valid[:, :T])[2][:, 2].sum().backward()
        return [sum(p.grad.abs().sum() for p in head.parameters()) for head in core.recurrent_cell.heads]

    assert all(g > 0 for g in value_head_grads(contexts)), "ext and internal heads must be fed back straight-through"
    restarted = contexts.clone()
    restarted[:, 2, core.memory_reset_pos] = 1.0
    assert all(g == 0 for g in value_head_grads(restarted)), "a restart must cut the feedback gradient path"

    print("All tests passed!")
