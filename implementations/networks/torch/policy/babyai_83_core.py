import torch
import torch.nn as nn
import numpy as np

from implementations.networks.torch.components.base import Categorical_With_Mask
from implementations.networks.torch.components.std_lstm import Sliding_Recurrent_Cell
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
                 fusion_queries=4, fusion_layers=1,
                 component_flags=None,
                 device=None, 
                 persistence_path=None, first_load_path=None):
        """
        babyai_rnn_splitmem (model 81's core) without the straight-through recurrence: the internal action
        (int flag, edge_1, edge_2) is output by external heads, like the ext action, and trained by RL.
        Same context and action layout as babyai_rnn_splitmem, so it drops into model_81 and ppo_graph.
        Pipeline per step:
            graph context, instruction, inventory, obs -> encode (see babyai_rnn_splitmem) -> latent
            latent, prev ext action, prev internal action (int flag, edge_1, edge_2; plain one-hot inputs, no gradient),
            prev memory state -> Sliding_Recurrent_Cell -> memory state, hidden
            hidden -> ext head, int head, edge heads, value head
            memory state -> first node_dim entries of the top layer -> graph write value (split memory, not sampled)
        Training signals:
            log-prob and entropy: the joint action's, ext + int flag + the edges used on the taken flag, so the (single stream)
            return and the learner's ent_coef train both the ext and the internal actions; there is no aux loss.
            write value: a slice of the recurrent state, trained by backpropagation through time
        memory_dim: per-layer recurrent state width (default hidden_size); must be at least node_dim, since the write
                    value is cut from the top layer's state
        component_flags: {2: edge_1 flags, 3: edge_2 flags} as make_component_flags; the int flags on which each edge is
                         used, others neither count in the log-prob nor the entropy. None: every edge is used on every flag.
                         Other keys (e.g. 4, the write value, which is not sampled here) are ignored.
        """
        memory_dim = memory_dim if memory_dim is not None else hidden_size
        if node_dim > memory_dim:
            raise ValueError(f"node_dim ({node_dim}) must not exceed memory_dim ({memory_dim}): the write value is a slice of the recurrent state")
        nn.Module.__init__(self)
        Safe_nn_Module.__init__(self, name="babyai_83_core", device=device, persistence_path=persistence_path)
        self.device = device

        self.int_action_size = int_action_size  # num classes for flag
        self.ext_action_size = ext_action_size
        self.internal_state_size = internal_state_size
        self.edge_size = internal_state_size - 1  # edge heads pick one of the head node's edge slots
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
        # 1 for single-stream PPO (values squeezed to (batch, context)); 2 for ppo_graph_dual [extrinsic, intrinsic]
        self.value_size = value_size

        self.position_size = 2
        self.content_size = internal_state_size * node_dim + goal_size + inventory_size + width * height * channel
        self.cell = cell
        self.memory_dim = memory_dim
        self.memory_size = len(layers) * self.memory_dim
        # same layout as babyai_rnn_splitmem:
        # action: [ext, int flag, edge_1, edge_2, memory stack (not sampled)]
        # context: [reward, ext, int flag, edge_1, edge_2, memory reset, memory stack, content]
        self.internal_output_size = 1 + self.position_size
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

        # (int_action_size,) bool: on which flags each edge is used; not saved, so changing them keeps checkpoints loadable
        def uses(flags):
            mask = torch.ones(int_action_size, dtype=torch.bool)
            if flags is not None:
                mask[:] = False
                mask[list(flags)] = True
            return mask
        component_flags = component_flags if component_flags is not None else {}
        self.register_buffer("uses_edge_1", uses(component_flags.get(2)), persistent=False)
        self.register_buffer("uses_edge_2", uses(component_flags.get(3)), persistent=False)

        self._build_encoder(cnn_channels, cnn_blocks, fusion_queries, fusion_layers)

        # the previous actions are plain inputs: their effects go through the environment and the graph memory
        self.recurrence = Sliding_Recurrent_Cell(
            output_dims=hidden_size,
            input_dims=hidden_size + ext_action_size + int_action_size + 2 * self.edge_size,
            hidden_dims=self.memory_dim,
            layers=[hidden_size for _ in layers],
            cell=cell,
        )

        def make_head(output_dims):
            return nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, output_dims)
            )

        self.head_ext = make_head(ext_action_size)
        self.head_int = make_head(int_action_size)
        self.head_edge_1 = make_head(self.edge_size)
        self.head_edge_2 = make_head(self.edge_size)
        self.head_value = make_head(value_size)

        self.reset_parameters()
        self.load(override_persistence_path=first_load_path)
        self.eval()


    def reset_parameters(self):
        self._reset_encoder_parameters()
        self.recurrence.reset_parameters()

        def init_actor_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        for head in (self.head_ext, self.head_int, self.head_edge_1, self.head_edge_2):
            head.apply(init_actor_weights)

        def init_value_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.head_value.apply(init_value_weights)


    def compute(self, context):
        # context has shape (batch, context_size, self.packed_context_size)
        # returns ext, int, edge_1, edge_2 logits (batch, context_size, size), values (batch, context_size[, value_size])
        # and the memory state (batch, context_size, memory_size)
        prev_ext = context[:, :, self.ext_pos].long()  # (batch_size, context_size)
        prev_flag = context[:, :, self.internal_pos].long()  # (batch_size, context_size)
        prev_position = context[:, :, self.position_pos: self.memory_reset_pos].long().clamp(0, self.edge_size - 1)  # (batch_size, context_size, 2)
        memory_reset = context[:, :, self.memory_reset_pos] > 0.5  # (batch_size, context_size)
        prev_memory_state = context[:, :, self.memory_pos: self.internal_state_pos].float()  # (batch_size, context_size, memory_size)
        internal_state = context[:, :, self.internal_state_pos: self.goal_pos]
        goal = context[:, :, self.goal_pos: self.inv_pos]
        inv = context[:, :, self.inv_pos: self.obs_pos]
        obs = context[:, :, self.obs_pos:]

        latent = self.encode(internal_state, goal, inv, obs)  # (batch_size, context_size, hidden_size)

        one_hot = nn.functional.one_hot
        recurrent_input = torch.concat([
            latent,
            one_hot(prev_ext, num_classes=self.ext_action_size).float(),
            one_hot(prev_flag, num_classes=self.int_action_size).float(),
            one_hot(prev_position[..., 0], num_classes=self.edge_size).float(),
            one_hot(prev_position[..., 1], num_classes=self.edge_size).float(),
        ], dim=-1)
        # the write value needs no input: it is part of prev_memory_state
        memory_state, hidden = self.recurrence(recurrent_input, prev_memory_state, memory_reset)  # (batch_size, context_size, memory_size), (batch_size, context_size, hidden_size)

        values = self.head_value(hidden)  # (batch_size, context_size, value_size)
        if self.value_size == 1:
            values = values.squeeze(-1)  # (batch_size, context_size)

        return (
            self.head_ext(hidden), self.head_int(hidden), self.head_edge_1(hidden), self.head_edge_2(hidden),
            values, memory_state
        )


    def get_action(self, context, valid_actions=None):

        if isinstance(context, np.ndarray):
            # float: node values are continuous and would be truncated by a long cast
            context = torch.tensor(context, dtype=torch.float32).to(self.device)

        available_flags, available_actions = self._split_valid_actions(valid_actions)

        with torch.no_grad():
            ext_logits, int_logits, edge_1_logits, edge_2_logits, _, memory_state = self.compute(context)
            ext_action = Categorical_With_Mask(logits=ext_logits, mask=available_actions).sample()
            int_action = Categorical_With_Mask(logits=int_logits, mask=available_flags).sample()
            edge_1 = Categorical_With_Mask(logits=edge_1_logits).sample()
            edge_2 = Categorical_With_Mask(logits=edge_2_logits).sample()

        action = torch.concat([
            ext_action.unsqueeze(-1).float(),
            int_action.unsqueeze(-1).float(),
            edge_1.unsqueeze(-1).float(),
            edge_2.unsqueeze(-1).float(),
            memory_state,
        ], dim=-1)
        return action.cpu().numpy().astype(float)


    def get_log_prob_with_value_aux(self, context, selected_action, valid_actions=None):
        # no aux loss: every head is trained by RL
        return (*self.get_log_probability_with_value(context, selected_action, valid_actions), None)


    def get_log_probability_with_value(self, context, selected_action, valid_actions=None):
        # context: (batch, context_size + 1, packed_context_size); selected_action: (batch, context_size, packed_action_size)
        # returns the joint (ext + internal) action's log-prob and entropy (batch, context_size), and values (batch, context_size + 1)

        if isinstance(context, np.ndarray):
            context = torch.tensor(context, dtype=torch.float32).to(self.device)
        if isinstance(selected_action, np.ndarray):
            selected_action = torch.tensor(selected_action, dtype=torch.float32).to(self.device)

        available_flags, available_actions = self._split_valid_actions(valid_actions)

        ext_logits, int_logits, edge_1_logits, edge_2_logits, values, _ = self.compute(context)

        # values keep all contexts: the last one is the bootstrap value
        # drop the last context for everything else: it is the observation after the last action
        probs_ext = Categorical_With_Mask(logits=ext_logits[:, :-1], mask=available_actions)
        probs_int = Categorical_With_Mask(logits=int_logits[:, :-1], mask=available_flags)
        probs_edge_1 = Categorical_With_Mask(logits=edge_1_logits[:, :-1])
        probs_edge_2 = Categorical_With_Mask(logits=edge_2_logits[:, :-1])

        flag = selected_action[:, :, 1].long()
        uses_edge_1 = self.uses_edge_1[flag]
        uses_edge_2 = self.uses_edge_2[flag]

        zeros = torch.zeros_like(flag, dtype=ext_logits.dtype)
        log_probs = (
            probs_ext.log_prob(selected_action[:, :, 0])
            + probs_int.log_prob(flag)
            + torch.where(uses_edge_1, probs_edge_1.log_prob(selected_action[:, :, 2]), zeros)
            + torch.where(uses_edge_2, probs_edge_2.log_prob(selected_action[:, :, 3]), zeros)
        )
        entropy = (
            probs_ext.entropy()
            + probs_int.entropy()
            + torch.where(uses_edge_1, probs_edge_1.entropy(), zeros)
            + torch.where(uses_edge_2, probs_edge_2.entropy(), zeros)
        )
        return log_probs, entropy, values


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)

    C, B, T, D, F = 3, 4, 5, 12, 6  # node_dim D < memory_dim (the write value is a slice of the top layer)
    # flag 0 and 2 use no edge, flag 1 edge_1 only, the rest both
    component_flags = {2: (1, 3, 4, 5), 3: (3, 4, 5)}

    core = Policy_Core(
        int_action_size=F, ext_action_size=8,
        node_dim=D, internal_state_size=1 + C,
        goal_size=5, inventory_size=3,
        width=7, height=7, channel=3,
        dict_size=32, embedding_dim=8, pad_token_id=0,
        hidden_size=32, layers=[1, 1], memory_dim=48,
        cnn_channels=16, cnn_blocks=1,
        cell="gru",
        component_flags=component_flags,
        device=torch.device("cpu"),
    )

    def random_content():
        return np.concatenate([
            np.random.uniform(-1, 1, (B, (1 + C) * D)),
            np.random.randint(0, 32, (B, 5 + 3)),
            np.random.randint(0, 10, (B, 7 * 7 * 3)),
        ], axis=-1)

    valid = np.random.rand(B, T + 1, F + 8) > 0.3
    valid[:, :, 0] = True
    valid[:, :, F] = True

    # act one step at a time as model_81 does: the context carries the executed action and the memory
    contexts, actions = [], []
    last_action = np.zeros((B, core.packed_action_size))
    for t in range(T + 1):
        last_int, last_ext, last_position, last_write = core.unpack_action(last_action)
        context = core.pack_context(
            b_reward=np.zeros(B),
            b_int=last_int,
            b_ext=last_ext,
            b_position=last_position,
            b_write=last_write,
            b_memory_reset=np.full(B, t == 0),
            b_memory=core.unpack_memory(last_action),
            b_content=random_content(),
        )
        last_action = core.get_action(context[:, None], valid[:, t:t + 1])[:, -1]
        contexts.append(context)
        actions.append(last_action)
    contexts = torch.tensor(np.stack(contexts, axis=1), dtype=torch.float32)
    actions = torch.tensor(np.stack(actions, axis=1), dtype=torch.float32)
    valid = torch.tensor(valid)
    assert (valid[..., :F].gather(-1, actions[..., 1:2].long()).all() and valid[..., F:].gather(-1, actions[..., 0:1].long()).all()), "sampled actions must be valid"

    # learning slides through time yet reproduces acting exactly
    ext_logits, int_logits, edge_1_logits, edge_2_logits, values, memory_state = core.compute(contexts)
    assert torch.allclose(memory_state, actions[:, :, 4:], atol=1e-5), "unrolled memory differs from the acted memory"
    write_value = core.unpack_action(actions[:, -1].numpy())[3]
    assert write_value.shape == (B, D) and np.allclose(write_value, actions[:, -1, 4 + 48: 4 + 48 + D].numpy()), "the write value is the first node_dim of the top layer"
    with torch.no_grad():
        for t in range(T + 1):
            step = core.compute(contexts[:, t:t + 1])
            for head, step_head in zip((ext_logits, int_logits, edge_1_logits, edge_2_logits), step[:4]):
                assert torch.allclose(head[:, t], step_head[:, 0], atol=1e-5), f"unrolled logits differ from acting at step {t}"
    assert values.shape == (B, T + 1)

    log_probs, entropy, values, aux = core.get_log_prob_with_value_aux(contexts, actions[:, :T], valid[:, :T])
    assert log_probs.shape == (B, T) and entropy.shape == (B, T) and values.shape == (B, T + 1) and aux is None
    assert torch.isfinite(log_probs).all() and torch.isfinite(entropy).all()
    assert torch.equal(core.get_log_probability_with_value(contexts, actions[:, :T], valid[:, :T])[0], log_probs)

    # the joint log-prob and entropy both train every action head
    def head_grads(loss):
        core.zero_grad()
        loss.backward()
        return [sum(p.grad.abs().sum() if p.grad is not None else 0 for p in head.parameters())
                for head in (core.head_ext, core.head_int, core.head_edge_1, core.head_edge_2)]

    forced = actions[:, :T].clone()
    forced[:, :, 1] = 4  # a flag that uses both edges
    for i, name in enumerate(["log-prob", "entropy"]):
        assert all(g > 0 for g in head_grads(core.get_log_probability_with_value(contexts, forced, None)[i].sum())), f"every head must get the {name} gradient"

    # an unused edge neither counts in the log-prob nor the entropy; a used one does
    def evaluate_with_edges_shifted(flag):
        forced[:, :, 1] = flag
        shifted = forced.clone()
        shifted[:, :, 2:4] = (shifted[:, :, 2:4] + 1) % C
        with torch.no_grad():
            return core.get_log_probability_with_value(contexts, forced, None), core.get_log_probability_with_value(contexts, shifted, None)

    no_edge, shifted = evaluate_with_edges_shifted(0)
    assert torch.equal(no_edge[0], shifted[0]), "flag 0 uses no edge"
    edge_1, shifted = evaluate_with_edges_shifted(1)
    assert not torch.allclose(edge_1[0], shifted[0]) and (edge_1[1] > no_edge[1]).all(), "flag 1 uses edge_1"
    both, _ = evaluate_with_edges_shifted(4)
    assert (both[1] > edge_1[1]).all(), "flag 4 uses both edges"

    print("All tests passed!")
