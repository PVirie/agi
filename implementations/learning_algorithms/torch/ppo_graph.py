from typing import Any, List
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import logging

from interfaces.learning import RL_Learner
from interfaces.network import Policy_Value_Network
from utilities.safe_torch_module import Safe_nn_Module

from .base import convert_list_of_list_of_bool_to_float_tensor, convert_np_array_to_float_tensor, convert_list_of_np_array_to_float_tensor, convert_list_of_np_array_to_int_tensor, convert_np_array_to_bool_tensor
from .base import masked_mean, masked_std
from .graph_credit import compute_graph_gae


class PPO(RL_Learner, Safe_nn_Module):

    def __init__(self, 
                 policy_model: Policy_Value_Network, 
                 device, persistence_path=None, 
                 lr=3e-4, minibatch_size=8,
                 gamma=0.99,
                 gae_lambda=None,
                 ent_coef=0.01,
                 clip_coef=0.2,
                 use_graph=False,
                 aux_coef=None):
        """
        PPO: Proximal Policy Optimization Algorithm

        use_graph: if True, `causes` passed to learn() are used for graph-based credit assignment;
                   otherwise `causes` are ignored and standard GAE is used.
        aux_coef: coefficient of the policy's auxiliary loss (from get_log_prob_with_value_aux).
                  If None, no auxiliary loss is used.

        Issue: NaN when the sample actions are not on-policy.
        """
        self.policy_model = policy_model
        self.device = device

        self.lr = lr
        self.gamma = 0.99 if gamma is None else gamma
        self.gae_lambda = 0.95 if gae_lambda is None else gae_lambda
        self.clip_coef = clip_coef
        self.norm_adv = True
        self.clip_vloss = True
        self.ent_coef = ent_coef
        self.vf_coef = 0.5
        self.max_grad_norm = 0.5
        self.target_kl = None

        self.aux_coef = aux_coef

        self.update_epochs = 4
        self.last_stats = {}
        self.minibatch_size = minibatch_size

        self.use_graph = use_graph
        # How causal credit received by a step is aggregated across the future steps it caused.
        # 'amax' keeps the best future return; 'mean' averages them.
        self.causal_reduce = 'mean'  # one of {'amax', 'mean'}
        # Weight of the causal credit against the step's own GAE return. Fixed, so a step that is
        # referenced by many descendants does not lose its own learning signal to the average.
        self.causal_alpha = 0.8
        # Discount applied once per causal hop; kept separate from gamma so the graph shortcut
        # can be priced independently of the temporal discount.
        self.causal_decay = 0.99

        self.all_parameters = list(self.policy_model.parameters())
        self.optimizer = optim.Adam(self.all_parameters, lr=self.lr, eps=1e-5)

        Safe_nn_Module.__init__(self, 
            device=device, persistence_path=persistence_path, 
            modules={"ppo_learner": self.optimizer}
        )

        self.load()


    def update_learning_rate(self, time = 0.0):
        frac = max(1.0 - time, 0.01)
        lrnow = frac * self.lr
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lrnow


    def learn(self, 
              obs: Any, 
              last_actions: Any, 
              rewards: List[Any], 
              next_dones: List[List[bool]],
              valid_actions: Any = None, 
              masks: Any = None, 
              aux: Any = None,
              causes: Any = None
            ):
        """
        obs: np array of shape (batch_size, context_length + 1, ...)
        last_actions: np array of shape (batch_size, context_length + 1, ...)
        rewards: list (context_length) of np array of shape (batch_size,) or (batch_size, 1)
        next_dones: list (context_length) of bools of length batch_size
        valid_actions: np array of shape (batch_size, context_length, ...)
        masks: np array of shape (batch_size, context_length)
        aux: np array of shape (batch_size, context_length); mask of the auxiliary loss, defaults to masks; only used when aux_coef is set
        causes: np array of shape (batch_size, context_length + 1, cause_size); only used when use_graph is True

        Note that obs and last_actions include the context length + 1 items.
        This corresponds to the observations after taking the last actions.

        In graph mode, causes is a list of previous context indices that cause the current one.
        All return values from the current context index should be propagated to the cause context indices as well, not just the previous step.
        """
        # Use dim 0 as context length dimension
        b_obs = convert_np_array_to_float_tensor(obs, self.device)
        b_actions = convert_np_array_to_float_tensor(last_actions, self.device)
        b_rewards = convert_list_of_np_array_to_float_tensor(rewards, self.device)
        if b_rewards.dim() == 3:
            if b_rewards.shape[2] != 1:
                raise ValueError(f"single-value PPO expects one reward stream; got stacked shape {tuple(b_rewards.shape)}")
            b_rewards = b_rewards.squeeze(2)
        b_next_dones = convert_list_of_list_of_bool_to_float_tensor(next_dones, self.device)
        b_valid_actions = convert_np_array_to_bool_tensor(valid_actions, self.device) if valid_actions is not None else None
        b_masks = torch.ones_like(b_rewards).to(self.device) if masks is None else convert_np_array_to_float_tensor(masks, self.device)
        b_aux_masks = b_masks if aux is None else convert_np_array_to_float_tensor(aux, self.device)
        b_causes = convert_list_of_np_array_to_int_tensor(causes, self.device) if (self.use_graph and causes is not None) else None

        batch_size = b_rewards.shape[0]
        sequence_size = b_rewards.shape[1]

        self.policy_model.eval()

        with torch.no_grad():
            logprobs_list = []
            values_with_last_list = []
            for start in range(0, batch_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_obs = b_obs[start:end, ...]
                mb_actions = b_actions[start:end, ...]
                mb_valid_actions = b_valid_actions[start:end, ...] if b_valid_actions is not None else None

                mb_logprob, _, mb_values = self.policy_model.get_log_probability_with_value(
                    context=mb_obs,
                    selected_action=mb_actions[:, 1:, ...],
                    valid_actions=mb_valid_actions,
                )
                logprobs_list.append(mb_logprob)

                values_with_last_list.append(mb_values)

            logprobs = torch.cat(logprobs_list, dim=0)
            values_with_last = torch.cat(values_with_last_list, dim=0)

            values = values_with_last[:, :-1, ...]  # (batch_size, context_length)

            # single-stream case of the shared routine: add a trailing stream dim of size 1, then drop it
            advantages, returns = compute_graph_gae(
                rewards=b_rewards[..., None],
                values_with_last=values_with_last[..., None],
                next_dones=b_next_dones,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                causes=b_causes,
                masks=b_masks,
                causal_reduce=self.causal_reduce,
                causal_alpha=self.causal_alpha,
                causal_decay=self.causal_decay,
            )
            advantages = advantages.squeeze(-1)     # (batch_size, context_length)
            returns = returns.squeeze(-1)           # (batch_size, context_length)

            if self.norm_adv:
                adv_mean = masked_mean(advantages, b_masks)
                adv_std = masked_std(advantages, b_masks)
                advantages = (advantages - adv_mean) / (adv_std + 1e-8)

        self.policy_model.train()

        # averaged over the minibatch updates of this call, for diagnostics (last_stats)
        stat_sums = {"entropy": 0.0, "approx_kl": 0.0, "pg_loss": 0.0, "v_loss": 0.0}
        if self.aux_coef is not None:
            stat_sums["aux_loss"] = 0.0
        num_updates = 0

        # Optimizing the policy and value network
        b_inds = np.arange(batch_size)
        for epoch in range(self.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_inds = b_inds[start:end]

                mb_log_prob = logprobs[mb_inds, ...]
                mb_value = values[mb_inds, ...]
                mb_advantages = advantages[mb_inds, ...] 
                mb_returns = returns[mb_inds, ...]
                mb_masks = b_masks[mb_inds, ...]

                if torch.sum(mb_masks) < 1e-8:
                    continue

                mb_obs = b_obs[mb_inds, ...]
                mb_actions = b_actions[mb_inds, 1:, ...]
                mb_valid_actions = b_valid_actions[mb_inds, ...] if b_valid_actions is not None else None
                
                # one forward pass for both: the aux variant also returns the policy's unreduced aux loss (or None)
                aux_unsum_loss = None
                if self.aux_coef is not None:
                    mb_newlogprob, mb_entropy, mb_newvalue, aux_unsum_loss = self.policy_model.get_log_prob_with_value_aux(
                        context=mb_obs,
                        selected_action=mb_actions,
                        valid_actions=mb_valid_actions,
                    )
                else:
                    mb_newlogprob, mb_entropy, mb_newvalue = self.policy_model.get_log_probability_with_value(
                        context=mb_obs,
                        selected_action=mb_actions,
                        valid_actions=mb_valid_actions,
                    )
                mb_newvalue = mb_newvalue[:, :-1, ...]  # remove last value

                aux_loss = None
                if aux_unsum_loss is not None:
                    aux_loss = masked_mean(aux_unsum_loss, b_aux_masks[mb_inds, ...])
                
                logratio = mb_newlogprob - mb_log_prob
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = masked_mean(-logratio, mb_masks)
                    approx_kl = masked_mean((ratio - 1) - logratio, mb_masks)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - self.clip_coef, 1 + self.clip_coef)
                pg_loss = masked_mean(torch.max(pg_loss1, pg_loss2), mb_masks)

                # Value loss
                if self.clip_vloss:
                    v_loss_unclipped = (mb_newvalue - mb_returns) ** 2
                    v_clipped = mb_value + torch.clamp(
                        mb_newvalue - mb_value,
                        -self.clip_coef,
                        self.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - mb_returns) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * masked_mean(v_loss_max, mb_masks)
                else:
                    v_loss = 0.5 * masked_mean((mb_newvalue - mb_returns) ** 2, mb_masks)

                entropy_loss = masked_mean(mb_entropy, mb_masks)

                loss = pg_loss - self.ent_coef * entropy_loss + v_loss * self.vf_coef
                if aux_loss is not None:
                    loss = loss + aux_loss * self.aux_coef

                stat_sums["entropy"] += entropy_loss.detach()
                # optional breakdown of the entropy (e.g. int head vs ext head), set by the policy's last evaluation
                for name, part in getattr(self.policy_model, "last_entropy_parts", {}).items():
                    stat_sums[name] = stat_sums.get(name, 0.0) + masked_mean(part, mb_masks)
                stat_sums["approx_kl"] += approx_kl
                stat_sums["pg_loss"] += pg_loss.detach()
                stat_sums["v_loss"] += v_loss.detach()
                if aux_loss is not None:
                    stat_sums["aux_loss"] += aux_loss.detach()
                num_updates += 1

                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.all_parameters, self.max_grad_norm)
                if not torch.isfinite(grad_norm):
                    # stepping would write NaN into every weight and Adam moment; drop this minibatch instead
                    logging.warning(f"PPO: skipped a minibatch update with non-finite grad norm {grad_norm.item()}")
                    self.optimizer.zero_grad()
                    continue
                self.optimizer.step()

            if self.target_kl is not None and approx_kl > self.target_kl:
                break

        if num_updates > 0:
            self.last_stats = {k: float(v) / num_updates for k, v in stat_sums.items()}
        self.policy_model.eval()

