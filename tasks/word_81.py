import os
import sys
import logging
import random
import argparse
import numpy as np
import shutil
import asyncio
import time
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

APP_ROOT = os.getenv("APP_ROOT", "/app")

from utilities import format_float
from utilities.word_problem.environments import Word_Problem_Environment, Identity_Word_Environment, TOKEN_PAD
from utilities.episode_recorder import Episode_Recorder, CUMSUM, prefixed_headers

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from implementations.agents import model_81
from implementations.networks.torch.policy.word_81_core import Policy_Core
from implementations.learning_algorithms.torch.ppo_graph import PPO
from implementations.collectors.states import State_Sequence as Collector
from implementations.memories.graph_memory import NP_Graph_Memory as Graph_Memory

torch.autograd.set_detect_anomaly(False)

# logged every 2 rollouts, see PPO.last_stats; aux_loss is only present when the learner has aux_coef set
DIAGNOSTIC_KEYS = ["entropy", "approx_kl", "pg_loss", "v_loss", "aux_loss"]

# per-env episode statistics, in the order run() fills stat_row;
# env_steps receives each episode's length (non-idle steps) and is summed so the count continues across resumed runs;
# accuracy is the fraction of correct graded steps, success whether all are (the papers' metric);
# for the identity task only the final answer is graded, so both are its correctness
STAT_COLUMNS = [("env_steps", CUMSUM), "return", "length", "accuracy", "success", "excess_degree", "graph_nodes"]
DIAGNOSTIC_COLUMNS = [("env_steps", CUMSUM)] + DIAGNOSTIC_KEYS

async def run(env, agent, rollout_length=16, verbose=False, env_seed=None):

    observations, info = env.reset(seed=env_seed)
    rewards = [np.zeros(env.reward_size, dtype=np.float32) for _ in observations]
    last_idle = [False for _ in observations]
    last_done = [False for _ in observations]
    last_truncated = [False for _ in observations]
    last_reset = [False for _ in observations]

    total_returns = [0 for _ in observations]
    # per word length: [fully correct, total] finished episodes, pooled over envs since the last log
    length_outcomes = {}
    session_return_update_alpha = 0.9
    start_time = time.perf_counter()
    steps = 0
    last_diagnostic_env_steps = 0
    while True:
        elapsed_time = time.perf_counter() - start_time
        should_stop = elapsed_time > max_running_time  # run for the specified max time

        actions, metrics = agent.choose_action(
            last_idles=last_idle,
            last_dones=last_done,
            last_truncates=last_truncated,
            last_resets=last_reset,
            latest_frames=observations,
            rewards=rewards,
            next_available_actions=env.get_available_actions(),
            force_train=steps % rollout_length == 0 or should_stop,
        )
        actions = [int(a[0].item()) if a is not None else None for a in actions]

        observations, rewards, terminations, truncations, infos = env.step(actions)

        last_idle = [a is None for a in actions]
        last_done = [terminations[i] or truncations[i] for i in range(len(observations))]
        last_truncated = [truncations[i] for i in range(len(observations))]
        last_reset = [terminations[i] or truncations[i] for i in range(len(observations))]

        stat_row = []
        for i in range(len(observations)):
            if terminations[i] or truncations[i]:
                episode = infos[i]["episode"]
                outcome = length_outcomes.setdefault(episode["l"], [0, 0])
                outcome[0] += int(episode["s"])
                outcome[1] += 1
                total_returns[i] = (
                    session_return_update_alpha * total_returns[i]
                    + (1 - session_return_update_alpha) * episode["r"]
                )
                stat_row.extend([
                    episode["l"],
                    episode["r"],
                    episode["l"],
                    episode["acc"],
                    episode["s"],
                    metrics[0][i],
                    metrics[1][i],
                ])
            else:
                stat_row.extend([None] * len(STAT_COLUMNS))
        stat_recorder.record(stat_row)

        steps += 1
        if any([r[0] != 0 for r in rewards]) and verbose:
            logging.info(f"{steps}| Rewards: {', '.join([format_float(r[0]) for r in rewards])}")

        # constant LR on purpose: a wall-clock anneal would give the arms different schedules
        # at the same environment step, which is the axis they are compared on

        if steps % (rollout_length * 2) == 0 or should_stop:
            logging.info(f"{steps}| Returns: {', '.join([format_float(s) for s in total_returns])}")
            if length_outcomes:
                logging.info(f"{steps}| Success by word length: " + ", ".join(f"{k}: {s}/{n}" for k, (s, n) in sorted(length_outcomes.items())))
                length_outcomes = {}
            logging.info(f"{steps}| Selected actions: {actions}")

            diagnostics = ppo_learner.last_stats
            logging.info(f"{steps}| Diagnostics: " + ", ".join(f"{k}={diagnostics[k]:.4g}" for k in DIAGNOSTIC_KEYS if k in diagnostics))
            # env_steps is a cumsum column: record this interval's steps so the count continues across resumed runs
            diagnostic_recorder.record([env.total_env_steps() - last_diagnostic_env_steps] + [diagnostics.get(k) for k in DIAGNOSTIC_KEYS])
            last_diagnostic_env_steps = env.total_env_steps()
            diagnostic_recorder.write()

            # save
            policy_core.save()
            ppo_learner.save()

        if steps % (rollout_length * 10) == 0:
            # compute estimated time left
            logging.info(f"Completed {steps} steps, {env.total_env_steps()} environment steps.")
            logging.info(f"Current elapsed time: {elapsed_time:.2f} seconds.")
            logging.info(f"Expected time left: {max_running_time - elapsed_time:.2f} seconds.")

        if steps % 1000 == 0:
            stat_recorder.write()

        if should_stop:
            # arms differ in throughput, so this total is the truncation point for comparison
            logging.info(f"Max running time reached after {env.total_env_steps()} environment steps, stopping the experiment.")
            break

    env.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser()
    parser.add_argument("--reset",                  "-r",   action="store_true")
    parser.add_argument("--hours",                  "-hr",  type=float, default=0.05, help="Number of hours to train the agent. Fractional hours allowed.")
    parser.add_argument("--scale",                  "-s",   type=str, default="medium", choices=["small", "medium", "large"], help="The scale of the neural network. Default is 'medium'.")
    parser.add_argument("--task",                   "-t",   type=str, default="identity", choices=["identity", "tagging"],
                        help="identity: PaTH's A5 task, a word over (1 2 3), (1 2 4), (1 2 5) and inverses answered once, at its end, by whether it is the identity; "
                             "tagging: Merrill et al.'s task, the prefix product at every step. Default is 'identity'.")
    parser.add_argument("--group",                  "-g",   type=str, default="A5", help="Group of the tagging task, upstream naming: A5, A4_x_Z5, Z60, S5, ... The identity task is A5 only. Default is 'A5'.")
    parser.add_argument("--length",                 "-k",   type=int, default=10, help="Word length k; training mixes length-2 and length-k words. Default is 10.")
    parser.add_argument("--st-train",               "-stt",   action="store_true", help="Use spatio-temporal training for the agent. Default is False.")
    parser.add_argument("--silent",                 "-silent", action="store_true", help="Disable reward logging for cleaner output.")
    parser.add_argument("--cell",                   "-cell", type=str, default="gru", choices=["lstm", "gru", "residual"], help="Recurrent cell of the policy memory. Default is 'gru'.")
    parser.add_argument("--ent-coef",               "-ent", type=float, default=0.01, help="PPO entropy coefficient. Default is 0.01.")
    parser.add_argument("--int-ent-coef",           "-ient", type=float, default=0.01, help="Entropy coefficient of the internal heads (the policy's aux loss). Default is 0.01.")
    parser.add_argument("--reinmax",                "-reinmax", action="store_true", help="Straight-through the internal heads with ReinMax instead of the softmax. Default is disabled.")
    args = parser.parse_args()


    # print summary of arguments that are not default
    logging.info("With arguments:")
    for arg in vars(args):
        value = getattr(args, arg)
        default = parser.get_default(arg)
        if value != default:
            logging.info(f"  --{arg}: {value} (default: {default})")

    if args.length < 2:
        parser.error("--length must be at least 2")
    if args.task == "identity" and args.group != "A5":
        parser.error("the identity task is PaTH's A5 task; --group applies to the tagging task only")

    max_running_time = int(args.hours * 3600.0)  # in seconds
    hours = max_running_time // 3600
    minutes = (max_running_time % 3600) // 60
    seconds = max_running_time % 60
    logging.info(f"The experiment will be run for {hours} hours, {minutes} minutes, and {seconds} seconds.")

    # For reproducibility (https://docs.pytorch.org/docs/stable/notes/randomness.html)
    seed = 20261209
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)

    experiment_path = f"{APP_ROOT}/experiments/word_81_{args.task}_{args.group}_k_{args.length}_size_{args.scale}_cell_{args.cell}"
    if args.st_train:
        experiment_path += "_stmean"
    if args.reinmax:
        experiment_path += "_reinmax"

    if args.reset:
        # clear the experiment path
        if os.path.exists(experiment_path):
            shutil.rmtree(experiment_path)
        exit()
    os.makedirs(experiment_path, exist_ok=True)

    # as upstream's runs (launch.slurm passes --strict_len) and Merrill et al. (fn. 10): length-2 words plus length-k words
    # lengths = [2, args.length]
    # randomly assign length 2 to args.length
    lengths = list(range(2, args.length + 1))
    batch_size = 512
    if args.task == "identity":
        # balanced: half the words of each length are the identity
        env = Identity_Word_Environment(
            batch_size=batch_size,
            lengths=lengths,
            seed=seed,
        )
    else:
        env = Word_Problem_Environment(
            batch_size=batch_size,
            group=args.group,
            lengths=lengths,
            seed=seed,
        )

    stat_recorder = Episode_Recorder(f"{experiment_path}/statistics", headers=prefixed_headers([args.group] * batch_size, STAT_COLUMNS))
    diagnostic_recorder = Episode_Recorder(f"{experiment_path}/diagnostics", headers=DIAGNOSTIC_COLUMNS)

    if args.scale == "small":
        hidden_size = 128
        node_dim = 64
        C = 3
        layers = [1, 1]
        minibatch_size = 128
        rollout_length = 64
    elif args.scale == "medium":
        hidden_size = 256
        node_dim = 256
        C = 3
        layers = [1, 1, 1]
        minibatch_size = 256
        rollout_length = 64
    else:
        hidden_size = 256
        node_dim = 256
        C = 7
        layers = [1, 1, 1, 1]
        minibatch_size = 512
        rollout_length = 64
    memory_dim = node_dim  # the write value is the whole top layer, as in babyai_81

    parameters_path = f"{experiment_path}/parameters"
    os.makedirs(parameters_path, exist_ok=True)
    policy_core = Policy_Core(
        int_action_size=len(model_81.INT_FLAG_OPS), ext_action_size=env.num_actions + 1,  # last ext slot = idle (no env step)
        node_dim=node_dim,
        internal_state_size=1 + C,
        num_tokens=env.num_tokens, pad_token_id=TOKEN_PAD,
        hidden_size=hidden_size, layers=layers,
        memory_dim=memory_dim,
        nhead=4, encoder_layers=2,
        cell=args.cell,
        reinmax=args.reinmax,
        device=device, persistence_path=parameters_path
    ).to(device)
    ppo_learner = PPO(
        # RL trains the ext action only; the internal actions and the write value learn by backpropagation through the policy's recurrence
        policy_model=policy_core,
        device=device, persistence_path=parameters_path,
        lr=1e-4, minibatch_size=minibatch_size,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=args.ent_coef,
        # the policy's aux loss is the internal heads' negative entropy (logged as aux_loss)
        aux_coef=args.int_ent_coef,
        use_graph=args.st_train,
    )
    memory = Graph_Memory(
        num_batches=batch_size,
        num_nodes=4096,
        max_edges_per_node=C,
        node_dim=node_dim,
        # node values are the policy's write values: the first node_dim entries of its top recurrent layer's state
        start_node_value=0.0,
        empty_value=0.0,
    )
    agent = model_81.Model(
        policy_model=policy_core,
        trainer=ppo_learner,
        context_collector=Collector(max_history=0),
        action_collector=Collector(max_history=0),
        valid_action_collector=Collector(max_history=0),
        graph_memory=memory,
        has_intrinsic_reward=env.has_intrinsic_reward
    )

    asyncio.run(run(env, agent, rollout_length, verbose=not args.silent, env_seed=seed))
