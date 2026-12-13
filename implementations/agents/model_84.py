import numpy as np
from interfaces.learning import RL_Learner
from interfaces.agent import Agent
from interfaces.network import Actor_Network, Fact_Cached_Actor_Network
from interfaces.memory import Fact_Memory, Fact_Memory_Operation_Type
from interfaces.data_structure import Context_Collector
from implementations.agents.model_base import make_valid_mask, apply_cascading_masks


# int-action flag -> fact memory head op; selected independently of the ext action
INT_FLAG_OPS = {
    0: Fact_Memory_Operation_Type.IDLE,
    1: Fact_Memory_Operation_Type.BACK,
    2: Fact_Memory_Operation_Type.FORWARD,
    3: Fact_Memory_Operation_Type.DONE,
}

# the ext action reaches the env only on DONE steps; otherwise the env gets None (idle)
EXTERNAL_FLAGS = (3,)

# policy component index (ext = 1) -> int-action flags on which it is used; the policy core must zero the ext
# log-prob and entropy on the other flags (see word_84_core's component_flags)
COMPONENT_FLAGS = {1: EXTERNAL_FLAGS}


def window_content(window):
    # window: (facts (B, W, fact_dim), valid (B, W), ages (B, W)) -> (B, W * (fact_dim + 2))
    facts, valid, ages = window
    return np.concatenate([facts.reshape(facts.shape[0], -1), valid.astype(np.float32), ages.astype(np.float32)], axis=-1)


def execute_and_read(fact_memory, operations, write_value, cause_time, taken_flags, restarted):
    """
    Executes the step's fact memory ops and returns (success, content), content (B, len(INT_FLAG_OPS) * window size):
    one candidate window per int flag, in flag order, the window the previous int action would have shown had it been
    that flag. The taken flag's slot holds the window actually shown; the others are its head move alone (no env step,
    so no new fact). Rows that restart (taken_flags is meaningless there) hold the actual window in every slot.
    The policy reads the taken slot; the others let learning straight-through the head move (see word_84_core).
    """
    candidates = [window_content(w) for w in fact_memory.peek([INT_FLAG_OPS[f] for f in range(len(INT_FLAG_OPS))])]
    success = fact_memory.execute(operations=operations, write_value=write_value, cause_time=cause_time)
    actual = window_content(fact_memory.read())
    taken = np.asarray(taken_flags)
    for f, candidate in enumerate(candidates):
        candidate[(taken == f) | restarted] = actual[(taken == f) | restarted]
    return success, np.concatenate(candidates, axis=-1)


class Model(Agent):
    """
    Transformer-like agent with a limited context window over a fact memory.
    Every env step writes a fact = [observation, ext action that led to it] (fact_dim = obs size + 1); the action is
    ext_action_size (one past the last ext action) when there is none, i.e. on an episode's first fact;
    the int action moves the window head (IDLE / BACK / FORWARD / DONE) to read facts beyond the window.
    The ext action is executed only together with DONE (there is no idle ext slot: every DONE acts), so the step that
    acts still carries the cause span of everything read during its look-back.
    The policy sees b_content = one window per int flag (see execute_and_read), each [facts (W * fact_dim), valid (W), ages (W)].
    If the policy implements Fact_Cached_Actor_Network, its per-fact encodings are cached in the fact memory.
    """
    
    def __init__(self, 
                 policy_model: Actor_Network,
                 trainer: RL_Learner, 
                 context_collector: Context_Collector, 
                 action_collector: Context_Collector, 
                 valid_action_collector: Context_Collector,
                 fact_memory: Fact_Memory,
                 has_intrinsic_reward: bool = False
                 ):
        """
        """
        self.policy_model = policy_model
        self.trainer = trainer
        self.obs = context_collector
        self.actions = action_collector
        self.valid_actions = valid_action_collector
        self.fact_memory = fact_memory

        self.has_intrinsic_reward = has_intrinsic_reward
        self.reward_size = 2 if has_intrinsic_reward else 1

        self.valid_int_actions = list(INT_FLAG_OPS.keys())
        # fact value of "no previous ext action"
        self.no_ext_action = self.policy_model.ext_action_size

        self.reset()


    def reset(self):
        self.obs.clear()
        self.actions.clear()
        self.valid_actions.clear()
        self.rewards = []
        self.last_dones = []
        self.last_truncates = []
        self.last_cause_times = []

        self.resetted = True


    def choose_action(self, 
                      last_idles, last_dones, last_truncates, last_resets, 
                      latest_frames, rewards, next_available_actions, 
                      force_train=False):

        batch_size = len(latest_frames)
        current_cl = len(self.rewards)

        # initialize
        if self.resetted:
            self.resetted = False
            self.obs.append(
                np.zeros((batch_size, self.policy_model.packed_context_size), dtype=np.float32)
            )
            self.actions.append(
                np.zeros((batch_size, self.policy_model.packed_action_size), dtype=np.float32)
            )
            self.valid_actions.append(
                np.ones((batch_size, self.policy_model.int_action_size), dtype=bool),
                np.ones((batch_size, self.policy_model.ext_action_size), dtype=bool)
            )
            self.rewards.append(
                np.zeros((batch_size, self.reward_size), dtype=np.float32)
            )
            self.last_dones.append([False for _ in range(batch_size)])
            self.last_truncates.append([True for _ in range(batch_size)])
        
        content = np.reshape(np.stack(latest_frames, axis=0), (batch_size, -1)) # content must be batch leading tensor (batch_size, ...)
        reward = np.asarray(rewards, dtype=np.float32).reshape(batch_size, self.reward_size)   # (batch_size, reward_size); [:, 0] extrinsic

        # get last action
        last_action = self.actions.get_last()
        int_action, ext_action = self.policy_model.unpack_action(last_action)
        memory_state = np.copy(self.policy_model.unpack_memory(last_action))  # the policy's previous memory state
        memory_reset = np.zeros((batch_size,), dtype=bool)  # the policy restarts its recurrence here instead of sliding through

        # fact = current obs + the ext action that led to it
        prev_action = np.reshape(ext_action, (batch_size, 1)).astype(np.float32)
        if current_cl == 0:
            # the zero action slot made at initialization was never executed
            prev_action[:] = self.no_ext_action

        memory_action = [Fact_Memory_Operation_Type.IDLE for _ in range(batch_size)]
        for i, (idle, d, t, r) in enumerate(zip(last_idles, last_dones, last_truncates, last_resets)):
            flag = int_action[i].item()
            if r:
                memory_action[i] = Fact_Memory_Operation_Type.RESET
            else:
                memory_action[i] |= INT_FLAG_OPS.get(flag, Fact_Memory_Operation_Type.IDLE)              
                if idle:
                    reward[i] = 0
            if r or not idle:
                # only env steps produce facts; idle steps just move the head
                memory_action[i] |= Fact_Memory_Operation_Type.WRITE
            if d or t:
                # reset the policy's memory state; the previous episode's action is not part of the new one
                memory_state[i, :] = np.zeros_like(memory_state[i, :])
                memory_reset[i] = True
                prev_action[i, :] = self.no_ext_action
            self.last_dones[-1][i] = d
            self.last_truncates[-1][i] = t

        # update memory
        write_content = np.concatenate([content, prev_action], axis=-1)
        mem_op_results, context = execute_and_read(
            self.fact_memory,
            operations=memory_action,
            write_value=write_content, # write value
            cause_time=len(self.rewards) - 2, # the pending op comes from the action chosen one step back
            taken_flags=int_action,
            restarted=memory_reset | np.asarray(last_resets, dtype=bool),
        )
        self.last_cause_times.append(self.fact_memory.get_cause_times())

        # update extrinsic reward by mem_op_results (0 for True, -0.001 for False)
        reward[:, 0] += np.array([0 if res else -0.001 for res in mem_op_results])

        # replace the reward and content
        self.obs.update_last(
            self.policy_model.pack_context(
                b_reward=reward[:, 0],   # the policy observes the extrinsic reward only
                b_int=int_action,
                b_memory_reset=memory_reset,
                b_memory=memory_state,
                b_content=context
            )
        )
        self.rewards[-1] = reward
        self.valid_actions.update_last(
            make_valid_mask([
                self.valid_int_actions for _ in range(batch_size)
            ], self.policy_model.int_action_size),
            make_valid_mask([
                list(available) for available in next_available_actions
            ], self.policy_model.ext_action_size)
        )

        # if (any(last_dones) or any(last_truncates) or force_train) and current_cl > 1:
        if force_train and current_cl > 1:
            
            # learn RL

            # masks has shape (batch_size, context_length)
            # need to shift last_truncates by 1 to the left, because t signals whether t-1 is truncated
            masks = apply_cascading_masks(
                self.actions.make_mask(batch_led=True)[:, :-1], 
                self.last_truncates[1:]
            )

            self.trainer.learn(
                obs=self.obs.make_batch(batch_led=True), 
                last_actions=self.actions.make_batch(batch_led=True), 
                rewards=self.rewards[1:],
                next_dones=self.last_dones[1:],
                valid_actions=self.valid_actions[:-1].make_batch(batch_led=True),
                masks=masks,
                causes=self.last_cause_times
            )
            
            left_over_slide = self.obs.mark(skip_last=True)
            self.actions.mark(skip_last=True)
            self.valid_actions.mark(skip_last=True)
            self.rewards = self.rewards[left_over_slide]
            self.last_dones = self.last_dones[left_over_slide]
            self.last_truncates = self.last_truncates[left_over_slide]

            self.fact_memory.reset_timestamp()
            # keep one slot so causes stay index-aligned with obs; reset_timestamp just
            # invalidated the retained entry's stamps, so they must not be reused
            self.last_cause_times = [np.full_like(self.last_cause_times[-1], -1)]
            # cached fact encodings came from the pre-update weights
            self.fact_memory.clear_cache()

        if isinstance(self.policy_model, Fact_Cached_Actor_Network):
            fact_cache, fact_cache_valid = self.fact_memory.read_cache()
            packed_action, fact_encodings = self.policy_model.get_action_with_cache(
                self.obs.get_last_batch(batch_led=True),
                self.valid_actions.get_last_batch(batch_led=True),
                fact_cache,
                fact_cache_valid
            )
            if fact_encodings is not None:
                self.fact_memory.write_cache(fact_encodings)
        else:
            packed_action = self.policy_model.get_action(
                self.obs.get_last_batch(batch_led=True),
                self.valid_actions.get_last_batch(batch_led=True)
            )
        packed_action = packed_action[:, -1, ...]

        # extract output here
        int_action, ext_action = self.policy_model.unpack_action(packed_action)

        return_action = [
            ext_action[i] if int(int_action[i].item()) in EXTERNAL_FLAGS else None
            for i in range(batch_size)
        ]

        # populate last states
        self.obs.append(
            np.zeros((batch_size, self.policy_model.packed_context_size), dtype=np.float32)
        )
        self.actions.append(packed_action)
        self.valid_actions.append(
            np.ones((batch_size, self.policy_model.int_action_size), dtype=bool),
            np.ones((batch_size, self.policy_model.ext_action_size), dtype=bool)
        )
        self.rewards.append(np.zeros((batch_size, self.reward_size), dtype=np.float32))
        self.last_dones.append([False for _ in range(batch_size)])
        self.last_truncates.append([False for _ in range(batch_size)])

        # calculate metrics per batch
        metrics = []
        # 1. how far the window head is behind the latest fact
        metrics.append(self.fact_memory.head_lag())
        # 2. facts stored
        metrics.append(np.minimum(self.fact_memory.count, self.fact_memory.capacity))

        return return_action, metrics
    

if __name__ == "__main__":
    # test mask
    pass