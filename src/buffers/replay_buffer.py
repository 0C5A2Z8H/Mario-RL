"""Worker-local n-step returns and uint8 replay with shared immutable video frames."""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    discount: float  # 0 at termination, otherwise gamma**actual_horizon


class NStepAccumulator:
    def __init__(self, num_envs, n_step, gamma):
        if n_step < 1:
            raise ValueError("n_step must be positive")
        self.n_step = n_step
        self.gamma = gamma
        self.queues = [deque() for _ in range(num_envs)]

    def add(self, env_id, obs, action, reward, next_obs, terminated, truncated):
        queue = self.queues[env_id]
        queue.append(
            (
                np.array(obs, copy=True),
                int(action),
                float(reward),
                np.array(next_obs, copy=True),
            )
        )
        boundary = terminated or truncated
        emitted = []
        while queue and (len(queue) == self.n_step or boundary):
            # Tail windows at a boundary have fewer than n transitions.
            discounted = sum(self.gamma**k * item[2] for k, item in enumerate(queue))
            discount = 0.0 if terminated else self.gamma ** len(queue)
            emitted.append(
                Transition(queue[0][0], queue[0][1], discounted, queue[-1][3], discount)
            )
            queue.popleft()
        return emitted

    def state_dict(self):
        return {
            "n_step": self.n_step,
            "gamma": self.gamma,
            "queues": [list(q) for q in self.queues],
        }

    def load_state_dict(self, state):
        self.gamma, self.n_step = state["gamma"], state["n_step"]
        self.queues = [deque(items) for items in state["queues"]]


class SumTree:
    """Complete tree with zero-mass padding. Prefix search skips empty leaves."""

    def __init__(self, capacity):
        self.leaves = 1 << (capacity - 1).bit_length()
        self.sums = np.zeros(2 * self.leaves, dtype=np.float64)
        self.minima = np.full(2 * self.leaves, np.inf)

    @property
    def total(self):
        return self.sums[1]

    def update(self, index, priority):
        node = self.leaves + index
        self.sums[node] = priority
        self.minima[node] = priority if priority else np.inf
        while node > 1:
            node //= 2
            self.sums[node] = self.sums[2 * node] + self.sums[2 * node + 1]
            self.minima[node] = min(self.minima[2 * node : 2 * node + 2])

    def find(self, mass):
        if not 0 <= mass < self.total:
            raise ValueError("prefix mass outside [0,total)")
        node = 1
        while node < self.leaves:
            node *= 2
            if mass >= self.sums[node]:
                mass -= self.sums[node]
                node += 1
        return node - self.leaves


class ReplayBuffer:
    """Intern individual frames so overlapping stacks and n-step endpoints share RAM.

    Exact byte equality resolves hash collisions. Immutable bytes also make snapshots
    and overwritten ring slots independent of the environment's observation storage.
    """

    def __init__(self, capacity, seed=None):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.rows = []
        self.cursor = 0
        self.frames = {}  # frame bytes -> [canonical immutable bytes, reference count]
        self.frame_shape = None

    def __len__(self):
        return len(self.rows)

    def _intern(self, obs):
        frames = []
        for plane in obs:
            frame = plane.tobytes()
            entry = self.frames.setdefault(frame, [frame, 0])
            entry[1] += 1
            frames.append(entry[0])
        return tuple(frames)

    def add(self, transition):
        obs, next_obs = transition.obs, transition.next_obs
        if obs.ndim != 3 or obs.dtype != np.uint8 or next_obs.dtype != np.uint8:
            raise ValueError("replay observations must be stacked uint8 frames")
        if next_obs.shape != obs.shape or (
            self.rows and obs.shape != (len(self.rows[0][0]), *self.frame_shape)
        ):
            raise ValueError("inconsistent replay stack shape")
        self.frame_shape = obs.shape[1:]
        current = self._intern(transition.obs)
        following = self._intern(transition.next_obs)
        row = (
            current,
            following,
            transition.action,
            transition.reward,
            transition.discount,
        )
        if len(self) == self.capacity:
            old = self.rows[self.cursor]
            for frame in old[0] + old[1]:
                self.frames[frame][1] -= 1
                if self.frames[frame][1] == 0:
                    del self.frames[frame]
            self.rows[self.cursor] = row
        else:
            self.rows.append(row)
        self.cursor = (self.cursor + 1) % self.capacity

    def _batch(self, indices, weights):
        rows = [self.rows[i] for i in indices]

        def unpack(column):
            shape = (len(rows), len(rows[0][column]), *self.frame_shape)
            result = np.empty(shape, dtype=np.uint8)
            for i, row in enumerate(rows):
                for j, frame in enumerate(row[column]):
                    result[i, j] = np.frombuffer(frame, np.uint8).reshape(
                        self.frame_shape
                    )
            return result

        return {
            "obs": unpack(0),
            "next_obs": unpack(1),
            "indices": indices,
            "weights": weights,
            "actions": np.array([r[2] for r in rows], np.int64),
            "rewards": np.array([r[3] for r in rows], np.float32),
            "discounts": np.array([r[4] for r in rows], np.float32),
        }

    def sample(self, batch_size, beta=0.4):
        indices = self.rng.integers(len(self), size=batch_size)
        return self._batch(indices, np.ones(batch_size, np.float32))

    def state_dict(self):
        return {
            "capacity": self.capacity,
            "cursor": self.cursor,
            "frame_shape": self.frame_shape,
            "rows": self.rows.copy(),
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state):
        self.capacity, self.cursor = state["capacity"], state["cursor"]
        self.frame_shape = state["frame_shape"]
        self.rows = state["rows"].copy()
        self.rng.bit_generator.state = state["rng"]
        self.frames = {}
        for current, following, *_ in self.rows:
            for frame in current + following:
                self.frames.setdefault(frame, [frame, 0])[1] += 1


class PrioritizedReplayBuffer(ReplayBuffer):
    def __init__(self, capacity, seed=None, alpha=0.6, epsilon=1.0e-5):
        super().__init__(capacity, seed)
        self.tree = SumTree(capacity)
        self.alpha, self.epsilon = alpha, epsilon
        self.max_priority = 1.0

    def add(self, transition):
        index = self.cursor
        super().add(transition)
        self.tree.update(index, self.max_priority)

    def update_priorities(self, indices, td_errors):
        for index, error in zip(indices, td_errors, strict=True):
            priority = (abs(float(error)) + self.epsilon) ** self.alpha
            self.tree.update(index, priority)
            self.max_priority = max(self.max_priority, priority)

    def sample(self, batch_size, beta=0.4):
        # Stratified proportional sampling; normalize IS weights by the global maximum.
        masses = (
            (np.arange(batch_size) + self.rng.random(batch_size))
            * self.tree.total
            / batch_size
        )
        indices = np.array([self.tree.find(m) for m in masses])
        priorities = self.tree.sums[self.tree.leaves + indices]
        weights = (priorities / self.tree.minima[1]) ** (-beta)
        return self._batch(indices, weights.astype(np.float32))

    def state_dict(self):
        return dict(
            super().state_dict(),
            alpha=self.alpha,
            epsilon=self.epsilon,
            max_priority=self.max_priority,
            sums=self.tree.sums.copy(),
            minima=self.tree.minima.copy(),
        )

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.alpha, self.epsilon, self.max_priority = (
            state[k] for k in ("alpha", "epsilon", "max_priority")
        )
        self.tree = SumTree(self.capacity)
        self.tree.sums[:] = state["sums"]
        self.tree.minima[:] = state["minima"]
