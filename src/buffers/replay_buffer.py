"""Worker-local n-step returns and uint8 replay with shared immutable video frames."""

from collections import deque
from dataclasses import dataclass
from zlib import crc32

import numpy as np
import torch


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
        return int(self.find_many(np.asarray(mass)))

    def find_many(self, masses):
        """Search a batch of half-open prefix intervals in O(log capacity) levels."""
        masses = np.asarray(masses, dtype=np.float64)
        if self.total <= 0 or np.any(masses < 0) or not np.all(np.isfinite(masses)):
            raise ValueError(
                "prefix search requires a nonempty tree and finite nonnegative masses"
            )
        masses = np.minimum(masses, np.nextafter(self.total, 0.0))
        nodes = np.ones(masses.shape, dtype=np.intp)
        for _ in range(self.leaves.bit_length() - 1):
            left = nodes * 2
            # Subtraction can round up even for nextafter(total,0). Never enter a zero-mass branch.
            right = (masses >= self.sums[left]) & (self.sums[left + 1] > 0)
            masses = np.where(right, masses - self.sums[left], masses)
            nodes = left + right
        return nodes - self.leaves


class ReplayBuffer:
    """Dense uint8 frame pool with an indexed transition ring.

    Stacked neighbors share frames. CRC32 selects candidates; exact equality
    resolves collisions. The sampler gathers full batches by NumPy indexing.
    """

    def __init__(self, capacity, seed=None):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.size = self.cursor = self.used = 0
        self.planes = None
        self.buckets = {}
        self.free = []

    def __len__(self):
        return self.size

    @property
    def frame_count(self):
        return self.used - len(self.free)

    def _allocate(self, shape):
        stack, height, width = shape
        self.frame_ids = np.empty((self.capacity, 2, stack), np.int32)
        self.actions = np.empty(self.capacity, np.int64)
        self.rewards = np.empty(self.capacity, np.float32)
        self.discounts = np.empty(self.capacity, np.float32)
        # A live Mario decision contributes one frame, plus a reset frame at a boundary.
        # Independent, unrelated stacks are also supported by growing the pool if needed.
        slots = min(2 * self.capacity * stack, 2 * self.capacity + 2 * stack)
        self.planes = np.empty((slots, height, width), np.uint8)
        self.fingerprints = np.empty(slots, np.uint32)
        self.references = np.zeros(slots, np.int32)

    def _grow(self):
        limit = self.frame_ids.size
        slots = min(2 * len(self.planes), limit)
        if slots <= len(self.planes):
            raise RuntimeError("frame pool exhausted its reference bound")
        # Allocate independent backing storage so previously returned state_dict views stay valid.
        for name in ("planes", "fingerprints", "references"):
            old = getattr(self, name)
            new = np.empty((slots, *old.shape[1:]), dtype=old.dtype)
            new[: self.used] = old[: self.used]
            setattr(self, name, new)

    def _intern(self, plane):
        plane = np.ascontiguousarray(plane)
        digest = crc32(plane)
        candidates = self.buckets.setdefault(digest, [])
        for slot in candidates:
            if np.array_equal(self.planes[slot], plane):
                self.references[slot] += 1
                return slot
        if self.free:
            slot = self.free.pop()
        else:
            if self.used == len(self.planes):
                self._grow()
            slot = self.used
            self.used += 1
        self.planes[slot] = plane
        self.fingerprints[slot] = digest
        self.references[slot] = 1
        candidates.append(slot)
        return slot

    def _release(self, index):
        for slot in self.frame_ids[index].flat:
            self.references[slot] -= 1
            if not self.references[slot]:
                digest = int(self.fingerprints[slot])
                self.buckets[digest].remove(slot)
                if not self.buckets[digest]:
                    del self.buckets[digest]
                self.free.append(slot)

    def add(self, transition):
        obs, next_obs = transition.obs, transition.next_obs
        if obs.ndim != 3 or obs.dtype != np.uint8 or next_obs.dtype != np.uint8:
            raise ValueError("replay observations must be stacked uint8 frames")
        if next_obs.shape != obs.shape or (
            self.size
            and obs.shape != (self.frame_ids.shape[-1], *self.planes.shape[1:])
        ):
            raise ValueError("inconsistent replay stack shape")
        if self.planes is None:
            self._allocate(obs.shape)
        index = self.cursor
        if self.size == self.capacity:
            self._release(index)
        for endpoint, stack in enumerate((obs, next_obs)):
            self.frame_ids[index, endpoint] = [self._intern(frame) for frame in stack]
        self.actions[index] = transition.action
        self.rewards[index] = transition.reward
        self.discounts[index] = transition.discount
        self.size = min(self.size + 1, self.capacity)
        self.cursor = (index + 1) % self.capacity

    def _batch(self, indices, weights):
        ids = self.frame_ids[indices]
        return {
            "obs": self.planes[ids[:, 0]],
            "next_obs": self.planes[ids[:, 1]],
            "indices": indices,
            "weights": weights,
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "discounts": self.discounts[indices],
        }

    def sample(self, batch_size, beta=0.4):
        indices = self.rng.integers(len(self), size=batch_size)
        return self._batch(indices, np.ones(batch_size, np.float32))

    def state_dict(self):
        state = {
            "version": 2,
            "capacity": self.capacity,
            "cursor": self.cursor,
            "size": self.size,
            "rng": self.rng.bit_generator.state,
        }
        if self.size:
            # Slice before wrapping: torch.save serializes the underlying tensor storage.
            # These views contain only the used prefix, with no pickle copy of frame bytes.
            for name in ("frame_ids", "actions", "rewards", "discounts"):
                state[name] = torch.from_numpy(getattr(self, name)[: self.size])
            state["frames"] = torch.from_numpy(self.planes[: self.used])
            state["fingerprints"] = torch.from_numpy(self.fingerprints[: self.used])
            state["free_slots"] = torch.tensor(self.free, dtype=torch.int32)
        return state

    def load_state_dict(self, state):
        ReplayBuffer.__init__(self, state["capacity"])
        if "rows" in state:
            # Old checkpoints contain physical ring slots, including when cursor wrapped.
            def stack(frames):
                return np.frombuffer(b"".join(frames), np.uint8).reshape(
                    -1, *state["frame_shape"]
                )

            for current, following, action, reward, discount in state["rows"]:
                ReplayBuffer.add(
                    self,
                    Transition(
                        stack(current), action, reward, stack(following), discount
                    ),
                )
        elif state.get("version") != 2:
            raise ValueError("unsupported replay checkpoint version")
        elif state["size"]:
            ids = np.asarray(state["frame_ids"])
            planes = np.asarray(state["frames"])
            self._allocate((ids.shape[-1], *planes.shape[1:]))
            self.size = len(ids)
            while len(self.planes) < len(planes):
                self._grow()
            self.used = len(planes)
            self.planes[: self.used] = planes
            self.fingerprints[: self.used] = state["fingerprints"]
            for name in ("frame_ids", "actions", "rewards", "discounts"):
                getattr(self, name)[: self.size] = state[name]
            self.references[: self.used] = np.bincount(ids.ravel(), minlength=self.used)
            for slot in range(self.used):
                if self.references[slot]:
                    self.buckets.setdefault(int(self.fingerprints[slot]), []).append(
                        slot
                    )
            self.free = state["free_slots"].tolist()
        self.cursor = state["cursor"]
        self.rng.bit_generator.state = state["rng"]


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
        indices = self.tree.find_many(masses)
        priorities = self.tree.sums[self.tree.leaves + indices]
        weights = (priorities / self.tree.minima[1]) ** (-beta)
        return self._batch(indices, weights.astype(np.float32))

    def state_dict(self):
        return dict(
            super().state_dict(),
            alpha=self.alpha,
            epsilon=self.epsilon,
            max_priority=self.max_priority,
            sums=torch.from_numpy(self.tree.sums),
            minima=torch.from_numpy(self.tree.minima),
        )

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.alpha, self.epsilon, self.max_priority = (
            state[k] for k in ("alpha", "epsilon", "max_priority")
        )
        self.tree = SumTree(self.capacity)
        self.tree.sums[:] = state["sums"]
        self.tree.minima[:] = state["minima"]
