"""Synchronous batches with spawn isolation and explicit final observations."""

import os
import traceback
from contextlib import contextmanager, suppress
from multiprocessing import get_context
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
from weakref import finalize

import numpy as np


def _transition(env, action):
    obs, reward, term, trunc, info = env.step(action)
    if term or trunc:
        # The environment may reuse its backing frame on reset.
        final, terminal = info, obs.copy()
        obs, reset_info = env.reset()
        info = dict(
            final,
            final_info=final,
            terminal_observation=terminal,
            reset_info=reset_info,
        )
    return obs, reward, term, trunc, info


def _batch(transitions, stack):
    obs, rewards, terms, truncs, infos = zip(*transitions, strict=True)
    return (
        stack(obs),
        np.asarray(rewards, np.float32),
        np.asarray(terms, bool),
        np.asarray(truncs, bool),
        list(infos),
    )


def _dispatch(env, command, value):
    if command == "reset":
        return env.reset(seed=value)
    if command == "step":
        return _transition(env, value)
    if command == "reset_with_options":
        seed, options = value
        return env.reset(seed=seed, options=options)
    if command == "step_once":
        return env.step(value)
    if command == "snapshot":
        return env.state_dict()
    if command == "restore":
        return env.load_state_dict(value)
    raise ValueError(f"unknown vector command {command!r}")


def _publish(frames, bank, command, result):
    """Write pixels before acknowledging the operation over the control pipe."""
    obs = result if command == "restore" else result[0]
    if obs.shape != frames[bank].shape or obs.dtype != frames.dtype:
        raise ValueError("shared observation shape or dtype changed")
    frames[bank] = obs
    if command == "restore":
        return None
    if command == "step" and "terminal_observation" in result[-1]:
        frames[-1] = result[-1].pop("terminal_observation")
    return result[1:]


def _worker(conn, make):
    env = shm = frames = None
    try:
        import cv2
        import torch

        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        env = make()
        space = getattr(env, "observation_space", None)
        spec = (space.shape, space.dtype) if space is not None else None
        conn.send((True, spec))
        while True:
            command, value = conn.recv()
            if command == "close":
                break
            if command == "attach":
                name, shape, dtype, slot = value
                shm = SharedMemory(name=name)
                frames = np.ndarray(shape, dtype, buffer=shm.buf)[:, slot]
                reply = None
            elif isinstance(command, tuple):
                command, bank = command
                reply = _publish(frames, bank, command, _dispatch(env, command, value))
            else:
                reply = _dispatch(env, command, value)
            conn.send((True, reply))
    except EOFError:
        pass
    except Exception:  # noqa: BLE001 - propagate arbitrary worker failures to the parent
        with suppress(OSError):
            conn.send((False, traceback.format_exc()))
    finally:
        if shm is not None:
            del frames
            shm.close()
        if env is not None:
            env.close()
        conn.close()


@contextmanager
def _worker_environment():
    # spawn can import the trainer's main module before entering _worker.
    overrides = {
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    saved = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


class _VecEnv:
    _stack = staticmethod(np.stack)

    def __init__(self, count, seed=None):
        if count <= 0:
            raise ValueError("at least one environment is required")
        self.num_envs, self.initial_seed = count, seed
        self.waiting = False

    def _request(self, command, values):
        if self.waiting:
            raise RuntimeError("step_wait() required before another vector request")
        if len(values) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} values, got {len(values)}")
        self._send(command, values)

    def reset(self, seed=None):
        seed = self.initial_seed if seed is None else seed
        self.initial_seed = None
        self._request(
            "reset", [None if seed is None else seed + i for i in range(self.num_envs)]
        )
        obs, infos = zip(*self._receive(), strict=True)
        return self._stack(obs), list(infos)

    def step_async(self, actions):
        self._request("step", actions)
        self.waiting = True

    def step_wait(self):
        if not self.waiting:
            raise RuntimeError("call step_async() first")
        self.waiting = False
        return _batch(self._receive(), self._stack)

    def step(self, actions):
        self.step_async(actions)
        return self.step_wait()

    def _selected(self, command, items):
        """Operate only on named slots, in request order, without auto-reset."""
        if self.waiting:
            raise RuntimeError("step_wait() required before another vector request")
        slots = list(items)
        if any(i < 0 or i >= self.num_envs for i in slots):
            raise IndexError("slot outside vector environment")
        self._send(command, items.values(), slots)
        return dict(zip(slots, self._receive(slots), strict=True))

    def reset_selected(self, seeds, options=None):
        return self._selected(
            "reset_with_options",
            {slot: (seed, options) for slot, seed in seeds.items()},
        )

    def step_selected(self, actions):
        return self._selected("step_once", actions)

    def state_dict(self):
        self._request("snapshot", [None] * self.num_envs)
        return self._receive()

    def load_state_dict(self, state):
        self.initial_seed = None
        self._request("restore", state)
        return self._stack(self._receive())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class DummyVecEnv(_VecEnv):
    def __init__(self, makers, seed=None):
        super().__init__(len(makers), seed)
        self.envs = [make() for make in makers]

    def _send(self, command, values, slots=None):
        slots = range(self.num_envs) if slots is None else slots
        self.pending = [
            _dispatch(self.envs[i], command, val)
            for i, val in zip(slots, values, strict=True)
        ]

    def _receive(self, slots=None):
        return self.pending

    def close(self):
        for env in self.envs:
            env.close()
        self.envs.clear()


class SubprocVecEnv(_VecEnv):
    def __init__(self, makers, seed=None):
        super().__init__(len(makers), seed)
        ctx = get_context("spawn")
        self.parents, self.processes = [], []
        try:
            with _worker_environment():
                for make in makers:
                    parent, child = ctx.Pipe()
                    proc = ctx.Process(target=_worker, args=(child, make), daemon=True)
                    proc.start()
                    child.close()
                    self.parents.append(parent)
                    self.processes.append(proc)
            self._specs = self._receive()  # surface import/constructor failures
        except BaseException:
            self.close()
            raise

    def _send(self, command, values, slots=None):
        slots = range(self.num_envs) if slots is None else slots
        for i, val in zip(slots, values, strict=True):
            self.parents[i].send((command, val))

    def _receive(self, slots=None):
        parents = self.parents if slots is None else [self.parents[i] for i in slots]
        replies = {}
        pending = set(parents)
        while pending:
            for conn in wait(pending):
                try:
                    ok, value = conn.recv()
                except (ConnectionResetError, EOFError) as exc:
                    raise RuntimeError("NES worker exited before replying") from exc
                if not ok:
                    raise RuntimeError(f"NES worker failed:\n{value}")
                replies[conn] = value
                pending.remove(conn)
        return [replies[conn] for conn in parents]

    def close(self):
        for conn in self.parents:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
            conn.close()
        for proc in self.processes:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.terminate()
                proc.join()
        self.parents.clear()
        self.processes.clear()


class SharedMemoryVecEnv(SubprocVecEnv):
    """Spawn workers with shared observation batches and pipe-only control messages.

    Three banks preserve rollout start, current and next observations. If callers
    retain all three, a scratch bank yields an owned copy. A terminal bank is copied
    only on boundaries. No caller ever sees a later step mutate an old array.
    """

    _SCRATCH = 3
    _TERMINAL = 4

    def __init__(self, makers, seed=None):
        self.shm = self._command = self._bank = None
        self._leased = set()
        self._closed = False
        self._unlinked = False
        super().__init__(makers, seed)
        try:
            if self._specs[0] is not None:
                if any(spec != self._specs[0] for spec in self._specs):
                    raise ValueError("inconsistent worker observation spaces")
                self._attach(*self._specs[0])
        except BaseException:
            self.close()
            raise

    def _attach(self, shape, dtype):
        self._shape = (self.num_envs, *shape)
        self._dtype = np.dtype(dtype)
        if self._dtype.hasobject:
            raise ValueError("shared observations must have a numeric dtype")
        self._stride = int(np.prod(self._shape)) * self._dtype.itemsize
        banks = self._TERMINAL + 1
        self.shm = SharedMemory(create=True, size=banks * self._stride)
        spec = (self.shm.name, (banks, *self._shape), self._dtype)
        super()._send("attach", [(*spec, i) for i in range(self.num_envs)])
        super()._receive()
        if os.name == "posix":
            # All handles are open. Removing the name now also covers an
            # uncatchable process-group kill during training.
            self.shm.unlink()
            self._unlinked = True

    def _send(self, command, values, slots=None):
        self._command = command
        self._bank = None
        if self.shm is not None and command != "snapshot":
            self._bank = next(
                (b for b in range(self._SCRATCH) if b not in self._leased),
                self._SCRATCH,
            )
            command = (command, self._bank)
        super()._send(command, values, slots)

    def _view(self, bank):
        return np.ndarray(self._shape, self._dtype, self.shm.buf, bank * self._stride)

    def _receive(self, slots=None):
        replies = super()._receive(slots)
        command = self._command
        if not replies or command in (None, "snapshot"):
            return replies
        if self.shm is None:
            # Factories without observation_space (e.g. EvaluationEnv) reveal
            # the shape on their first real observation.
            obs = replies[0] if command == "restore" else replies[0][0]
            self._attach(obs.shape, obs.dtype)
            return replies
        batch = self._view(self._bank)
        if self._bank == self._SCRATCH:
            batch = batch.copy()
        else:
            self._leased.add(self._bank)
            finalize(batch, self._release, self._bank)
        if command == "restore":
            return list(batch)
        slots = range(self.num_envs) if slots is None else slots
        results = []
        for slot, reply in zip(slots, replies, strict=True):
            if command == "step" and (reply[1] or reply[2]):
                reply[-1]["terminal_observation"] = self._view(self._TERMINAL)[
                    slot
                ].copy()
            results.append((batch[slot], *reply))
        return results

    def _stack(self, observations):
        # Each row is already a slice of the same contiguous (N, C, H, W) array.
        return (
            observations[0].base if self._bank is not None else np.stack(observations)
        )

    def _release(self, bank):
        self._leased.remove(bank)
        if self._closed and not self._leased:
            self.shm.close()

    def close(self):
        if self._closed:
            return
        super().close()
        self._closed = True
        if self.shm is not None:
            if not self._unlinked:
                self.shm.unlink()
            # A live NumPy view still needs its mapping after unlink.
            if not self._leased:
                self.shm.close()
