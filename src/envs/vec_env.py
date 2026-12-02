"""Synchronous batches with spawn isolation and explicit final observations."""

import os
import traceback
from contextlib import contextmanager
from multiprocessing import get_context
from multiprocessing.connection import wait

import numpy as np


def _transition(env, action):
    obs, reward, term, trunc, info = env.step(action)
    if term or trunc:
        final, terminal = info, obs
        obs, reset_info = env.reset()
        info = dict(
            final,
            final_info=final,
            terminal_observation=terminal,
            reset_info=reset_info,
        )
    return obs, reward, term, trunc, info


def _batch(transitions):
    obs, rewards, terms, truncs, infos = zip(*transitions, strict=True)
    return (
        np.stack(obs),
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


def _worker(conn, make):
    env = None
    try:
        import cv2
        import torch

        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        env = make()
        conn.send((True, None))
        while True:
            command, value = conn.recv()
            if command == "close":
                break
            conn.send((True, _dispatch(env, command, value)))
    except EOFError:
        pass
    except Exception:  # noqa: BLE001 - propagate arbitrary worker failures to the parent
        conn.send((False, traceback.format_exc()))
    finally:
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
        return np.stack(obs), list(infos)

    def step_async(self, actions):
        self._request("step", actions)
        self.waiting = True

    def step_wait(self):
        if not self.waiting:
            raise RuntimeError("call step_async() first")
        self.waiting = False
        return _batch(self._receive())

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
        return np.stack(self._receive())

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
            self._receive()  # surfaces construction/import failures before reset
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
