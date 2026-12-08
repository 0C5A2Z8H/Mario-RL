import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts import plot_curves as plots


def test_train_smoothing_precedes_equal_seed_aggregation():
    # Uneven logging would change the mean if rolling windows mixed seeds.
    data = pd.DataFrame(
        {
            "step": [10, 20, 30, 10, 30],
            "seed": [1, 1, 1, 2, 2],
            "run_id": ["main_ppo"] * 5,
            "entropy": [0, 4, 8, 100, 80],
            "wall_seconds": [1, 2, 3, 1, 3],
        }
    )
    fig, ax = plt.subplots()
    try:
        plots.curves(ax, data, ["main_ppo"], "entropy", "Entropy", window=2)
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [50, 2, 48])
        assert ax.lines[0].get_marker() == "None"
    finally:
        plt.close(fig)


def test_q_bias_uses_paired_eval_rows_and_shared_axes():
    names = plots.DQN
    online = pd.DataFrame(
        {
            "run_id": names,
            "step": [10] * 3,
            "seed": [0] * 3,
            "predicted_mean_q": [3, 4, 5],
            "empirical_mc_return": [1, 5, 2],
            "wall_seconds": [1] * 3,
        }
    )
    train = online.assign(td_loss=1.0)
    fig = plots.q_diagnostics(online, train, train_window=5)
    try:
        for idx in range(3):
            q, mc = fig.axes[idx].lines
            assert q.get_ydata()[0] == online.predicted_mean_q[idx]
            assert mc.get_ydata()[0] == online.empirical_mc_return[idx]
            assert q.get_linestyle() == "-" and mc.get_linestyle() == "--"
        assert [line.get_ydata()[0] for line in fig.axes[3].lines[:3]] == [2, -1, 3]
    finally:
        plt.close(fig)


def test_saliency_rows_pair_backbones_and_stages(monkeypatch):
    from types import SimpleNamespace

    def traverse(model, cfg, stage, *, on_decision, **options):
        for x in (40, 472, 1180, 2102):
            on_decision(SimpleNamespace(x_pos=x))

    monkeypatch.setattr(plots, "episode", traverse)
    monkeypatch.setattr(plots, "checkpoint", lambda root, run: run)
    monkeypatch.setattr(plots, "load_policy", lambda run: (run, {}, None))
    rows = plots.saliency_rows(".", max_steps=8)
    assert [(model, d.x_pos) for _, model, d in rows] == [
        (model, x) for model in plots.MULTI for x in (472, 1180, 2102)
    ]
    for (label, _, _), stage in zip(rows, ["1-1", "1-3", "1-4"] * 2, strict=True):
        assert stage in label
