import numpy as np
import pytest
import torch

from src.agents.a2c import a2c_update
from src.agents.dqn import dqn_update, td_targets
from src.agents.ppo import ppo_update
from src.models.actor_critic import ActorCriticNet
from src.models.cnn import ImpalaResNet, NatureCNN
from src.models.icm import ICMModule, IntrinsicRewardNormalizer
from src.models.q_network import DuelingQNetwork, QNetwork


@pytest.fixture(autouse=True)
def threads():
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(saved)


@pytest.mark.parametrize("kind,size", [(NatureCNN, 7), (ImpalaResNet, 11)])
def test_features_scale_and_cam_gradients(kind, size):
    encoder = kind()
    obs = torch.randint(256, (2, 4, 84, 84), dtype=torch.uint8)
    features = encoder.forward_features(obs)
    assert features.shape == (2, 512)
    activation = encoder.get_last_conv_activations()
    assert activation.shape[-2:] == (size, size)
    (grad,) = torch.autograd.grad(features.sum(), activation)
    assert grad.abs().sum() > 0
    torch.testing.assert_close(features, encoder(obs.float()))


def test_dueling_aggregation():
    model = DuelingQNetwork()
    obs = torch.randint(256, (2, 4, 84, 84), dtype=torch.uint8)
    x = model.encoder(obs)
    q = model(obs)
    torch.testing.assert_close(
        q.mean(1, keepdim=True), model.value(x), atol=1e-5, rtol=1e-5
    )


def test_double_q_selects_online_and_evaluates_target():
    online = torch.tensor([[4.0, 2.0], [4.0, 9.0]])
    target = torch.tensor([[5.0, 8.0], [8.0, 4.0]])
    rewards = torch.tensor([1.0, 3.0])
    discounts = torch.tensor([0.5, 0.0])
    torch.testing.assert_close(
        td_targets(rewards, discounts, online, target, True), torch.tensor([3.5, 3.0])
    )
    torch.testing.assert_close(
        td_targets(rewards, discounts, online, target, False), torch.tensor([5.0, 3.0])
    )


@pytest.mark.parametrize(
    "factory,double", [(QNetwork, False), (QNetwork, True), (DuelingQNetwork, True)]
)
def test_q_update_is_finite_and_target_frozen(factory, double):
    online, target = factory(), factory()
    optimizer = torch.optim.Adam(online.parameters())
    batch = {
        "obs": torch.randint(256, (4, 4, 84, 84)),
        "next_obs": torch.randint(256, (4, 4, 84, 84)),
        "actions": [0, 1, 2, 3],
        "rewards": [1.0, -2.0, 0.2, 3.0],
        "discounts": [0, 0.99, 0.97, 0.99],
        "weights": [1.0, 0.3, 0.4, 1.0],
    }
    before = next(online.parameters()).detach().clone()
    metrics, priorities = dqn_update(online, target, optimizer, batch, double_q=double)
    assert all(np.isfinite(list(metrics.values()))) and priorities.shape == (4,)
    assert not torch.equal(before, next(online.parameters()))
    assert all(p.grad is None for p in target.parameters())


@pytest.mark.parametrize("algo", ["a2c", "ppo", "icm"])
def test_policy_updates_and_diagnostics(algo):
    model = ActorCriticNet()
    obs = torch.randint(256, (8, 4, 84, 84), dtype=torch.uint8)
    with torch.no_grad():
        a, lp, _, v, probs = model.get_action_and_value(obs)
    assert torch.allclose(probs.sum(-1), torch.ones(8))
    advantage = torch.arange(8, dtype=torch.float32) - 2
    batch = {
        "obs": obs,
        "actions": a,
        "log_probs": lp,
        "values": v,
        "advantages": advantage,
        "returns": v + advantage,
        "next_obs": obs.flip(0),
    }
    optimizer = torch.optim.Adam(model.parameters(), lr=2.5e-4)
    before = model.actor.weight.detach().clone()
    if algo == "a2c":
        metrics = a2c_update(model, optimizer, batch)
    else:
        icm = ICMModule() if algo == "icm" else None
        opt = torch.optim.Adam(icm.parameters()) if icm else None
        metrics = ppo_update(
            model,
            optimizer,
            batch,
            num_epochs=2,
            num_minibatches=2,
            icm=icm,
            icm_optimizer=opt,
        )
        if icm:
            assert 0 <= metrics["icm/inverse_acc"] <= 1
            assert icm.intrinsic_reward(obs, obs.flip(0), a).shape == (8,)
            assert all(
                p.grad is not None and p.grad.isfinite().all() for p in icm.parameters()
            )
    assert all(np.isfinite(list(metrics.values())))
    assert not torch.equal(before, model.actor.weight)


def test_normalized_intrinsic_discount_history_and_resume():
    normalizer = IntrinsicRewardNormalizer(2, gamma=0.5)
    normalizer.update([2.0, 8.0], [False, True])
    np.testing.assert_array_equal(normalizer.returns, [2.0, 0.0])
    restored = IntrinsicRewardNormalizer(2, gamma=0.5)
    restored.load_state_dict(normalizer.state_dict())
    r = normalizer.update([1.0, 4.0], [False, False])
    np.testing.assert_array_equal(r, restored.update([1.0, 4.0], [False, False]))
    np.testing.assert_array_equal(normalizer.returns, [2.0, 4.0])


def test_a2c_reports_observed_policy_drift():
    model = ActorCriticNet()
    obs = torch.randint(256, (8, 4, 84, 84), dtype=torch.uint8)
    with torch.no_grad():
        actions, old_logp, _, values, _ = model.get_action_and_value(obs)
    returns = torch.arange(8, dtype=torch.float32)
    batch = {
        "obs": obs,
        "actions": actions,
        "log_probs": old_logp,
        "values": values,
        "advantages": returns - values,
        "returns": returns,
    }
    metrics = a2c_update(model, torch.optim.Adam(model.parameters(), lr=0.001), batch)
    with torch.no_grad():
        new_logp = model.get_action_and_value(obs, actions)[1]
        delta = new_logp - old_logp
        expected = (delta.expm1() - delta).mean().item()
    assert expected > 1.0e-8
    assert metrics["approx_kl"] == pytest.approx(expected, abs=1.0e-7)


def test_ppo_clips_surrogate_and_value_in_opposite_directions():
    from src.agents.ppo import ppo_objective

    model = ActorCriticNet()
    obs = torch.zeros(2, 4, 84, 84, dtype=torch.uint8)
    with torch.no_grad():
        actions, new_logp, _, _, _ = model.get_action_and_value(obs)
        model.critic.bias.fill_(2.0)
    ratios = torch.tensor([1.5, 0.5])
    batch = {
        "obs": obs,
        "actions": actions,
        "log_probs": new_logp - ratios.log(),
        "advantages": torch.tensor([1.0, -1.0]),
        "values": torch.zeros(2),
        "returns": torch.tensor([2.0, 2.0]),
    }
    metrics = ppo_objective(
        model, batch, clip_coef=0.15, clip_vloss=True, norm_adv=False
    )
    assert metrics["policy_loss"].item() == pytest.approx(
        -(1.15 - 0.85) / 2, abs=1.0e-6
    )
    assert metrics["value_loss"].item() == pytest.approx(0.5 * (2 - 0.15) ** 2)
    assert metrics["clip_fraction"].item() == 1
