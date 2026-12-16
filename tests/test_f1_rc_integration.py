import numpy as np

from ub_rl import agents, harness
from ub_rl.agent_rc import RCF1Agent, RCF1Env


class ToyChecker:
    def __init__(self):
        self.mass = np.asarray([50.0, 60.0, 70.0])
        self.h = np.asarray([500.0, 600.0, 700.0])
        self.Wpl = np.asarray([1e9, 1.1e9, 1.2e9])
        self.sections = 0
        self.cat = ToyCatalog()

    def __len__(self):
        return 3

    def evaluate_context(self, ctx, indices):
        indices = np.atleast_1d(np.asarray(indices, dtype=int))
        u = np.asarray([[0.8] * 7 for _ in indices])
        return {"feasible": np.ones(len(indices), dtype=bool), "U": u}


class ToyCatalog:
    series = ["A", "B", "C"]
    columns = {"b": np.asarray([150.0, 160.0, 170.0]),
               "tw": np.asarray([6.0, 6.0, 6.0]), "tf": np.asarray([8.0, 8.0, 8.0])}

    def __getitem__(self, name):
        return self.columns[name]


def config():
    return harness.RunConfig.from_dict({
        "entry": "f1_rc", "seed": 11, "budget": 100,
        "checkpoints": [100], "budget_includes_eval": False,
        "eval_contexts": None, "eval_repair": True,
        "network": {"hidden": [8], "lr": 0.001},
        "f1": {"gamma": 1.0, "n": 1, "epsilon": 0.1, "alpha": 0.6,
               "beta_anneal_steps": 200000, "batch_size": 2,
               "replay_size": 32, "target_sync": 10},
        "rc": {"lambda_init": 1.0, "eta": 0.01, "cadence": 100},
    })


def test_f1_rc_parses_extra_config_and_uses_f1_environment_and_factory():
    cfg = config()
    assert cfg.extra["rc"] == {"lambda_init": 1.0, "eta": 0.01, "cadence": 100}
    env = harness.make_env("f1_rc", ToyChecker())
    assert isinstance(env, RCF1Env)
    assert isinstance(agents.harness.AGENTS["f1_rc"](cfg, env), RCF1Agent)


def test_f1_rc_requires_explicit_valid_rc_parameters():
    cfg = {
        "entry": "f1_rc", "seed": 0, "budget": 10, "checkpoints": [],
        "network": {"hidden": [4], "lr": .001},
        "f1": {"gamma": 1, "n": 1, "epsilon": .1, "alpha": .6,
               "beta_anneal_steps": 10, "batch_size": 1,
               "replay_size": 4, "target_sync": 1},
    }
    from pytest import raises
    with raises(ValueError, match="rc.lambda_init"):
        harness.RunConfig.from_dict(cfg)


def test_rc_checkpoint_state_round_trip_preserves_dual_state():
    cfg = config()
    first_env = harness.make_env("f1_rc", ToyChecker())
    first = agents.harness.AGENTS["f1_rc"](cfg, first_env)
    first.completed_episodes = 37
    first._block_costs = [0.1, 0.2]
    first.lambda_history = [1.001]
    first.mean_c_history = [0.1]
    first.lambda_value = 1.001
    state = first.checkpoint_state()
    second = agents.harness.AGENTS["f1_rc"](cfg, harness.make_env("f1_rc", ToyChecker()))
    second.load_state(state)
    assert second.lambda_value == first.lambda_value
    assert second.completed_episodes == 37
    assert second._block_costs == [0.1, 0.2]
    assert second.lambda_history == [1.001]
    assert second.mean_c_history == [0.1]


def test_rc_harness_uses_live_training_environment(tmp_path, monkeypatch, C):
    """Synthetic context, real agent/harness: reproduce CLI's separate construction."""
    from dataclasses import replace
    from ub_rl.baselines import CountingChecker
    from ub_rl.checker import Checker
    from ub_rl.context import Context

    ctx = Context(6.0, 3.0, 2.0, 3.0)
    monkeypatch.setattr(harness, "ContextStream", lambda seed: iter([(ctx, {}, 0)] * 3))
    cfg = replace(config(), budget=2, checkpoints=(2,), eval_contexts=[ctx])
    kc = CountingChecker(Checker(C))
    agent = agents.harness.AGENTS["f1_rc"](cfg, harness.make_env("f1_rc", kc))
    original_act = agent.act

    def accept(env):
        original_act(env)  # record the pre-transition observation
        return "accept"

    monkeypatch.setattr(agent, "act", accept)
    monkeypatch.setattr(agent, "greedy_act", lambda env: "accept")
    summary = harness.run(cfg, agent, kc, tmp_path / "run")
    assert summary["training_calls"] == 2
    assert agent.completed_episodes == 1  # second reset hits the exact budget
    assert len(agent.terminal_records) == 1
    assert agent.rc_env.ctx == ctx
    assert summary["eval_calls"] == 1
