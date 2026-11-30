"""Resuming restores learner state without silently accepting a changed contract."""

from types import SimpleNamespace

import pytest
import torch

from supermimic.runners.checkpoints import load_checkpoint, save_checkpoint
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg


def make_runner():
  actor = torch.nn.Linear(2, 2)
  dynamics = torch.nn.Linear(2, 2)
  critic = torch.nn.Linear(2, 1)
  actor_opt = torch.optim.Adam(actor.parameters())
  wm_opt = torch.optim.Adam(dynamics.parameters())
  critic_opt = torch.optim.Adam(critic.parameters())
  for module, optimizer in [
    (actor, actor_opt),
    (dynamics, wm_opt),
    (critic, critic_opt),
  ]:
    module(torch.ones(1, 2)).sum().backward()
    optimizer.step()
  return SimpleNamespace(
    task_id="test",
    cfg=SuperMimicRunnerCfg(),
    device="cpu",
    _sampler=None,
    _wm=SimpleNamespace(
      bundle=lambda: {"dynamics": dynamics.state_dict()},
      load_bundle=lambda payload: dynamics.load_state_dict(payload["dynamics"]),
    ),
    policy_learner=SimpleNamespace(
      actor=actor,
      critic=critic,
      actor_optimizers=[actor_opt],
      critic_optimizers=[critic_opt],
    ),
    world_model_learner=SimpleNamespace(optimizers=[wm_opt]),
  )


def test_checkpoint_restores_parameters_optimizer_and_iteration(tmp_path):
  runner = make_runner()
  expected = runner.policy_learner.actor(torch.ones(1, 2)).detach().clone()
  path = tmp_path / "checkpoints/model_7.pt"
  assert len(save_checkpoint(runner, path, 7)) == 64
  fresh = make_runner()
  assert load_checkpoint(fresh, path) == 8
  torch.testing.assert_close(fresh.policy_learner.actor(torch.ones(1, 2)), expected)
  old = runner.policy_learner.actor_optimizers[0].state_dict()
  new = fresh.policy_learner.actor_optimizers[0].state_dict()
  torch.testing.assert_close(new["state"][0]["exp_avg"], old["state"][0]["exp_avg"])
  assert not path.with_suffix(".tmp").exists()
  fresh.cfg.actor_obs = "proprio"
  with pytest.raises(ValueError, match="semantics"):
    load_checkpoint(fresh, path)


def test_prepare_run_writes_effective_configuration(tmp_path, monkeypatch):
  from supermimic.runners import run_record
  from supermimic.scripts.train import TrainConfig

  monkeypatch.setattr(
    run_record,
    "git",
    lambda *args, **kwargs: "" if args[0] == "status" else "test-commit",
  )
  args = TrainConfig.from_task("Mjlab-Tracking-Flat-Pikachu-V038-SuperMimic-GenCoord")
  args.run_dir = str(tmp_path / "2-smoke" / "run")
  args.num_envs = 4
  root, metadata = run_record.prepare_run(args, "test")
  assert metadata["packages"]["mujoco-core"]
  assert (root / "config/env.yaml").exists()
  assert (root / "config/agent.yaml").exists()
  with pytest.raises(FileExistsError):
    run_record.prepare_run(args, "test")
