"""Atomic local checkpoints, including learner and normalization state."""

import hashlib
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch


def optimizer_groups(runner):
  return {
    "world_model": runner.world_model_learner.optimizers,
    "actor": runner.policy_learner.actor_optimizers,
    "critic": getattr(runner.policy_learner, "critic_optimizers", []),
  }


def save_checkpoint(runner, path: Path, step: int):
  critic = getattr(runner.policy_learner, "critic", None)
  sampler = runner._sampler
  payload = {
    "schema_version": 1,
    "task_id": runner.task_id,
    "iteration": step,
    "runner_cfg": asdict(runner.cfg),
    "world_model": runner._wm.bundle(),
    "actor": runner.policy_learner.actor.state_dict(),
    "critic": critic.state_dict() if critic is not None else None,
    "optimizers": {
      key: [o.state_dict() for o in group]
      for key, group in optimizer_groups(runner).items()
    },
    "rng": {
      "torch": torch.get_rng_state(),
      "numpy": np.random.get_state(),
      "python": random.getstate(),
      "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    },
    "sampler": {
      name: getattr(sampler, name).clone() for name in ("value", "count", "effort")
    }
    if sampler is not None
    else None,
    "resume_semantics": "Learners/optimizers/normalizers restored; simulation, replay and partial sampler window reset; recollect before learning.",
  }
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(".tmp")
  torch.save(payload, temporary)
  os.replace(temporary, path)
  return hashlib.sha256(path.read_bytes()).hexdigest()


def load_checkpoint(runner, path: Path):
  payload = torch.load(path, map_location=runner.device, weights_only=False)
  if payload["task_id"] != runner.task_id:
    raise ValueError("Checkpoint task differs from requested task")
  saved, current = payload["runner_cfg"], asdict(runner.cfg)
  allowed = {
    "log_dir",
    "resume_checkpoint",
    "max_iterations",
    "run_name",
    "save_interval",
    "log_interval",
    "wandb_project",
    "wandb_run_path",
  }
  if any(saved.get(k) != v for k, v in current.items() if k not in allowed):
    raise ValueError("Resume configuration changes training semantics")
  runner._wm.load_bundle(payload["world_model"])
  runner.policy_learner.actor.load_state_dict(payload["actor"])
  if payload["critic"] is not None:
    runner.policy_learner.critic.load_state_dict(payload["critic"])
  for key, group in optimizer_groups(runner).items():
    for optimizer, state in zip(group, payload["optimizers"][key], strict=True):
      optimizer.load_state_dict(state)
  if runner._sampler is not None and payload["sampler"] is not None:
    for name, value in payload["sampler"].items():
      getattr(runner._sampler, name).copy_(value)
    runner.motion_cmd.set_sampling_distribution(runner._sampler._distribution())
  rng = payload["rng"]
  torch.set_rng_state(rng["torch"].cpu())
  np.random.set_state(rng["numpy"])
  random.setstate(rng["python"])
  if rng["cuda"]:
    torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])
  return payload["iteration"] + 1
