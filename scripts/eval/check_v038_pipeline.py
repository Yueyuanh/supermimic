"""Check real V038 observations and rewards against differentiable synthesis."""

import argparse
import json
from pathlib import Path

import mjlab.tasks  # noqa: F401
import torch
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_world_model
from supermimic.scripts.train_utils import create_env

TASK = "Mjlab-Tracking-Flat-Pikachu-V038-SuperMimic-GenCoord"


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--motion", required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  cfg = load_env_cfg(TASK)
  cfg.seed = 42
  cfg.commands["motion"].motion_file = args.motion
  env = create_env(cfg, 4, "cuda:0")
  rcfg = SuperMimicRunnerCfg(actor_obs="proprio", dynamics_hidden_dims=(64, 64))
  wm = build_world_model(rcfg, env, "cuda:0")
  errors = []
  sensor_errors = []
  for i in range(30):
    actions = (
      torch.zeros(4, 23, device="cuda:0")
      if i < 15
      else torch.rand(4, 23, device="cuda:0") * 0.2 - 0.1
    )
    obs, rew, _, _ = env.step(actions)
    assert all(torch.isfinite(v).all() for v in obs.values())
    rep = wm.representation
    full = obs["full_state"]
    state = rep.represent(full)
    aux = rep.extract_aux_state(full)
    joints = rep.joint_state(state)
    sensor = rep.compute_actor_sensor(
      state,
      wm.sim_context.read(env.unwrapped),
      aux_state=aux,
      joint_state=joints,
      last_action=env.unwrapped.action_manager.action,
    )
    sensor_errors.append((sensor - obs["actor"]).abs().max().item())
    command = env.unwrapped.command_manager.get_term("motion")
    reference = command.motion.body_state(command.time_steps)
    predicted = rep.compute_wm_reward_from_reference(
      state,
      aux,
      joints,
      env.unwrapped.action_manager.action,
      env.unwrapped.action_manager.prev_action,
      *reference,
    )
    actual = sum(
      term.weight * term.func(env.unwrapped, **term.params) * env.unwrapped.step_dt
      for term in cfg.rewards.values()
    )
    errors.append((predicted - actual).abs().max().item())
  result = {
    "task_id": TASK,
    "num_envs": 4,
    "zero_steps": 15,
    "random_steps": 15,
    "finite": True,
    "sensor_max_abs_error": max(sensor_errors),
    "reward_max_abs_error": max(errors),
    "shapes": {k: list(v.shape) for k, v in obs.items()},
  }
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(result, indent=2) + "\n")
  print(result, flush=True)
  assert max(sensor_errors) < 1e-4
  assert max(errors) < 1e-4
  env.close()


if __name__ == "__main__":
  main()
