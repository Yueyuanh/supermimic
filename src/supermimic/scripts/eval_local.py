"""Fixed-seed local checkpoint evaluation on one reference, with optional video."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import mjlab.tasks  # noqa: F401
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--motion", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--video", type=Path)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--zero-action", action="store_true")
  args = parser.parse_args()
  if args.output.exists():
    raise FileExistsError(args.output)
  device = "cuda:0"
  payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
  cfg = load_runner_cfg({"runner_cfg": payload["runner_cfg"]})
  if cfg.history_length != 1:
    raise ValueError("This evaluator requires history_length=1")
  env_cfg = load_env_cfg(payload["task_id"], play=True)
  env_cfg.seed = args.seed
  env_cfg.scene.num_envs = 1
  env_cfg.commands["motion"].motion_file = str(args.motion)
  env_cfg.commands["motion"].sampling_mode = "start"
  env_cfg.viewer.azimuth = 45
  env_cfg.viewer.elevation = -15
  env_cfg.viewer.distance = 1.8
  env_cfg.viewer.width = 1280
  env_cfg.viewer.height = 720
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(
      cfg=env_cfg, device=device, render_mode="rgb_array" if args.video else None
    )
  )
  wm = build_world_model(cfg, env, device)
  actor = build_actor(cfg, wm, device)
  actor.load_state_dict(payload["actor"])
  actor.eval()
  motion = env.unwrapped.command_manager.get_term("motion")
  obs = env.get_observations()
  rows = []
  writer = None
  if args.video:
    args.video.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
      args.video, fps=50, codec="libx264", pixelformat="yuv420p", macro_block_size=1
    )
  with torch.inference_mode():
    for step in range(min(motion.motion.time_step_total - 1, 1000)):
      full = obs["full_state"]
      aux = wm.representation.extract_aux_state(full)
      goals = {
        ts.name: ts.extract_training_goal(motion.motion, motion.time_steps, aux)
        for ts in actor.task_specs
      }
      inputs = build_actor_obs_td(goals, obs["actor"].unsqueeze(1))
      action = torch.zeros(1, 23, device=device) if args.zero_action else actor(inputs)
      row = {
        "step": step,
        "time_s": step * 0.02,
        "root_error_m": torch.linalg.vector_norm(
          motion.robot_anchor_pos_w - motion.anchor_pos_w
        ).item(),
        "joint_error_rad": (motion.robot_joint_pos - motion.joint_pos)
        .abs()
        .mean()
        .item(),
        "body_error_m": torch.linalg.vector_norm(
          motion.robot_body_pos_w - motion.body_pos_relative_w, dim=-1
        )
        .mean()
        .item(),
        "action_abs_max": action.abs().max().item(),
      }
      if writer:
        writer.append_data(env.unwrapped.render())
      obs, reward, done, _ = env.step(action)
      row["reward"] = reward.item()
      row["done"] = bool(done.item())
      rows.append(row)
      if row["done"]:
        break
  if writer:
    writer.close()
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with args.output.with_suffix(".csv").open("w") as f:
    writer_csv = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer_csv.writeheader()
    writer_csv.writerows(rows)
  summary = {
    "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    "motion_sha256": hashlib.sha256(args.motion.read_bytes()).hexdigest(),
    "task_id": payload["task_id"],
    "seed": args.seed,
    "deterministic": True,
    "num_envs": 1,
    "protocol": "clip start, nominal, 50Hz, stop at first termination or end; pre-step errors",
    "baseline_zero_action": args.zero_action,
    "steps": len(rows),
    "duration_s": len(rows) * 0.02,
    "mean_root_error_m": float(np.mean([r["root_error_m"] for r in rows])),
    "mean_joint_error_rad": float(np.mean([r["joint_error_rad"] for r in rows])),
    "mean_body_error_m": float(np.mean([r["body_error_m"] for r in rows])),
    "return": float(sum(r["reward"] for r in rows)),
    "terminated_early": rows[-1]["done"]
    and len(rows) < motion.motion.time_step_total - 1,
    "finite": all(np.isfinite(r["reward"]) for r in rows),
  }
  if args.video:
    summary["video_sha256"] = hashlib.sha256(args.video.read_bytes()).hexdigest()
    summary["video"] = str(args.video)
    args.output.with_suffix(".recording.json").write_text(
      json.dumps(
        {
          "physics_dt_s": 0.005,
          "decimation": 4,
          "control_dt_s": 0.02,
          "requested_fps": 50,
          "effective_fps": 50,
          "total_control_steps": len(rows),
          "total_video_frames": len(rows),
          "duration_s": len(rows) * 0.02,
          "camera": {"azimuth": 45, "elevation": -15, "track": "base_link"},
          "frames": [
            {
              "video_frame": i,
              "sim_step": i,
              "sim_time_s": i * 0.02,
              "video_time_s": i * 0.02,
            }
            for i in range(len(rows))
          ],
          **summary,
        },
        indent=2,
      )
      + "\n"
    )
  args.output.write_text(json.dumps(summary, indent=2) + "\n")
  print(summary, flush=True)
  env.close()


if __name__ == "__main__":
  main()
