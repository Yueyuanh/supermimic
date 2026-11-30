"""Render a kinematic reference, never presented as a trained rollout."""

import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from supermimic.tasks.pikachu_v038_env_cfg import transition_spec


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--motion", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  spec = transition_spec()
  spec.worldbody.add_geom(
    type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1], rgba=[0.22, 0.25, 0.28, 1]
  )
  spec.worldbody.add_light(pos=[0, -1, 3], dir=[0, 0, -1])
  spec.visual.global_.offwidth = 1280
  spec.visual.global_.offheight = 720
  model = spec.compile()
  data = mujoco.MjData(model)
  clip = np.load(args.motion)
  order = [
    clip["joint_names"].tolist().index(model.joint(i).name)
    for i in range(1, model.njnt)
  ]
  fps = int(clip["fps"])
  assert fps == 50
  n = min(len(clip["joint_pos"]), 1000)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  camera = mujoco.MjvCamera()
  camera.distance = 1.8
  camera.azimuth = 45
  camera.elevation = -15
  with mujoco.Renderer(model, height=720, width=1280) as renderer:
    with imageio.get_writer(
      args.output, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1
    ) as writer:
      for i in range(n):
        data.qpos[:3] = clip["root_pos_w"][i]
        data.qpos[3:7] = clip["root_quat_w"][i]
        data.qpos[7:] = clip["joint_pos"][i, order]
        mujoco.mj_forward(model, data)
        camera.lookat[:] = data.xpos[model.body("base_link").id] + [0, 0, 0.12]
        renderer.update_scene(data, camera=camera)
        writer.append_data(renderer.render())
  metadata = {
    "kind": "kinematic reference, no policy or dynamics validation",
    "motion_sha256": hashlib.sha256(args.motion.read_bytes()).hexdigest(),
    "video_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    "physics_dt_s": None,
    "decimation": None,
    "control_dt_s": 1 / fps,
    "requested_fps": fps,
    "effective_fps": fps,
    "total_control_steps": n,
    "total_video_frames": n,
    "duration_s": n / fps,
    "camera": {"azimuth": 45, "elevation": -15, "track": "base_link"},
    "frames": [
      {"video_frame": i, "sim_step": i, "sim_time_s": i / fps, "video_time_s": i / fps}
      for i in range(n)
    ],
  }
  args.output.with_suffix(".recording.json").write_text(
    json.dumps(metadata, indent=2) + "\n"
  )


if __name__ == "__main__":
  main()
