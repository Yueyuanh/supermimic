"""Headless V038 calibration using GMR's calibration helpers, then two clips.

Run in the existing GMR interpreter through uv; GMR is an external source checkout.
"""

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--gmr-root", type=Path, required=True)
  parser.add_argument("--output", type=Path, default=Path("data/pikachu_v038"))
  parser.add_argument("--frames", type=int, default=180)
  parser.add_argument("--clips", nargs=2, default=["walk1_subject1", "dance1_subject1"])
  args = parser.parse_args()
  args.gmr_root = args.gmr_root.resolve()
  args.output.mkdir(parents=True, exist_ok=True)
  sys.path.insert(0, str(args.gmr_root))
  from general_motion_retargeting import GeneralMotionRetargeting
  from general_motion_retargeting.params import IK_CONFIG_DICT, ROBOT_XML_DICT
  from general_motion_retargeting.utils.lafan1 import load_bvh_file
  from ik_config_manager.utils.compute_offsets import (
    compute_position_offsets,
    compute_quaternion_offsets,
  )
  from ik_config_manager.utils.data_processor import align_robot_data, scale_human_data
  from ik_config_manager.utils.optimize_human_scale import optimize_human_scale_table

  repo = Path(__file__).resolve().parents[2]
  assets = repo / "src/supermimic/assets/pikachu_v038"
  xml = assets / "mjcf/pikachu_v038_train.xml"
  model = mujoco.MjModel.from_xml_path(str(xml))
  data = mujoco.MjData(model)
  joint_names = [model.joint(i).name for i in range(1, model.njnt)]
  body_names = [model.body(i).name for i in range(1, model.nbody)]
  assert model.nq == 30 and len(joint_names) == 23
  tpose_file = args.gmr_root / "ik_config_manager/TPOSE.bvh"
  tframes, height = load_bvh_file(str(tpose_file), format="lafan1")
  human = tframes[0]
  # Same facing as GMR's Pikachu T-pose, using this body's straight-leg zero.
  data.qpos[:3] = [
    0,
    0,
    json.loads((assets / "geometry.json").read_text())["stand_height"],
  ]
  data.qpos[3:7] = [2**-0.5, 0, 0, -(2**-0.5)]
  mujoco.mj_forward(model, data)
  tpose = data.qpos.copy()
  centers, rotations = data.xpos[1:].copy(), data.xmat[1:].reshape(-1, 3, 3).copy()
  mapping = {"base_link": ("Hips", 100, 10)}
  for side, cap in [("left", "Left"), ("right", "Right")]:
    mapping.update(
      {
        f"{side}_hip_yaw_link": (cap + "UpLeg", 2, 3),
        f"{side}_knee_link": (cap + "Leg", 10, 3),
        f"{side}_ankle_link": (cap + "FootMod", 60, 5),
        f"{side}_arm_roll_link": (cap + "Arm", 2, 2),
        f"{side}_elbow_link": (cap + "ForeArm", 10, 2),
      }
    )
  config = dict(
    robot_root_name="base_link",
    human_root_name="Hips",
    ground_height=0.0,
    human_height_assumption=height,
    use_ik_match_table1=True,
    use_ik_match_table2=False,
    human_scale_table={bone: 0.25 for bone, _, _ in mapping.values()},
    ik_match_table1={
      body: [bone, pw, rw, [0, 0, 0], [1, 0, 0, 0]]
      for body, (bone, pw, rw) in mapping.items()
    },
    ik_match_table2={},
  )
  scales = optimize_human_scale_table(
    human,
    centers,
    body_names,
    copy.deepcopy(config),
    human_root_name="Hips",
    bounds=(0.05, 2.0),
    max_iter=1000,
    plot_loss=False,
  )
  # Root translation cancels from the helper's relative-position objective.
  # Derive its absolute height scale from the calibrated robot, not that optimizer.
  scales["Hips"] = float(tpose[2] / human["Hips"][0][2])
  scaled = scale_human_data(human, "Hips", scales)
  quat_offsets, missing = compute_quaternion_offsets(
    scaled, centers, rotations, body_names, config
  )
  assert not missing
  aligned = align_robot_data(
    centers, centers[body_names.index("base_link")], scaled["Hips"][0]
  )
  pos_offsets, missing = compute_position_offsets(
    scaled, aligned, rotations, body_names, config, quat_offsets
  )
  assert not missing
  config["human_scale_table"] = scales
  for body, entry in config["ik_match_table1"].items():
    entry[3], entry[4] = pos_offsets[body], quat_offsets[body]
  config_path = args.output / "bvh_lafan1_to_pikachu_v038_auto.json"
  config_path.write_text(json.dumps(config, indent=2) + "\n")
  ROBOT_XML_DICT["pikachu_v038"] = xml
  IK_CONFIG_DICT["bvh_lafan1"]["pikachu_v038"] = config_path
  manifest = {
    "method": "GMR auto-calibration helpers + constrained mink IK",
    "gmr_commit": subprocess.check_output(
      ["git", "-C", str(args.gmr_root), "rev-parse", "HEAD"], text=True
    ).strip(),
    "tpose_sha256": sha(tpose_file),
    "robot_xml_sha256": sha(xml),
    "calibration_sha256": sha(config_path),
    "root_scale": scales["Hips"],
    "gmr_source_sha256": {
      str(p.relative_to(args.gmr_root)): sha(p)
      for p in [
        args.gmr_root / "general_motion_retargeting/motion_retarget.py",
        *sorted((args.gmr_root / "ik_config_manager/utils").glob("*.py")),
      ]
    },
    "root_scale_method": "robot straight-leg ground height / human T-pose root height",
    "joint_names": joint_names,
    "body_names": body_names,
    "clips": {},
  }
  for clip in args.clips:
    source = args.gmr_root / "motion_data/lafan1" / f"{clip}.bvh"
    frames, height = load_bvh_file(str(source), format="lafan1")
    frame_time = float(
      next(
        line.split(":")[1]
        for line in source.read_text().splitlines()
        if line.startswith("Frame Time:")
      )
    )
    frames = frames[: args.frames]
    retarget = GeneralMotionRetargeting(
      "bvh_lafan1", "pikachu_v038", height, verbose=False
    )
    retarget.configuration.update(tpose)
    # Settle the first target before recording to avoid an artificial initial jump.
    for _ in range(30):
      retarget.retarget(copy.deepcopy(frames[0]))
    poses = np.array([retarget.retarget(copy.deepcopy(f)) for f in frames])
    old_t = np.arange(len(poses)) * frame_time
    new_t = np.arange(int(np.floor(old_t[-1] * 50)) + 1) / 50
    result = np.empty((len(new_t), model.nq))
    for col in [0, 1, 2, *range(7, model.nq)]:
      result[:, col] = np.interp(new_t, old_t, poses[:, col])
    result[:, 3:7] = Slerp(old_t, Rotation.from_quat(poses[:, 3:7][:, [1, 2, 3, 0]]))(
      new_t
    ).as_quat()[:, [3, 0, 1, 2]]
    # Absolute per-frame grounding preserves foot swing while preventing mesh-floor penetration.
    floor_shift = []
    collision_ids = [i for i in range(model.ngeom) if model.geom_group[i] == 3]
    for pose in result:
      data.qpos[:] = pose
      mujoco.mj_forward(model, data)
      lowest = min(
        (
          data.geom_xpos[i, 2]
          + (
            model.mesh_vert[
              model.mesh_vertadr[model.geom_dataid[i]] : model.mesh_vertadr[
                model.geom_dataid[i]
              ]
              + model.mesh_vertnum[model.geom_dataid[i]]
            ]
            @ data.geom_xmat[i].reshape(3, 3).T
          )[:, 2].min()
        )
        for i in collision_ids
      )
      floor_shift.append(-lowest)
    result[:, 2] += floor_shift
    # Start the clip at a local horizontal origin; wxyz throughout.
    result[:, :2] -= result[0, :2]
    velocities = []
    for i in range(len(result)):
      a, b = max(0, i - 1), min(len(result) - 1, i + 1)
      vel = np.zeros(model.nv)
      mujoco.mj_differentiatePos(model, vel, (b - a) / 50, result[a], result[b])
      # MuJoCo free-joint angular velocity is local; loader expects world.
      vel[3:6] = Rotation.from_quat(result[i, 3:7][[1, 2, 3, 0]]).apply(vel[3:6])
      velocities.append(vel)
    velocities = np.array(velocities)
    limits = model.jnt_range[1:]
    violation = np.maximum(limits[:, 0] - result[:, 7:], 0) + np.maximum(
      result[:, 7:] - limits[:, 1], 0
    )
    assert np.isfinite(result).all() and np.isfinite(velocities).all()
    assert violation.max() < 1e-4, violation.max()
    path = args.output / f"{clip}.npz"
    np.savez_compressed(
      path,
      fps=np.float32(50),
      joint_names=np.array(joint_names),
      joint_pos=result[:, 7:].astype("f"),
      joint_vel=velocities[:, 6:].astype("f"),
      root_pos_w=result[:, :3].astype("f"),
      root_quat_w=result[:, 3:7].astype("f"),
      root_lin_vel_w=velocities[:, :3].astype("f"),
      root_ang_vel_w=velocities[:, 3:6].astype("f"),
    )
    manifest["clips"][clip] = {
      "source_sha256": sha(source),
      "output_sha256": sha(path),
      "source_frames": len(frames),
      "frames": len(result),
      "fps": 50,
      "duration_s": len(result) / 50,
      "joint_limit_violation_max_rad": float(violation.max()),
      "max_joint_speed_rad_s": float(np.abs(velocities[:, 6:]).max()),
      "ground_shift_range_m": [float(min(floor_shift)), float(max(floor_shift))],
      "transformations": [
        "linear position/joint + quaternion SLERP resampling to 50Hz",
        "per-frame collision-mesh minimum Z grounding; horizontal initial origin removed",
        "central differences; angular velocities converted from local to world",
      ],
    }
    print(clip, manifest["clips"][clip], flush=True)
  (args.output / "source_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
  )


if __name__ == "__main__":
  main()
