"""V038 generalized-coordinate transition tracking."""

import math
from pathlib import Path

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.utils.spec_config import CollisionCfg

from supermimic.pikachu_v038 import (
  ARTICULATION,
  BIPED_INIT_STATE,
  POLICY_ACTION_JOINT_NAMES,
  get_spec,
)
from supermimic.tasks.env_cfgs import gencoord_env_cfg

BODY_NAMES = ("base_link",) + tuple(
  name.replace("_joint", "_link") for name in POLICY_ACTION_JOINT_NAMES
)
SUPPORT_GEOMS = r"^(left|right)_(foot[1-5]|elbow_link|arm_yaw_link)_collision$"
MOTION_DIR = Path(__file__).resolve().parents[3] / "data/pikachu_v038"


def transition_spec():
  spec = get_spec()
  spec.joint("tail_pitch_joint").range = [math.radians(-130), math.radians(15)]
  return spec


def pikachu_v038_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = gencoord_env_cfg(play=play)
  cfg.scene.entities = {
    "robot": EntityCfg(
      spec_fn=transition_spec,
      init_state=BIPED_INIT_STATE,
      articulation=ARTICULATION,
      collisions=(
        CollisionCfg(
          geom_names_expr=(r".*_collision",),
          contype=0,
          conaffinity=1,
          condim={SUPPORT_GEOMS: 3, ".*_collision": 1},
          priority={SUPPORT_GEOMS: 1, ".*": 0},
          friction={SUPPORT_GEOMS: (0.6,)},
        ),
      ),
    )
  }
  cfg.scene.sensors = ()
  action = cfg.actions["joint_pos"]
  action.actuator_names = POLICY_ACTION_JOINT_NAMES
  action.preserve_order = True
  action.scale = {".*": 0.5}
  motion = cfg.commands["motion"]
  motion.anchor_body_name = "base_link"
  motion.body_names = BODY_NAMES
  motion.motion_file = str(MOTION_DIR / "walk1_subject1.npz")
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = SUPPORT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.005, 0.005),
    1: (-0.005, 0.005),
    2: (-0.005, 0.005),
  }
  cfg.viewer.body_name = "base_link"
  cfg.viewer.distance = 1.2
  cfg.sim.nconmax = 70
  cfg.sim.njmax = 512
  cfg.sim.mujoco.iterations = 30
  if play:
    cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    cfg.events["base_com"].params["ranges"] = {i: (0.0, 0.0) for i in range(3)}
    cfg.events["foot_friction"].params["ranges"] = (0.6, 0.6)
    motion.joint_position_range = (0.0, 0.0)
  return cfg
