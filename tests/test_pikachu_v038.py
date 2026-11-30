"""V038 import, FK and sensor-contract regression checks."""

import hashlib
import json

import mujoco
import numpy as np
import torch
from mjlab.utils.forward_kinematics import ForwardKinematics

from supermimic.pikachu_v038 import ASSET_DIR, POLICY_ACTION_JOINT_NAMES
from supermimic.representations import GenCoordRepresentation
from supermimic.sim_context import EncoderBiasSpec, SimContext
from supermimic.tasks.pikachu_v038_env_cfg import (
  BODY_NAMES,
  pikachu_v038_env_cfg,
  transition_spec,
)


def test_asset_source_and_names():
  manifest = json.loads((ASSET_DIR / "source_manifest.json").read_text())
  for name, digest in manifest["files"].items():
    assert hashlib.sha256((ASSET_DIR / name).read_bytes()).hexdigest() == digest
  model = transition_spec().compile()
  assert (model.nq, model.nv, model.njnt, model.neq) == (30, 29, 24, 0)
  assert tuple(model.joint(i).name for i in range(1, 24)) == POLICY_ACTION_JOINT_NAMES
  assert len(set(BODY_NAMES)) == 24
  assert np.all(model.body_mass[1:] > 0)
  assert np.all(model.body_inertia[1:] > 0)
  assert model.joint("tail_pitch_joint").range[0] < -2.0
  cfg = pikachu_v038_env_cfg()
  assert cfg.actions["joint_pos"].actuator_names == POLICY_ACTION_JOINT_NAMES
  assert cfg.commands["motion"].anchor_body_name == "base_link"
  assert "encoder_bias" in cfg.events


def test_fk_matches_mujoco_and_has_gradients():
  model = transition_spec().compile()
  data = mujoco.MjData(model)
  data.qpos[:3] = [0.1, -0.2, 0.3]
  data.qpos[7:] = np.random.default_rng(42).uniform(-0.1, 0.1, 23)
  mujoco.mj_forward(model, data)
  ids = torch.arange(1, model.nbody)
  rows = torch.tensor([model.body(name).id - 1 for name in BODY_NAMES])
  fk = ForwardKinematics(model, ids, torch.tensor(model.jnt_qposadr[1:]), rows)
  root_pos = torch.tensor(data.qpos[:3], dtype=torch.float32).unsqueeze(0)
  root_quat = torch.tensor(data.qpos[3:7], dtype=torch.float32).unsqueeze(0)
  q = torch.tensor(data.qpos[7:], dtype=torch.float32).unsqueeze(0).requires_grad_()
  zeros = torch.zeros(1, 3)
  pos, _, _, _ = fk(root_pos, root_quat, q, zeros, zeros, torch.zeros_like(q))
  expected = torch.tensor(data.xpos[rows.numpy() + 1], dtype=torch.float32)
  torch.testing.assert_close(pos[0], expected, atol=1e-6, rtol=1e-5)
  pos.square().sum().backward()
  assert torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0


def test_gencoord_nonzero_encoder_bias():
  rep = GenCoordRepresentation(23, torch.zeros(23))
  spec = EncoderBiasSpec()
  spec.dim = 23
  context = SimContext([spec], [(-0.02, 0.02)] * 23)
  rep._encoder_bias = (slice(0, 23), context)
  state = torch.zeros(2, 59)
  state[:, 3] = 1
  state[:, 7:30] = 0.3
  represented = rep.represent(state)
  obs = rep.compute_wm_obs(
    represented, state[:, :7], rep.joint_state(represented), torch.full((2, 23), 0.5)
  )
  torch.testing.assert_close(obs[:, 6:29], torch.full((2, 23), 0.31))
