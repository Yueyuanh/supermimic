"""Local run metadata and effective configurations."""

import importlib.metadata
import json
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from mjlab.utils.os import dump_yaml


def git(*args, cwd=None):
  return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def prepare_run(args, task_id):
  root = Path(args.run_dir).resolve()
  if (root / "config/run.json").exists() and not args.runner.resume_checkpoint:
    raise FileExistsError(f"Run already exists: {root}")
  for name in [
    "config",
    "checkpoints",
    "tensorboard",
    "metrics",
    "report",
    "evaluation/video",
    "exports",
  ]:
    (root / name).mkdir(parents=True, exist_ok=True)
  args.runner.log_dir = str(root)
  args.env.scene.num_envs = args.num_envs
  dump_yaml(root / "config/env.yaml", asdict(args.env))
  dump_yaml(root / "config/agent.yaml", asdict(args.runner))
  (root / "config/runner.json").write_text(
    json.dumps({"runner_cfg": asdict(args.runner)}, indent=2) + "\n"
  )
  import mjlab

  dependency_root = Path(mjlab.__file__).resolve().parents[2]
  files = args.env.commands["motion"].motion_file
  files = [files] if isinstance(files, str) else files
  import glob
  import hashlib

  inputs = {
    str(Path(p).resolve()): hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for pattern in files
    for p in glob.glob(pattern)
  }
  meta = {
    "schema_version": 1,
    "task_id": task_id,
    "run_id": root.name,
    "stage": root.parent.name,
    "branch": git("branch", "--show-current"),
    "code_commit": git("rev-parse", "HEAD"),
    "base_commit": args.base_commit,
    "dirty": bool(git("status", "--porcelain")),
    "spec_read": args.spec_read,
    "seed": args.env.seed,
    "num_envs": args.num_envs,
    "target_iterations": args.runner.max_iterations,
    "iteration_semantics": "total collection steps, zero-based checkpoint iteration",
    "command": sys.argv,
    "started_at": datetime.now(timezone.utc).isoformat(),
    "status": "running",
    "python": platform.python_version(),
    "packages": {
      name: importlib.metadata.version(name)
      for name in ["torch", "mujoco-core", "mujoco-warp", "warp-lang"]
    },
    "torch_cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    "dependency_commit": git("rev-parse", "HEAD", cwd=dependency_root),
    "dependency_dirty": bool(git("status", "--porcelain", cwd=dependency_root)),
    "motion_sha256": inputs,
    "resume_checkpoint": args.runner.resume_checkpoint,
    "resume_semantics": "learners, optimizers, normalizers and sampler statistics restored; replay/simulation reset",
    "evaluation_status": "pending",
    "onnx_export": False,
  }
  if root.parent.name in ("3-pilot", "4-full"):
    if meta["dirty"] or meta["dependency_dirty"]:
      raise RuntimeError("Pilot/full requires clean source checkouts")
    remote = git("ls-remote", "origin", "refs/heads/" + meta["branch"]).split()[0]
    if remote != meta["code_commit"]:
      raise RuntimeError("Origin branch SHA differs from local training code")
    meta["remote_sha"] = remote
  if args.runner.resume_checkpoint:
    parent = Path(args.runner.resume_checkpoint)
    meta["parent_checkpoint_sha256"] = hashlib.sha256(parent.read_bytes()).hexdigest()
    previous = root / "config/run.json"
    if previous.exists():
      meta["continuations"] = json.loads(previous.read_text()).get(
        "continuations", []
      ) + [json.loads(previous.read_text())]
  (root / "config/run.json").write_text(json.dumps(meta, indent=2) + "\n")
  (root / "README.md").write_text(
    f"# {root.name}\n\nTask: `{task_id}`\n\nStatus: running; independent evaluation pending.\n\nSee config/run.json for source, motion hashes and exact invocation.\n\nNo policy video or evaluation curves generated yet.\n"
  )
  return root, meta


def finish_run(root, meta, runner, error=None):
  meta["status"] = "interrupted" if error is not None else "completed"
  meta["ended_at"] = datetime.now(timezone.utc).isoformat()
  meta["exit_code"] = 1 if error is not None else 0
  meta["start_iteration"] = getattr(runner, "start_iteration", 0)
  meta["last_checkpoint_iteration"] = getattr(runner, "last_iteration", -1)
  meta["updates_completed"] = meta["last_checkpoint_iteration"] + 1
  if hasattr(runner, "last_checkpoint"):
    path, digest = runner.last_checkpoint
    meta["final_checkpoint"] = str(path.relative_to(root))
    meta["final_checkpoint_sha256"] = digest
  if error is not None:
    meta["error_type"] = type(error).__name__
  (root / "config/run.json").write_text(json.dumps(meta, indent=2) + "\n")
  (root / "README.md").write_text(
    f"# {root.name}\n\nStatus: {meta['status']}; independent evaluation pending.\n\nTask: `{meta['task_id']}`\n\nSee config/run.json for source, data, checkpoint hashes and exact invocation.\n\nNo policy video or evaluation curves generated yet.\n"
  )
