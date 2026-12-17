"""Resolve a local motion source and the configuration accompanying a checkpoint."""

import json
from pathlib import Path

from mjlab.tasks.tracking.mdp.commands import resolve_motion_file


def motions(source: str | list[str]) -> list[str]:
  inputs = source.split(",") if isinstance(source, str) else source
  paths = [
    Path(p).resolve() for item in inputs for p in resolve_motion_file(item.strip())
  ]
  if not paths or any(not p.exists() for p in paths):
    raise FileNotFoundError(f"Missing motion data: {source}")
  if any(p.is_dir() for p in paths) and len(paths) != 1:
    raise ValueError("Pass a single packed directory or a list of NPZ files")
  return [str(p) for p in paths]


def load_checkpoint(path: str, override: str | None):
  directory = Path(path).expanduser()
  config = json.loads((directory / "config.json").read_text())
  return directory, config, motions(override or config["motion_file"])
