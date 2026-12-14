# Copyright (c) PyPTO Contributors.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Import identity for the in-tree A3 model package (model is the source of truth).

The previous revision of this adapter pinned an external ``a3-pypto-lib``
checkout (commit ``cabe2276``) and imported its kernel modules through a
private namespace. That checkout used the retired kernel ABI (FP32 Engram
scales, no F8_E8M0, INT8-only attention) and cannot load the ModelScope 1017
checkpoint. The in-tree ``models/deepseek_v4_1_flash_a3`` package is the
paired source of truth now: serving imports it through the normal package
path and validates identity by the model-owned layout version, exactly as
``serving.api`` / ``serving.runtime`` already do.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

MODEL_PACKAGE = "models.deepseek_v4_1_flash_a3"

# Resolved lazily because importing the model package binds the process-wide
# topology (models.deepseek_v4_1_flash_a3.topology.configure).


def _repo_root() -> Path:
    """The repository root that owns both serving/ and models/."""
    return Path(__file__).resolve().parents[2]


class BaselineUnavailable(RuntimeError):
    """The selected model cannot supply the requested execution contract."""


@dataclass(frozen=True)
class KernelSource:
    """The in-tree model package as the resident kernel source."""

    root: Path
    package: str

    @classmethod
    def resolve(cls, root: str | Path | None = None) -> KernelSource:
        path = Path(root).expanduser().resolve() if root else _repo_root() / "models" / "deepseek_v4_1_flash_a3"
        if not (path / "config.py").is_file():
            path = _repo_root() / "models" / "deepseek_v4_1_flash_a3"
        if not (path / "config.py").is_file():
            raise ValueError(f"A3 model package not found: {path}")
        package = _package_for(path)
        return cls(path, package)

    @property
    def directory(self) -> Path:
        return self.root

    def module(self, name: str):
        """Import one model submodule through the normal package path."""
        if not name.isidentifier():
            raise ValueError("Require one kernel module name")
        return import_module(f"{self.package}.{name}")

    # -- Model-owned capacities. Names follow the model constants, not the old lib. --

    @property
    def config(self):
        return self.module("config")

    @property
    def topology(self):
        return self.module("topology")

    def integer_constant(self, module: str, name: str) -> int:
        """Read a positive integer constant from a model module by name.

        Old-lib compatibility shim: PAGE_ROWS maps to the model's BLOCK_SIZE.
        """
        aliases = {"PAGE_ROWS": "BLOCK_SIZE"}
        target = aliases.get(name, name)
        value = getattr(self.module(module), target, None)
        if type(value) is not int or value <= 0:
            # Prefill capacity lives on the model config object.
            if module == "prefill_prepare":
                raise ValueError(f"Missing positive kernel capacity {module}.{name}")
            value = getattr(self.config, target, None)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Missing positive kernel capacity {module}.{name}")
        return value

    def network_capacity(self) -> int:
        """Per-DP prefill dispatch capacity owned by the model."""
        return self.config.PREFILL_MAX_TOKENS

    def layer_plan(self) -> tuple[dict, ...]:
        C = self.config
        return tuple(dict(physical_layer=layer, ratio=int(C.FLASH.compress_ratios[layer]),
                          kv_write=layer in C.FLASH.kv_source_layer_ids)
                     for layer in range(C.FLASH.num_hidden_layers))

    def supported_topology(self):
        tp, dp, ep = self.topology.current()
        return dict(dp=dp, tp=tp, ep=ep, pp=1, pcp=1, dcp=1)

    def audit(self) -> dict:
        generation = self.module("generation")
        replay = self.module("replay")
        ready = (hasattr(generation, "open_resident_graphs")
                 and hasattr(replay, "run_request")
                 and hasattr(replay, "reset_caches"))
        return {
            "model_package": self.package,
            "kernel_directory": str(self.directory),
            "weight_layout": self.config.WEIGHT_LAYOUT_VERSION,
            "cache_layout": self.config.CACHE_LAYOUT_VERSION,
            "resident_entry": "generation.open_resident_graphs",
            "replay_entry": "replay.run_request",
            "reset_entry": "replay.reset_caches",
            "generation_ready": ready,
            "supported_topology": self.supported_topology(),
            "context_limit": self.config.FLASH.max_position_embeddings,
            "prefill_dispatch_tokens_per_dp": self.network_capacity(),
            "max_batch_per_dp": self.config.MAX_BATCH_PER_DP,
            "resource_contract": "one service resident static bank; per-request native cache pools",
        }

    def require_generation(self) -> None:
        if not self.audit()["generation_ready"]:
            raise BaselineUnavailable("A3 model package lacks open_resident_graphs/run_request")


def _package_for(path: Path) -> str:
    """Find the dotted package name for a model directory inside the repo."""
    parts = path.resolve().parts
    root_parts = _repo_root().resolve().parts
    if parts[:len(root_parts)] != root_parts:
        raise ValueError(f"A3 model directory is outside the serving repository: {path}")
    relative = parts[len(root_parts):]
    return ".".join(relative)


def integration_identity():
    """Record installed adapter bytes and its source commit when Git is available."""
    import subprocess

    directory = Path(__file__).resolve().parent
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(directory.glob("*.py"))}
    root = directory.parents[1]
    try:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain",
                                              "--untracked-files=no"], text=True))
    except subprocess.CalledProcessError:
        commit, dirty = None, None
    result = dict(commit=commit, tracked_dirty=dirty, adapter_files_sha256=files)
    try:
        model = KernelSource.resolve()
        audit = model.audit()
        result.update(model_weight_layout=audit["weight_layout"],
                      model_cache_layout=audit["cache_layout"],
                      model_generation_ready=audit["generation_ready"])
    except Exception:  # pragma: no cover - identity capture must never fail the run
        result.update(model_weight_layout=None)
    return result
