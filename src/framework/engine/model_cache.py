"""
engine/model_cache.py — Hash-Based Model Checkpoint Cache
==========================================================
Avoids re-training identical model+config combinations by caching the
best model state_dict on disk.  Lookup is based on a hash of the full
``ExperimentConfig`` dict.

Design
------
- One ``.pt`` file per (config_hash, rep) pair in a flat cache dir.
- Saving wraps ``torch.save``; loading wraps ``torch.load``.
- The ``ExperimentLogger`` is automatically informed so it can record
  whether a run was loaded from cache.

Usage
-----
>>> from framework.engine.model_cache import ModelCache
>>> cache = ModelCache(cfg)
>>> key = cache.key(cfg, rep=0)
>>> if cache.has(key):
...     state = cache.load(key)
...     model.load_state_dict(state)
... else:
...     trainer.fit(model, ...)
...     cache.save(key, model.state_dict())
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from typing import Any, Dict, Optional

import torch

from framework.core.config import ExperimentConfig


def _config_hash(cfg: ExperimentConfig, extra: Optional[Dict[str, Any]] = None) -> str:
    """Stable, order-independent hash of the full config + optional extra dict."""
    d = cfg.to_dict()
    if extra:
        d["_extra"] = extra
    canonical = json.dumps(d, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:20]


class ModelCache:
    """Disk-backed cache for model state dicts.

    Parameters
    ----------
    cfg : ExperimentConfig | str
        Full config (cache_dir derived from logging config) or a path string.
    """

    def __init__(self, cfg: ExperimentConfig | str) -> None:
        if isinstance(cfg, str):
            self._cache_dir = cfg
        else:
            self._cache_dir = os.path.join(
                cfg.logging.output_root, ".model_cache"
            )

    def key(
        self,
        cfg: ExperimentConfig,
        rep: int = 0,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Compute cache key for a given config + repeat index."""
        h = _config_hash(cfg, extra)
        return f"{h}_rep{rep}"

    def _path(self, key: str) -> str:
        return os.path.join(self._cache_dir, f"{key}.pt")

    def has(self, key: str) -> bool:
        """Return True if a cached checkpoint exists for *key*."""
        return os.path.isfile(self._path(key))

    def load(self, key: str, map_location: str = "cpu") -> Dict[str, torch.Tensor]:
        """Load and return the cached state dict."""
        return torch.load(self._path(key), map_location=map_location)  # noqa: S614

    def save(self, key: str, state_dict: Dict[str, Any]) -> None:
        """Persist *state_dict* atomically."""
        os.makedirs(self._cache_dir, exist_ok=True)
        path = self._path(key)
        with tempfile.NamedTemporaryFile(
            dir=self._cache_dir, suffix=".pt.tmp", delete=False
        ) as tmp:
            torch.save(state_dict, tmp.name)
            tmp_path = tmp.name
        os.replace(tmp_path, path)

    def clear(self, key: Optional[str] = None) -> None:
        """Delete one entry or the entire cache directory."""
        if key is not None:
            path = self._path(key)
            if os.path.isfile(path):
                os.remove(path)
        else:
            import shutil

            if os.path.isdir(self._cache_dir):
                shutil.rmtree(self._cache_dir)

    def list_keys(self) -> list[str]:
        """Return all cached keys (strip the ``.pt`` extension)."""
        if not os.path.isdir(self._cache_dir):
            return []
        return [f[:-3] for f in os.listdir(self._cache_dir) if f.endswith(".pt")]
