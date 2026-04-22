"""
engine/logger.py — Experiment Logger
======================================
Manages the standardised output directory for every experiment run.

Run directory layout::

    runs/
    └── <run_name>_<timestamp>/
        ├── config.yaml              ← full resolved config (every field)
        ├── checkpoints/
        │   └── model_rep{r}.pt
        ├── outputs/
        │   ├── embeddings_rep{r}.pt ← node embeddings from model
        │   └── predictions_rep{r}.pt ← per-node softmax probs
        ├── metrics/
        │   ├── metrics.csv          ← scalar metrics one row per repeat
        │   └── metrics_summary.json ← mean ± CI over repeats
        └── logs/
            └── run.log              ← timestamped text log

Usage:
    logger = ExperimentLogger(cfg)
    logger.setup()                     # creates directories, writes config.yaml
    logger.save_checkpoint(state, rep=0)
    logger.save_embeddings(emb, rep=0)
    logger.log_metrics({"auroc": 0.82}, rep=0)
    logger.finalize()                  # writes summary JSON
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import torch


class ExperimentLogger:
    """Manages all file I/O for one experiment run.

    Parameters
    ----------
    cfg : ExperimentConfig
        Resolved experiment config.  Used to derive the run directory and
        to serialise the config snapshot.
    """

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = cfg.logging.run_name
        self.run_dir = os.path.join(cfg.logging.output_root, f"{run_name}_{ts}")

        self._metrics_rows: List[Dict[str, Any]] = []
        self._log_path: str = ""
        self._text_logger: Optional[logging.Logger] = None

    # ── Setup ────────────────────────────────────────────────────────────────

    def setup(self) -> None:
        """Create directory tree and write initial config snapshot."""
        for sub in ("checkpoints", "outputs", "metrics", "logs"):
            os.makedirs(os.path.join(self.run_dir, sub), exist_ok=True)

        # Write resolved config
        if self.cfg.logging.save_config:
            cfg_path = os.path.join(self.run_dir, "config.yaml")
            self.cfg.to_yaml(cfg_path)

        # Text logger
        self._log_path = os.path.join(self.run_dir, "logs", "run.log")
        self._setup_text_logger()
        self.info(f"Run directory: {self.run_dir}")

    def _setup_text_logger(self) -> None:
        logger = logging.getLogger(f"framework.run.{id(self)}")
        logger.setLevel(logging.DEBUG)
        fh = logging.FileHandler(self._log_path)
        fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s"))
        logger.addHandler(fh)
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(levelname)-7s  %(message)s"))
        logger.addHandler(sh)
        self._text_logger = logger

    def info(self, msg: str) -> None:
        if self._text_logger:
            self._text_logger.info(msg)

    # ── Save artefacts ───────────────────────────────────────────────────────

    def save_checkpoint(self, state_dict: Dict[str, Any], rep: int = 0) -> str:
        if not self.cfg.logging.save_checkpoints:
            return ""
        path = os.path.join(self.run_dir, "checkpoints", f"model_rep{rep:02d}.pt")
        torch.save(state_dict, path)
        self.info(f"  Checkpoint saved → {path}")
        return path

    def save_embeddings(self, embeddings: Any, rep: int = 0) -> str:
        if not self.cfg.logging.save_embeddings:
            return ""
        path = os.path.join(self.run_dir, "outputs", f"embeddings_rep{rep:02d}.pt")
        if isinstance(embeddings, torch.Tensor):
            torch.save(embeddings.cpu(), path)
        else:
            torch.save(torch.tensor(np.array(embeddings)), path)
        self.info(f"  Embeddings saved → {path}")
        return path

    def save_predictions(self, probs: Any, rep: int = 0) -> str:
        path = os.path.join(self.run_dir, "outputs", f"predictions_rep{rep:02d}.pt")
        if isinstance(probs, torch.Tensor):
            torch.save(probs.cpu(), path)
        else:
            torch.save(torch.tensor(np.array(probs)), path)
        return path

    # ── Metrics ──────────────────────────────────────────────────────────────

    def log_metrics(
        self, metrics: Dict[str, float], rep: int = 0, **extra: Any
    ) -> None:
        row = {"rep": rep, **metrics, **extra}
        self._metrics_rows.append(row)

        # append to CSV immediately (safe for crash recovery)
        csv_path = os.path.join(self.run_dir, "metrics", "metrics.csv")
        is_new = not os.path.exists(csv_path)
        import csv

        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if is_new:
                writer.writeheader()
            writer.writerow(row)

        summary = "  ".join(
            f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float))
        )
        self.info(f"  [Rep {rep:02d}] {summary}")

    # ── Finalise ─────────────────────────────────────────────────────────────

    def finalize(self) -> Dict[str, Any]:
        """Compute mean ± CI over all repeats and write summary JSON."""
        if not self._metrics_rows:
            return {}

        keys = [k for k in self._metrics_rows[0] if k != "rep"]
        summary: Dict[str, Any] = {}
        for k in keys:
            vals = [
                r[k] for r in self._metrics_rows if isinstance(r.get(k), (int, float))
            ]
            if not vals:
                continue
            arr = np.array(vals)
            summary[k] = {
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "n": len(vals),
            }

        summary_path = os.path.join(self.run_dir, "metrics", "metrics_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        self.info(f"Summary saved → {summary_path}")
        return summary
