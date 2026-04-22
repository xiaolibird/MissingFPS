"""
core/config.py — Typed Configuration Dataclasses
===================================================
Provides strongly-typed, hierarchical configuration containers.
All configs are plain Python dataclasses and can be populated from a
YAML file via ``ExperimentConfig.from_yaml(path)``.

Design principles:
  - Every field has a sensible default; no required arguments.
  - Configs are grouped by concern (Data, Graph, Model, Trainer, Evaluation).
  - The ``ExperimentConfig`` top-level class merges them and round-trips
    to/from YAML so that every run is reproducible.

Usage:
    from framework.core.config import ExperimentConfig, DataConfig, GraphConfig

    cfg = ExperimentConfig.from_yaml("configs/kidney.yaml")
    print(cfg.graph.k_neighbors)   # 20
"""

from __future__ import annotations

import copy
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

# ─────────────────────────────────────────────────────────────────────────────
# Sub-configs
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class DataConfig:
    """Parameters for dataset loading and splitting."""

    dataset_type: str = "kidney"  # registry key, e.g. "kidney", "crc"
    dataset_path: Optional[str] = None  # path to raw data file
    label_scheme: str = "binary_1yr"  # e.g. "mortality", "binary_5yr"
    feature_route: str = "full"  # "full", "route_a", "route_b"
    cutoff_months: Optional[float] = None  # override label cutoff
    missing_rate: float = 0.0  # synthetic missing injection (0-1)
    label_rate: float = 1.0  # synthetic label sparsity (0-1)
    n_repeats: int = 5
    seed: int = 42
    split_ratios: Dict[str, float] = field(
        default_factory=lambda: {"train": 0.6, "val": 0.2, "test": 0.2}
    )


@dataclass
class GraphConfig:
    """Parameters for graph construction (builder component)."""

    builder_type: str = "knn_jaccard"  # registry key
    k_neighbors: int = 20
    distance_metric: str = "euclidean"  # "euclidean", "cosine", "manhattan"
    radius: float = 1.0  # Optional: for radius_neighbors_graph
    embedding_method: str = "none"  # "none", "node2vec", or "spectral"
    embedding_dim: int = 64
    use_cache: bool = True
    cache_dir: Optional[str] = None  # defaults to run_dir/graph_cache


@dataclass
class ModelConfig:
    """Parameters for the model."""

    model_type: str = "gcn"  # registry key, e.g. "gcn", "gat", "graphsgan", "gct"
    n_hidden: int = 64
    dropout: float = 0.5
    n_heads: int = 4  # for GAT-style models
    # GraphSGAN-specific
    z_dim: int = 200
    lambda_gp: float = 10.0
    lambda_entropy: float = 1.0
    lambda_pull_away: float = 1.0
    n_critic: int = 5
    # GCT-specific
    n_layers: int = 2
    missing_aware: bool = False  # Ch4 missing-aware attention
    # Shared extras
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainerConfig:
    """Parameters for the training loop."""

    trainer_type: str = "standard"  # registry key
    epochs: int = 200
    lr: float = 0.01
    weight_decay: float = 5e-4
    patience: int = 20
    batch_size: int = 64
    device: str = "auto"  # "auto", "cpu", "cuda", "mps"
    n_jobs: int = 1  # parallel repeats
    lr_scheduler: str = "none"  # "none", "plateau", "cosine"
    grad_clip_norm: float = 0.0


@dataclass
class EvaluationConfig:
    """Which metrics to compute and how."""

    metrics: List[str] = field(
        default_factory=lambda: ["auroc", "auprc", "accuracy", "f1"]
    )
    # For survival tasks, automatically added when survival_time is present:
    # "cindex", "brier_score"
    ci_method: str = "bootstrap"  # "bootstrap", "t"
    n_bootstrap: int = 1000
    ci_level: float = 0.95


@dataclass
class LoggingConfig:
    """Where and what to save."""

    run_name: str = "run"
    output_root: str = "runs"
    save_checkpoints: bool = True
    save_embeddings: bool = True
    save_config: bool = True
    log_every_n_epochs: int = 10


# ─────────────────────────────────────────────────────────────────────────────
# Top-level config
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class ExperimentConfig:
    """Top-level container merging all sub-configs."""

    data: DataConfig = field(default_factory=DataConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # Convenience properties
    @property
    def seed(self) -> int:
        return self.data.seed

    @property
    def device(self) -> str:
        return self.trainer.device

    # ── I/O ──────────────────────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        cfg = cls()
        if "data" in d:
            cfg.data = DataConfig(**d["data"])
        if "graph" in d:
            cfg.graph = GraphConfig(**d["graph"])
        if "model" in d:
            cfg.model = ModelConfig(**d["model"])
        if "trainer" in d:
            cfg.trainer = TrainerConfig(**d["trainer"])
        if "evaluation" in d:
            cfg.evaluation = EvaluationConfig(**d["evaluation"])
        if "logging" in d:
            cfg.logging = LoggingConfig(**d["logging"])
        return cfg

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        import yaml

        with open(path) as f:
            d = yaml.safe_load(f)
        return cls.from_dict(d or {})

    def to_yaml(self, path: str) -> None:
        import yaml

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    def copy(self, **overrides: Any) -> "ExperimentConfig":
        """Return a shallow copy with field overrides."""
        d = copy.deepcopy(self.to_dict())
        for k, v in overrides.items():
            parts = k.split(".")
            node = d
            for part in parts[:-1]:
                node = node[part]
            node[parts[-1]] = v
        return ExperimentConfig.from_dict(d)
