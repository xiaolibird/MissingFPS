import json
import os
from dataclasses import asdict, dataclass


@dataclass
class Config:
    """Hyperparameter configuration for GraphSGAN pipeline."""

    # Graph construction
    k_neighbors: int = 30  # sqrt(~2080) ≈ 45, use 30

    # Training
    batch_size: int = 64  # smaller dataset → smaller batch
    epochs: int = 200
    lr: float = 0.003
    momentum: float = 0.5
    unlabel_weight: float = 0.25  # Match original P1-scripts default
    lambda_gp: float = 10.0
    num_batches_per_epoch: int = 100

    # Generator
    z_dim: int = 20

    # Embedding
    embedding_dim: int = 64
    node2vec_walk_length: int = 80
    node2vec_num_walks: int = 10
    node2vec_p: float = 1.0
    node2vec_q: float = 1.0
    node2vec_workers: int = 4

    # Dataset splits
    label_num_per_class: int = 50
    test_ratio: float = 0.2

    # Device
    cuda: bool = False  # Mac has no CUDA

    # Reproducibility
    seed: int = 42

    # Logging
    log_interval: int = 100  # G trained every 100 batches (1x/epoch), matching GraphSGAN(1).py
    eval_interval: int = 1
    logdir: str = "./logs"
    savedir: str = "./models"
    results_dir: str = "./results"

    # Feature smoothing
    smooth_ratio: float = 0.5  # 1.0 = no smoothing, 0.5 = 50% self + 50% neighbor mean

    # Label scheme
    label_scheme: str = "binary_5yr"  # 'binary_5yr', 'binary_3yr', or '3class'

    # Ablation flags (disable individual loss components)
    disable_unsupervised: bool = False
    disable_entropy: bool = False
    disable_pull_away: bool = False
    disable_gradient_penalty: bool = False

    # Optional tracking
    use_tensorboard: bool = False
    use_wandb: bool = False

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, "r") as f:
            return cls(**json.load(f))
