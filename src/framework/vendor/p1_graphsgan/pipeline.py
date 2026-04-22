"""End-to-end GraphSGAN pipeline runner."""

import os
import random
from typing import Optional

import numpy as np
import torch

from .config import Config
from .dataset import FeatureGraphDataset
from .embedding import generate_node2vec_embeddings
from .evaluate import compute_summary_stats, summarize_experiments
from .graph_builder import (
    build_adjacency,
    build_knn_graph,
    export_edge_list,
    jaccard_kernel,
)
from .graphsgan import GraphSGAN
from .metrics_logger import MetricsLogger
from .nets import Discriminator, Generator
from .preprocessing import preprocess


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    # F-32 fix: seed MPS for Apple Silicon reproducibility
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def run_single_experiment(
    dataset, config, label_num_per_class, test_num, results_dir, use_wgan_gp=True, print_every=0
):
    """Run a single GraphSGAN experiment.

    Args:
        dataset: FeatureGraphDataset (will be re-split)
        config: Config
        label_num_per_class: Number of labeled samples per class
        test_num: Number of test samples
        results_dir: Directory for this experiment's results
        use_wgan_gp: Use WGAN-GP training (default) vs standard
        print_every: Print training stats every N epochs (0=silent)

    Returns:
        dict of final metrics
    """
    # Re-split for this experiment
    dataset.setting(label_num_per_class, test_num)

    # Ensure enough labeled samples
    if len(dataset.label_ids) < config.batch_size:
        config.batch_size = max(8, len(dataset.label_ids) // 2)

    # Create G and D
    input_dim = dataset.k + dataset.d
    G = Generator(config.z_dim, input_dim)
    D = Discriminator(input_dim, dataset.m)

    # Update config paths for this experiment
    config.results_dir = results_dir
    config.savedir = os.path.join(results_dir, "models")
    config.logdir = os.path.join(results_dir, "logs")

    # Train
    gan = GraphSGAN(G, D, dataset, config)
    if use_wgan_gp:
        metrics = gan.train_with_wgan_gp(print_every=print_every)
    else:
        metrics = gan.train(print_every=print_every)

    return metrics


def run_pipeline(
    data_path: str,
    config: Optional[Config] = None,
    label_rates: Optional[list] = None,
    n_repeats: int = 30,
    base_results_dir: str = "./results",
    use_wgan_gp: bool = True,
    split_base: str = "total",
):
    """Full pipeline: preprocess → graph → embedding → train × repeats.

    Args:
        data_path: Path to cancerdata.csv
        config: Config (uses defaults if None)
        label_rates: List of label rates to test (e.g. [0.05, 0.10, ...])
        n_repeats: Number of repetitions per label rate
        base_results_dir: Base directory for all results
        use_wgan_gp: Use WGAN-GP training

    Returns:
        summary DataFrame
    """
    if config is None:
        config = Config()
    if label_rates is None:
        label_rates = [0.05, 0.10, 0.15, 0.20, 0.25]

    set_seed(config.seed)

    # Step 1: Preprocess
    print("=" * 60)
    print("Step 1: Preprocessing data...")
    X, y, feature_names = preprocess(data_path)
    print(f"  Features: {X.shape}, Labels: {y.shape}")
    print(f"  Class distribution: {np.bincount(y)}")
    print(f"  Feature names: {feature_names}")

    # Step 2: Build graph
    print("=" * 60)
    print("Step 2: Building k-NN graph...")
    distances, indices = build_knn_graph(X, k=config.k_neighbors)
    print(f"  k-NN shape: {indices.shape}")

    print("  Computing Jaccard kernel...")
    jac_weights = jaccard_kernel(indices)
    print(f"  Jaccard weights range: [{jac_weights.min():.4f}, {jac_weights.max():.4f}]")

    adj = build_adjacency(indices)

    # Export edge list
    edge_list_path = os.path.join(base_results_dir, "edge_list.txt")
    os.makedirs(base_results_dir, exist_ok=True)
    export_edge_list(indices, jac_weights, edge_list_path)
    print(f"  Edge list saved to {edge_list_path}")

    # Step 3: Generate embeddings
    print("=" * 60)
    print("Step 3: Generating Node2Vec embeddings...")
    embeddings = generate_node2vec_embeddings(
        indices,
        jac_weights,
        dimensions=config.embedding_dim,
        walk_length=config.node2vec_walk_length,
        num_walks=config.node2vec_num_walks,
        p=config.node2vec_p,
        q=config.node2vec_q,
        workers=config.node2vec_workers,
        seed=config.seed,
    )
    print(f"  Embeddings shape: {embeddings.shape}")

    # Step 4: Build dataset
    print("=" * 60)
    print("Step 4: Building FeatureGraphDataset...")
    dataset = FeatureGraphDataset(X, y, adj)
    dataset.set_embeddings(embeddings)
    print(f"  n={dataset.n}, m={dataset.m}, k={dataset.k}, d={dataset.d}")

    # Cache graph stats
    logger = MetricsLogger(base_results_dir)
    logger.log_graph_stats(distances, jac_weights)
    logger.log_embeddings(embeddings, y, "node2vec")
    logger.save_graph_stats_npz()
    logger.save_embeddings_npz()

    # Step 5: Train across label rates
    print("=" * 60)
    print("Step 5: Training experiments...")
    n_samples = dataset.n
    # split_base: "total" uses n_samples, "available" would use non-censored count
    # (For run_pipeline, there's no censoring, so n_available == n_samples)
    n_base = n_samples  # no censoring in run_pipeline
    test_num = int(n_base * config.test_ratio)
    all_results = []

    for label_rate in label_rates:
        label_num_per_class = max(1, int(n_base * label_rate / dataset.m))
        print(f"\n--- Label rate: {label_rate:.0%} ({label_num_per_class} per class) ---")

        for rep in range(n_repeats):
            exp_name = f"exp_labelrate{int(label_rate*100):02d}_rep{rep+1:02d}"
            exp_dir = os.path.join(base_results_dir, exp_name)

            # New seed per repeat
            exp_config = Config(**{k: getattr(config, k) for k in config.__dataclass_fields__})
            exp_config.seed = config.seed + rep

            set_seed(exp_config.seed)

            print(f"  Repeat {rep+1}/{n_repeats}...", end=" ")

            metrics = run_single_experiment(
                dataset, exp_config, label_num_per_class, test_num, exp_dir, use_wgan_gp=use_wgan_gp
            )

            result = {"label_rate": label_rate, "repeat": rep + 1, **metrics}
            all_results.append(result)
            print(f"AUC={metrics['auc']:.4f} F1={metrics['f1']:.4f}")

    # Step 6: Summarize
    print("=" * 60)
    print("Step 6: Summarizing results...")
    summary_df = summarize_experiments(all_results)
    summary_path = os.path.join(base_results_dir, "summary.csv")
    summary_df.to_csv(summary_path, index=False)

    stats_df = compute_summary_stats(summary_df)
    stats_path = os.path.join(base_results_dir, "summary_stats.csv")
    stats_df.to_csv(stats_path, index=False)

    print(f"\nResults saved to {base_results_dir}")
    print("\nSummary statistics:")
    print(stats_df.to_string(index=False))

    return summary_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GraphSGAN Pipeline")
    parser.add_argument(
        "--data", type=str, default="./data/cancerdata.csv", help="Path to cancerdata.csv"
    )
    parser.add_argument(
        "--results-dir", type=str, default="./results", help="Results output directory"
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--k-neighbors", type=int, default=30)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument(
        "--label-rates", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20, 0.25]
    )
    parser.add_argument("--n-repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-wgan-gp", action="store_true")
    args = parser.parse_args()

    config = Config(
        epochs=args.epochs,
        batch_size=args.batch_size,
        k_neighbors=args.k_neighbors,
        embedding_dim=args.embedding_dim,
        seed=args.seed,
    )

    run_pipeline(
        data_path=args.data,
        config=config,
        label_rates=args.label_rates,
        n_repeats=args.n_repeats,
        base_results_dir=args.results_dir,
        use_wgan_gp=not args.no_wgan_gp,
    )
