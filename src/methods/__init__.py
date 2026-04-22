"""
src/methods — Clinical Methods Layer
=========================================
21 clinical methods for missingness-robust EHR classification.

Methods
-------
Baselines (2):
- mean_lr    : Mean Imputation + Logistic Regression (naive benchmark)
- mean_xgb   : Mean Imputation + XGBoost (imputation ablation anchor)

Original 5:
- mice_xgb   : MICE + XGBoost
- grape      : GRAPE bipartite GNN imputation (You et al. 2020)
- graphsgan  : GraphSGAN semi-supervised (P1 adapter)
- missing_gct: Missing-Aware GCT (P2 adapter)
- ch4_ch3    : GCT → GraphSGAN combined pipeline
- ch3_ch4    : GraphSGAN pseudo-labels → GCT combined pipeline

New 4 (modern GNNs):
- gin        : Graph Isomorphism Network (Xu et al. 2019)
- gcnii      : GCN with Initial Residual (Chen et al. 2020)
- appnp      : Approximate PageRank Propagation (Klicpera et al. 2019)
- h2gcn      : Heterophily-aware GCN (Zhu et al. 2020)

New 3 (stronger tabular baselines):
- missforest_xgb : MissForest (IterativeImputer+RF) + XGBoost (Stekhoven 2012)
- gain_xgb       : GAIN GAN imputation + XGBoost (Yoon et al. 2018)
- knn_imp_xgb    : KNN Imputation + XGBoost

New 5 (extended paradigm coverage):
- xgb_native      : XGBoost with native NaN handling, no imputation (Chen 2016)
- softimpute_xgb  : SoftImpute SVD matrix completion + XGBoost (Mazumder 2010)
- dae_xgb         : Denoising Autoencoder imputation + XGBoost (Gondara 2018)
- feat_prop       : Feature Propagation on KNN graph + LR (Rossi ICLR 2022)
- ft_transformer  : FT-Transformer with learnable [MASK] tokens (Gorishniy NeurIPS 2021)

Attention-based imputation (1):
- saits_xgb       : SAITS self-attention imputation + XGBoost (Du et al. ESWA 2023)
"""

import os as _os

# Fix: XGBoost uses OpenMP which deadlocks PyTorch's thread-pool initialization on macOS
# when torch is first imported after XGBoost has been called. Setting OMP_NUM_THREADS=1
# prevents OpenMP from spawning threads, eliminating the deadlock.
_os.environ.setdefault("OMP_NUM_THREADS", "1")

# Register all methods by importing their modules
from . import (
    combined,  # noqa: F401 — registers "ch4_ch3", "ch3_ch4"
    dae_xgb,  # noqa: F401 — registers "dae_xgb"
    feat_prop,  # noqa: F401 — registers "feat_prop"
    ft_transformer,  # noqa: F401 — registers "ft_transformer"
    gain_xgb,  # noqa: F401 — registers "gain_xgb"
    grape,  # noqa: F401 — registers "grape"
    graphsgan,  # noqa: F401 — registers "graphsgan"
    knn_imp_xgb,  # noqa: F401 — registers "knn_imp_xgb"
    mean_lr,  # noqa: F401 — registers "mean_lr"
    mean_xgb,  # noqa: F401 — registers "mean_xgb"
    mice_xgb,  # noqa: F401 — registers "mice_xgb"
    missforest_xgb,  # noqa: F401 — registers "missforest_xgb"
    missing_gct,  # noqa: F401 — registers "missing_gct"
    modern_gnns,  # noqa: F401 — registers "gin", "gcnii", "appnp", "h2gcn"
    saits_xgb,  # noqa: F401 — registers "saits_xgb"
    softimpute_xgb,  # noqa: F401 — registers "softimpute_xgb"
    xgb_native,  # noqa: F401 — registers "xgb_native"
)
from .registry import METHOD_REGISTRY, ClinicalMethod, MethodRegistry, MethodResult

__all__ = [
    "ClinicalMethod",
    "MethodResult",
    "MethodRegistry",
    "METHOD_REGISTRY",
]

ALL_METHODS = METHOD_REGISTRY.list()
BASELINE_METHODS = ["mean_lr", "mean_xgb"]
ORIGINAL_METHODS = ["mice_xgb", "grape", "graphsgan",
                    "missing_gct", "ch4_ch3", "ch3_ch4"]
MODERN_GNN_METHODS = ["gin", "gcnii", "appnp", "h2gcn"]
NEW_BASELINE_METHODS = ["missforest_xgb", "gain_xgb", "knn_imp_xgb"]
NEW_METHODS_V2 = ["xgb_native", "softimpute_xgb", "dae_xgb", "feat_prop", "ft_transformer"]
ATTENTION_IMPUTE_METHODS = ["saits_xgb"]
