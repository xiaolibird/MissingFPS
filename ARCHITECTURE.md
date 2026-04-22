import os
# MF Architecture

MF is an EHR missing-data imputation method recommendation system (meta-learning).
It layers a standalone experiment pipeline on top of a Tianshou-inspired framework
that was used in P1/P2. The two layers coexist but are largely independent — scripts
call the layer directly, touching the framework only for vendor model access and the
FAHZU validation experiment.

---

## Overall Structure

```mermaid
flowchart TD
    subgraph FW["framework/ — Tianshou-inspired layer (P1 / P2 / FAHZU)"]
        direction TB
        FW_CORE["core/\nRegistry · ExperimentConfig · GraphData"]
        FW_ENG["engine/\nBatch · Collector · StandardTrainer · Callbacks"]
        FW_COMP["components/\nBaseDataset · BaseGraphBuilder · BaseModel"]
        FW_PIPE["pipeline.py\nPipelineBuilder.from_yaml()"]
        FW_VENDOR["vendor/\np1_graphsgan · p2_gct"]
        FW_CORE --> FW_ENG --> FW_COMP --> FW_PIPE
        FW_VENDOR -.->|loaded by methods| FW_PIPE
    end

    subgraph CH5["independent layer (experiments/mf_main/ 01-08)"]
        direction TB
        DATA["data/\nEHRDataset · EICUCutter · degradation · loader"]
        METH["methods/\nMethodRegistry · 14 ClinicalMethods"]
        SWEEP["sweep/\nSweepEngine · SweepConfig · SweepResult · surface"]
        FP["fingerprint/\nstatic (10-d) · dynamic V2 (8-d) / V1 (31-d) · decoupling"]
        META["meta/\nMetaKnowledgeStore · WeightedKNNRecommender · LODOCrossValidator"]
        VIZ["viz/\ntsne · heatmap · curves · pareto · lodo_results · fahzu_viz"]
    end

    METH -->|importlib / sys.path| FW_VENDOR
    FW_PIPE -->|07_fahzu_validation| FP

    style FW fill:#dbeafe,stroke:#3b82f6
    style CH5 fill:#dcfce7,stroke:#22c55e
```

---

## Tianshou Correspondence Table

| Tianshou concept | MF `framework/` equivalent | Notes |
|---|---|---|
| `@policy_registry.register` | `@REGISTRY.register` | Decorator-based component lookup |
| `Batch` | `engine/batch.Batch` | Attribute access + indexing + device transfer |
| `Collector` | `engine/collector.Collector` | Offline result collection, not RL trajectories |
| `Trainer.run()` + epoch loop | `engine/trainer.StandardTrainer.fit()` | Supervised node classification, not RL |
| Callback hooks | `engine/callbacks.Callback` | `on_train_begin`, `on_epoch_end`, etc. |
| `TrainerParams @dataclass` | `core/config.ExperimentConfig` | YAML → strongly-typed config object |

---

## Experiment Pipeline

```mermaid
flowchart LR
    RAW["eICU ZIP\n/ Synthetic"] -->|01| DS["datasets/\neicu_*.pkl\ngct_*.pkl"]
    DS -->|02| SR["sweep_results/\n*.pkl checkpoints"]
    SR -->|03| FPS["fingerprints/\nstatic_fp.npy\ndynamic_v1.npy\ndynamic_v2.npy"]
    FPS -->|04| DEC["decoupling/\ndecoupling_matrix.npy\ncoupling_weights.npy"]
    FPS & SR -->|05| MKS["MetaKnowledgeStore\n+ recommender.pkl"]
    MKS & SR -->|06| LODO["lodo_result.pkl"]
    FAHZU["FAHZU data"] -->|07| FAHZU_FP["fahzu_fingerprint.npy"]
    DS & SR & FPS & DEC & MKS & LODO & FAHZU_FP -->|08| FIGS["figures/\n*.pdf / *.png"]
```

---

## Script Reference

### `01_prepare_data.py`
**Input:** eICU ZIP (`~/Downloads/eicu-collaborative-research-database-2.0.zip`) or nothing (synthetic fallback).
**Output:** `results/datasets/eicu_00.pkl … eicu_19.pkl`, `dataset_index.json`.
**Key calls:** `EICUCutter.generate_subsets()` · `GCTSyntheticGenerator` · `apply_degradation()` · `load_dataset()`.
**Flags:** `--eicu-zip`, `--hospital-subsets`, `--hospital-mode {A,B,both}`, `--max-hospitals`.

### `02_run_sweep.py`
**Input:** `results/datasets/*.pkl`.
**Output:** `results/sweep_results/<dataset>.pkl` (checkpoint every 50 items).
**Key calls:** `SweepEngine(cfg).run(dataset)` · `METHOD_REGISTRY.build(name)`.
**Flags:** `--smoke-test` (4 conditions × 1 rep), `--n-repeats 30`, `--n-jobs 1`.
Full sweep: 7 miss × 6 label × 2 mech × 30 reps = 2 520 items per method per dataset.

### `03_extract_fingerprints.py`
**Input:** `results/datasets/*.pkl`, `results/sweep_results/*.pkl`.
**Output:** `results/fingerprints/static_fp.npy` (N×10), `dynamic_v1.npy` (N×31), `dynamic_v2.npy` (N×8).
**Key calls:** `compute_static()` · `compute_dynamic()` (V2) · `compute_dynamic_v1()`.

### `04_decoupling_analysis.py`
**Input:** `results/fingerprints/`.
**Output:** `results/decoupling/decoupling_matrix.npy`, `coupling_weights.npy`.
**Key calls:** `compute_decoupling_matrix()` · `coupling_weights()`.
Exits with error if input fingerprints contain only random noise.

### `05_build_recommender.py`
**Input:** `results/fingerprints/`, `results/sweep_results/`.
**Output:** `results/meta/knowledge_store.json`, `recommender.pkl`.
**Key calls:** `MetaKnowledgeStore.add()` · `WeightedKNNRecommender.fit()`.
Uses `_auc_at_condition(mr=0.3, lr=0.2, mech="MCAR")` for representative AUC per method.

### `06_lodo_cv.py`
**Input:** `results/meta/knowledge_store.json`, `results/sweep_results/`.
**Output:** `results/meta/lodo_result.pkl`.
**Key calls:** `LODOCrossValidator.run()` with 9 strategies (Random, 5 always-X baselines, Decision-Tree, Static-kNN, Dynamic-kNN).
Also runs 4 cross-track variants: `within_eicu`, `within_gct`, `eicu_to_gct`, `gct_to_eicu`.

### `07_fahzu_validation.py`
**Input:** FAHZU clinical data, `results/meta/recommender.pkl`.
**Output:** `results/fahzu/fahzu_fingerprint.npy`, validation metrics.
**Key calls:** `PipelineBuilder.from_yaml()` (only script using `framework/`) · `compute_static()`.

### `08_generate_figures.py`
**Input:** all `results/` artefacts.
**Output:** `results/figures/*.pdf` / `*.png`.
**Key calls:** `plot_tsne_fingerprint()` · `plot_heatmap()` · `plot_curves()` · `plot_pareto()` · `plot_lodo_results()` · `plot_fahzu_viz()` · `DYNAMIC_DIM_NAMES`.

---

## Vendor Bridge

methods load vendor deep-learning code from `framework/vendor/` without importing the
full framework, keeping the layer independent of the framework import chain.

| method | Bridge mechanism | Vendor package |
|---|---|---|
| `methods/missing_gct.py` | `importlib.util.spec_from_file_location()` inside `_GCTWrapper.__new__()` | `framework/vendor/p2_gct` — `CRCFeatureEmbedder`, `GraphConvolutionalTransformer` |
| `methods/graphsgan.py` | `sys.path` injection + normal import | `framework/vendor/p1_graphsgan` — `train_with_wgan_gp`, `FeatureGraphDataset`, `Node2Vec` |

**Why not a direct import?**
`framework/` auto-registers components via its `__init__.py` side-effects. Importing it
inside a tight sweep loop causes repeated registration and potential circular imports.
The bridge approach loads only the vendor modules needed, with zero framework overhead.

---

## 14 Registered Methods

| Group | Method name | Implementation |
|---|---|---|
| Tabular baseline | `mean_lr` | Mean impute → Logistic Regression |
| Tabular baseline | `mice_xgb` | MICE (IterativeImputer) → XGBoost |
| Tabular baseline | `missforest_xgb` | MissForest (RF) → XGBoost |
| Tabular baseline | `gain_xgb` | GAIN GAN impute → XGBoost |
| Tabular baseline | `knn_imp_xgb` | KNN impute → XGBoost |
| Graph (bipartite) | `grape` | GRAPE bipartite GNN (You et al. 2020) |
| Graph (semi-sup) | `graphsgan` | GraphSGAN WGAN-GP (P1 vendor) |
| Graph (transformer) | `missing_gct` | Missing-Aware GCT (P2 vendor) |
| Combined | `ch4_ch3` | GCT CLS embeddings → GraphSGAN |
| Combined | `ch3_ch4` | GraphSGAN pseudo-labels → GCT |
| Modern GNN | `gin` | Graph Isomorphism Network (Xu et al. 2019) |
| Modern GNN | `gcnii` | GCN with Initial Residual (Chen et al. 2020) |
| Modern GNN | `appnp` | Approx. PageRank Propagation (Klicpera et al. 2019) |
| Modern GNN | `h2gcn` | Heterophily-aware GCN (Zhu et al. 2020) |

All methods implement `ClinicalMethod.fit_predict(X_train, y_train, X_test, y_test)` and
are registered via `@METHOD_REGISTRY.register(name)`.

---

## Key Implementation Notes

- **OpenMP / XGBoost deadlock (macOS):** `os.environ.setdefault("OMP_NUM_THREADS", "1")`
  set in `methods/__init__.py`; `torch.set_num_threads(1)` set inside GCT and GraphSGAN
  run functions. Removing either fix causes PyTorch thread-pool deadlock on Apple Silicon.
- **PyTorch Geometric:** causes SIGSEGV (exit 139) — not imported anywhere. GNN methods
  use `torch.sparse_coo_tensor` + `torch.sparse.mm` for pure-PyTorch sparse ops.
- **Sweep checkpointing:** keyed on `(method, miss_rate, label_rate, mechanism)`;
  checkpoint written every 50 items and after each dataset. Seeds are deterministic:
  `rep * 1000 + (0 if mechanism == "MCAR" else 1)`.
- **Route-B datasets** (real missingness, hospital subsets): `metadata["allowed_mechanisms"]`
  is `["MCAR"]` only — the sweep engine intersects this with the configured mechanisms,
  so MNAR is never injected into Route-B datasets.
