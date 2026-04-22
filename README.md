# MFPS — Missingness Fingerprint Pipeline Selection

> Prediction Pipeline Selection for Incomplete Clinical Data via
> Missingness Fingerprints and Instance Augmentation

**MFPS** automatically recommends the best missing-data imputation pipeline
for a given Electronic Health Record (EHR) dataset. It characterises each
dataset with a *missingness fingerprint*, profiles 21 imputation methods
across a 2-D grid of (missing rate, label rate) conditions, and trains a
meta-learner that generalises to unseen datasets.

### Pipeline (8 steps)

```
01_prepare_data  →  02_run_sweep  →  03_extract_fingerprints
                                  →  04_decoupling_analysis
                                  →  05_build_recommender
                                  →  06_lodo_cv
                                  →  07_fahzu_validation
                                  →  08_generate_figures
```

## Quick Start

```bash
# 1. Create environment (Python 3.10+)
conda create -n mfps python=3.10
conda activate mfps
pip install -r requirements.txt

# 2. Smoke test with synthetic data (~5 min, no real data needed)
PYTHONPATH=src python experiments/mf_main/01_prepare_data.py
PYTHONPATH=src python experiments/mf_main/02_run_sweep.py --smoke-test

# 3. Full pipeline with eICU data (requires PhysioNet access)
PYTHONPATH=src python experiments/mf_main/01_prepare_data.py \
    --eicu-zip /path/to/eicu-collaborative-research-database-2.0.zip
PYTHONPATH=src python experiments/mf_main/02_run_sweep.py --n-repeats 30
PYTHONPATH=src python experiments/mf_main/03_extract_fingerprints.py
PYTHONPATH=src python experiments/mf_main/04_decoupling_analysis.py
PYTHONPATH=src python experiments/mf_main/05_build_recommender.py
PYTHONPATH=src python experiments/mf_main/06_lodo_cv.py
PYTHONPATH=src python experiments/mf_main/08_generate_figures.py
```

## Data

This repository contains **no patient data**. To reproduce experiments with
real data, you need:

- **eICU-CRD v2.0**: Available from [PhysioNet](https://physionet.org/content/eicu-crd/2.0/)
  (requires credentialed access)
- **Synthetic fallback**: All scripts fall back to synthetic GCT-generated data
  if real data is not provided.

## 21 Imputation Methods

| Group | Method | Algorithm |
|---|---|---|
| Tabular | `mean_lr` | Mean imputation + Logistic Regression |
| Tabular | `mean_xgb` | Mean imputation + XGBoost (control) |
| Tabular | `xgb_native` | XGBoost with native missing-value handling |
| Tabular | `mice_xgb` | MICE (IterativeImputer) + XGBoost |
| Tabular | `missforest_xgb` | MissForest (Random Forest) + XGBoost |
| Tabular | `knn_imp_xgb` | KNN imputation + XGBoost |
| Tabular | `gain_xgb` | GAIN GAN imputation + XGBoost |
| Tabular | `softimpute_xgb` | SoftImpute (iterative SVD) + XGBoost |
| Tabular | `dae_xgb` | Denoising Autoencoder imputation + XGBoost |
| Tabular | `saits_xgb` | SAITS self-attention imputation + XGBoost |
| Graph | `grape` | GRAPE bipartite GNN (You et al. 2020) |
| Graph | `feat_prop` | Feature propagation on KNN graph + LR |
| Graph | `graphsgan` | GraphSGAN WGAN-GP |
| Graph | `missing_gct` | Missing-Aware Graph Convolutional Transformer |
| Transformer | `ft_transformer` | FT-Transformer (per-feature tokenization) |
| Combined | `ch4_ch3` | GCT embeddings → GraphSGAN |
| Combined | `ch3_ch4` | GraphSGAN pseudo-labels → GCT |
| Modern GNN | `gin` | Graph Isomorphism Network (Xu et al. 2019) |
| Modern GNN | `gcnii` | GCN with Initial Residual (Chen et al. 2020) |
| Modern GNN | `appnp` | Approx. PageRank Propagation (Klicpera et al. 2019) |
| Modern GNN | `h2gcn` | Heterophily-aware GCN (Zhu et al. 2020) |

All methods implement `ClinicalMethod.fit_predict(X_train, y_train, X_test, y_test)`
and are registered via `@METHOD_REGISTRY.register(name)`.

## Project Structure

```
src/
├── data/           Dataset loaders, schema, MCAR/MNAR degradation engine
├── methods/        14 registered imputation methods
├── fingerprint/    Dataset characterization (static, dynamic, perturbation)
├── meta/           Meta-learner (KNN recommender, LODO cross-validation)
├── sweep/          Grid sweep engine with checkpointing
├── viz/            Publication-ready visualization
├── augmentation/   Synthetic instance augmentation
└── framework/      Reusable experiment framework
    ├── core/       Config, registry, data structures
    ├── engine/     Trainer, collector, callbacks, statistics
    ├── components/ Dataset/method/model adapters
    └── vendor/     Vendored P1 (GraphSGAN) and P2 (GCT) code

experiments/mf_main/   8-step experiment pipeline
```

## Environment Variables

| Variable | Purpose | Example |
|---|---|---|
| `P1_ROOT` | Path to P1 project (for FAHZU validation) | `/path/to/P1` |
| `P2_ROOT` | Path to P2 project (for GCT model) | `/path/to/P2` |
| `P1_DATA_ROOT` | Path to P1 data directory | `/path/to/P1/data` |
| `THESIS_MPLSTYLE` | Custom matplotlib style file | `/path/to/thesis.mplstyle` |

These are only needed for cross-project validation (step 07). The core
pipeline (steps 01-06, 08) works without them.

## Key Design Decisions

- **No torch-geometric**: All GNN methods use pure PyTorch sparse ops
  (`torch.sparse_coo_tensor` + `torch.sparse.mm`) to avoid SIGSEGV on macOS
- **OpenMP thread fix**: `OMP_NUM_THREADS=1` prevents XGBoost/PyTorch deadlock
- **Deterministic seeds**: `rep * 1000 + mechanism_id` for full reproducibility
- **Checkpoint recovery**: Sweep saves every 50 items; re-run resumes automatically

## License

MIT License. See [LICENSE](LICENSE).

## Citation

If you use this code in your research, please cite:

```bibtex
@article{li2026prediction,
  title={Prediction Pipeline Selection for Incomplete Clinical Data via Missingness Fingerprints and Instance Augmentation},
  author={Li, Runze and Shen, Zhuyi and Wu, Chengkai and Li, Jingsong and Tian, Yu},
  journal={Bioengineering},
  year={2026},
  note={Accepted}
}
```
