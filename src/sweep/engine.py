"""
sweep/engine.py — Degradation Sweep Engine
==========================================
Runs the full sweep over degradation conditions for all datasets and methods.

Sweep grid:
- missing_rates: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]  (7 levels)
- label_rates  : [0.05, 0.1, 0.2, 0.4, 0.6, 1.0]       (6 levels)
- mechanisms   : ["MCAR", "MNAR"]                        (2 types)
- methods      : 11 methods
- repeats      : 30

Total per dataset: 7 × 6 × 2 × 11 × 30 = 27,720 runs
Total (25 datasets): 693,000 runs

Checkpoint recovery: uses (dataset, missing_rate, label_rate, mechanism, method, rep)
as composite key; saves incremental pickle after each batch.
"""

from __future__ import annotations

import logging
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

# ── Default sweep grid ─────────────────────────────────────────────────────────

DEFAULT_MISSING_RATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
DEFAULT_LABEL_RATES = [0.05, 0.10, 0.20, 0.40, 0.60, 1.00]
DEFAULT_MECHANISMS = ["MCAR", "MNAR"]
DEFAULT_N_REPEATS = 30


@dataclass
class SweepConfig:
    """Configuration for a single dataset sweep."""

    missing_rates: List[float] = field(
        default_factory=lambda: DEFAULT_MISSING_RATES
    )
    label_rates: List[float] = field(
        default_factory=lambda: DEFAULT_LABEL_RATES
    )
    mechanisms: List[str] = field(
        default_factory=lambda: DEFAULT_MECHANISMS
    )
    n_repeats: int = DEFAULT_N_REPEATS
    n_jobs: int = 1  # Parallel workers (use 8 for full run)
    test_fraction: float = 0.2
    random_seed: int = 42
    methods: Optional[List[str]] = None  # None = all registered methods


@dataclass
class SweepResult:
    """Aggregated sweep results for a single dataset.

    Attributes
    ----------
    dataset_name : str
    auc_mean : Dict[(method, miss_rate, label_rate, mechanism), float]
        Mean AUC over 30 repeats.
    auc_std : Dict[(method, miss_rate, label_rate, mechanism), float]
        Std of AUC over 30 repeats.
    auc_raw : Dict[(method, miss_rate, label_rate, mechanism), List[float]]
        Raw AUC values per repeat.
    runtime_mean : Dict[(method, miss_rate, label_rate, mechanism), float]
        Mean runtime in seconds.
    static_fingerprint : Optional[np.ndarray]
        10-dim static fingerprint (filled after computation).
    dynamic_fingerprint : Optional[np.ndarray]
        31-dim dynamic fingerprint (filled after computation).
    config : SweepConfig
    metadata : Dict
    """

    dataset_name: str
    auc_mean: Dict[Tuple, float] = field(default_factory=dict)
    auc_std: Dict[Tuple, float] = field(default_factory=dict)
    auc_raw: Dict[Tuple, List[float]] = field(default_factory=dict)
    brier_mean: Dict[Tuple, float] = field(default_factory=dict)
    brier_raw: Dict[Tuple, List[float]] = field(default_factory=dict)
    runtime_mean: Dict[Tuple, float] = field(default_factory=dict)
    runtime_raw: Dict[Tuple, List[float]] = field(default_factory=dict)
    static_fingerprint: Optional[np.ndarray] = None
    dynamic_fingerprint: Optional[np.ndarray] = None
    config: Optional[SweepConfig] = None
    metadata: Dict = field(default_factory=dict)

    @property
    def methods(self) -> List[str]:
        return sorted(set(k[0] for k in self.auc_mean.keys()))

    @property
    def missing_rates(self) -> List[float]:
        return sorted(set(k[1] for k in self.auc_mean.keys()))

    @property
    def label_rates(self) -> List[float]:
        return sorted(set(k[2] for k in self.auc_mean.keys()))

    def best_method(
        self,
        miss_rate: float = 0.0,
        label_rate: float = 1.0,
        mechanism: str = "MCAR",
    ) -> str:
        """Return method with highest mean AUC at given conditions."""
        best = None
        best_auc = -1.0
        for method in self.methods:
            key = (method, miss_rate, label_rate, mechanism)
            auc = self.auc_mean.get(key, -1.0)
            if auc > best_auc:
                best_auc = auc
                best = method
        return best or (self.methods[0] if self.methods else "mean_lr")


class SweepEngine:
    """Runs the degradation sweep for a single dataset.

    Supports:
    - Checkpoint recovery (skips already-computed combinations)
    - Joblib parallel execution across methods
    - Incremental result saving
    """

    def __init__(
        self,
        output_dir: Path,
        config: Optional[SweepConfig] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or SweepConfig()

    def run(
        self,
        dataset: "EHRDataset",
        methods: Optional[List[str]] = None,
        smoke_test: bool = False,
    ) -> SweepResult:
        """Run full degradation sweep for a dataset.

        Parameters
        ----------
        dataset : EHRDataset
        methods : list of str, optional
            Override methods to run (defaults to all registered).
        smoke_test : bool
            If True, run a minimal subset for quick validation.

        Returns
        -------
        SweepResult
        """
        from methods import METHOD_REGISTRY

        method_names = methods or self.config.methods or METHOD_REGISTRY.list()

        # Smoke test: reduce grid dramatically
        if smoke_test:
            miss_rates = [0.0, 0.3]
            label_rates = [0.10, 0.40]
            mechanisms = ["MCAR"]
            n_repeats = 1
        else:
            miss_rates = self.config.missing_rates
            label_rates = self.config.label_rates
            mechanisms = self.config.mechanisms
            n_repeats = self.config.n_repeats

        # Respect dataset-level mechanism restrictions.
        # Route-A hospital subsets allow MCAR+MNAR; Route-B allow MCAR only.
        allowed = dataset.metadata.get("allowed_mechanisms", None)
        if allowed is not None:
            effective_mechanisms = [m for m in mechanisms if m in allowed]
            if not effective_mechanisms:
                log.warning(
                    "[Sweep] %s: no overlap between sweep mechanisms %s and "
                    "dataset allowed_mechanisms %s; running all.",
                    dataset.name, mechanisms, allowed,
                )
                effective_mechanisms = list(mechanisms)
        else:
            effective_mechanisms = list(mechanisms)

        # Load checkpoint if exists
        result = self._load_checkpoint(dataset.name)

        # Build work queue
        work_items = self._build_work_queue(
            dataset.name, method_names, miss_rates, label_rates,
            effective_mechanisms, n_repeats, result
        )

        log.info(
            f"[Sweep] {dataset.name}: {len(work_items)} items remaining "
            f"(methods={method_names}, miss={miss_rates}, label={label_rates}, "
            f"mechanisms={effective_mechanisms})"
        )

        if not work_items:
            log.info(f"[Sweep] {dataset.name}: all done (from checkpoint)")
            return result

        # Run sweep
        # Smoke test: pass reduced epochs to heavy methods
        method_cfg = {"epochs": 5} if smoke_test else None

        if self.config.n_jobs > 1:
            self._run_parallel(work_items, dataset, result, METHOD_REGISTRY, method_cfg)
        else:
            self._run_sequential(work_items, dataset, result, METHOD_REGISTRY, method_cfg)

        # Aggregate raw results
        self._aggregate(result)

        # Save final checkpoint
        self._save_checkpoint(dataset.name, result)

        return result

    def _run_sequential(self, work_items, dataset, result, METHOD_REGISTRY,
                        method_cfg=None):
        """Sequential execution of work items."""
        from sklearn.model_selection import train_test_split

        from data.degradation import apply_degradation

        for i, item in enumerate(work_items):
            method_name, miss_rate, label_rate, mechanism, rep = item
            key = (method_name, miss_rate, label_rate, mechanism)

            try:
                t0 = time.time()
                # Degrade dataset
                ds_degraded = apply_degradation(
                    dataset,
                    missing_rate=miss_rate,
                    label_rate=label_rate,
                    mechanism=mechanism,
                    seed=rep * 1000 + (0 if mechanism == "MCAR" else 1),
                )

                # Split into train/test (stratified on observed labels)
                y_obs = ds_degraded.y
                labelled_idx = np.where(y_obs != -1)[0]
                unlabelled_idx = np.where(y_obs == -1)[0]

                if len(labelled_idx) < 4:
                    auc, brier, runtime = 0.5, 1.0, 0.0
                else:
                    # Stratified split on labelled
                    try:
                        lab_train, lab_test = train_test_split(
                            labelled_idx,
                            test_size=self.config.test_fraction,
                            stratify=y_obs[labelled_idx],
                            random_state=rep,
                        )
                    except ValueError:
                        lab_train, lab_test = train_test_split(
                            labelled_idx,
                            test_size=self.config.test_fraction,
                            random_state=rep,
                        )

                    # Build train/test indices
                    train_idx = np.concatenate([lab_train, unlabelled_idx])
                    test_idx = lab_test

                    X_train = ds_degraded.X[train_idx]
                    y_train = ds_degraded.y[train_idx]
                    M_train = ds_degraded.M[train_idx]
                    X_test = ds_degraded.X[test_idx]
                    y_test = ds_degraded.y[test_idx]
                    M_test = ds_degraded.M[test_idx]

                    # Run method
                    method = METHOD_REGISTRY.build(method_name, cfg=method_cfg)
                    metrics = method.fit_predict(
                        X_train, y_train, X_test, y_test, M_train, M_test
                    )
                    auc = metrics.get("auroc", 0.5)
                    brier = metrics.get("brier", 1.0)
                    runtime = time.time() - t0

                # Store in result
                if key not in result.auc_raw:
                    result.auc_raw[key] = []
                result.auc_raw[key].append(float(auc))

                result.brier_raw.setdefault(key, []).append(float(brier))
                result.runtime_raw.setdefault(key, []).append(float(runtime))

                if i % 50 == 0:
                    log.info(
                        f"[Sweep] {dataset.name} {i}/{len(work_items)}: "
                        f"{method_name}@{miss_rate:.1f}/{mechanism} rep={rep} "
                        f"AUC={auc:.3f}"
                    )
                    self._save_checkpoint(dataset.name, result)

            except Exception as e:
                log.warning(
                    f"[Sweep] Failed: {method_name}@{miss_rate}/{mechanism} "
                    f"rep={rep}: {e}"
                )
                result.auc_raw.setdefault(key, []).append(0.5)
                result.brier_raw.setdefault(key, []).append(1.0)
                result.runtime_raw.setdefault(key, []).append(0.0)
                # F-16 fix: track fallback entries for later filtering
                if not hasattr(result, 'fallback_keys'):
                    result.fallback_keys = {}
                result.fallback_keys.setdefault(key, []).append(rep)

    def _run_parallel(self, work_items, dataset, result, METHOD_REGISTRY,
                      method_cfg=None):
        """Parallel execution via joblib."""
        try:
            from joblib import Parallel, delayed
        except ImportError:
            log.warning("joblib not available, falling back to sequential")
            self._run_sequential(work_items, dataset, result, METHOD_REGISTRY, method_cfg)
            return

        def _run_one(item):
            from sklearn.model_selection import train_test_split

            from data.degradation import apply_degradation

            method_name, miss_rate, label_rate, mechanism, rep = item
            try:
                t0 = time.time()
                ds_deg = apply_degradation(
                    dataset,
                    missing_rate=miss_rate,
                    label_rate=label_rate,
                    mechanism=mechanism,
                    seed=rep * 1000 + (0 if mechanism == "MCAR" else 1),
                )
                y_obs = ds_deg.y
                labelled_idx = np.where(y_obs != -1)[0]
                unlabelled_idx = np.where(y_obs == -1)[0]

                if len(labelled_idx) < 4:
                    return item, 0.5, 1.0, 0.0

                try:
                    lab_train, lab_test = train_test_split(
                        labelled_idx,
                        test_size=self.config.test_fraction,
                        stratify=y_obs[labelled_idx],
                        random_state=rep,
                    )
                except ValueError:
                    lab_train, lab_test = train_test_split(
                        labelled_idx,
                        test_size=self.config.test_fraction,
                        random_state=rep,
                    )

                train_idx = np.concatenate([lab_train, unlabelled_idx])
                test_idx = lab_test

                method = METHOD_REGISTRY.build(method_name, cfg=method_cfg)
                metrics = method.fit_predict(
                    ds_deg.X[train_idx], ds_deg.y[train_idx], ds_deg.X[test_idx],
                    ds_deg.y[test_idx], ds_deg.M[train_idx], ds_deg.M[test_idx]
                )
                return item, metrics.get("auroc", 0.5), metrics.get("brier", 1.0), time.time() - t0
            except Exception:
                return item, 0.5, 1.0, 0.0

        batch_size = 100
        for batch_start in range(0, len(work_items), batch_size):
            batch = work_items[batch_start: batch_start + batch_size]
            batch_results = Parallel(n_jobs=self.config.n_jobs)(
                delayed(_run_one)(item) for item in batch
            )
            for item, auc, brier, rt in batch_results:
                method_name, miss_rate, label_rate, mechanism, rep = item
                key = (method_name, miss_rate, label_rate, mechanism)
                result.auc_raw.setdefault(key, []).append(float(auc))
                result.brier_raw.setdefault(key, []).append(float(brier))
                result.runtime_raw.setdefault(key, []).append(float(rt))

            self._save_checkpoint(dataset.name, result)

    def _build_work_queue(
        self,
        dataset_name: str,
        method_names: List[str],
        miss_rates: List[float],
        label_rates: List[float],
        mechanisms: List[str],
        n_repeats: int,
        existing_result: "SweepResult",
    ) -> List[Tuple]:
        """Build list of (method, miss_rate, label_rate, mechanism, rep) tuples."""
        work = []
        for method in method_names:
            for mr in miss_rates:
                for lr in label_rates:
                    for mech in mechanisms:
                        key = (method, mr, lr, mech)
                        n_done = len(existing_result.auc_raw.get(key, []))
                        for rep in range(n_done, n_repeats):
                            work.append((method, mr, lr, mech, rep))
        return work

    def _aggregate(self, result: "SweepResult") -> None:
        """Compute mean/std from raw lists."""
        for key, aucs in result.auc_raw.items():
            arr = np.array(aucs)
            result.auc_mean[key] = float(arr.mean())
            result.auc_std[key] = float(arr.std())
        for key, briers in result.brier_raw.items():
            result.brier_mean[key] = float(np.mean(briers))
        for key, rts in result.runtime_raw.items():
            result.runtime_mean[key] = float(np.mean(rts))

    def _checkpoint_path(self, dataset_name: str) -> Path:
        return self.output_dir / f"sweep_{dataset_name}.pkl"

    def _save_checkpoint(self, dataset_name: str, result: "SweepResult") -> None:
        path = self._checkpoint_path(dataset_name)
        new_total = sum(len(v) for v in result.auc_raw.values())

        # Safety guard: never overwrite a checkpoint with fewer entries
        if path.exists():
            with open(path, "rb") as f:
                existing = pickle.load(f)
            old_total = sum(len(v) for v in existing.auc_raw.values())
            if new_total < old_total:
                log.warning(
                    "[Sweep] REFUSED to save %s: new checkpoint has %d entries "
                    "but existing has %d. Use merge_checkpoints.py to combine.",
                    dataset_name, new_total, old_total,
                )
                return

        with open(path, "wb") as f:
            pickle.dump(result, f, protocol=4)

    def _load_checkpoint(self, dataset_name: str) -> "SweepResult":
        path = self._checkpoint_path(dataset_name)
        if path.exists():
            with open(path, "rb") as f:
                result = pickle.load(f)
            # Backward-compat: ensure new fields exist in old checkpoints
            for attr, default in [
                ("brier_raw", {}), ("brier_mean", {}),
                ("runtime_raw", {}),
            ]:
                if not hasattr(result, attr):
                    setattr(result, attr, default)
            return result
        return SweepResult(dataset_name=dataset_name)
