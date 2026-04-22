"""
engine/trainer.py — Universal Training Loop
=============================================
Provides a ``Trainer`` base class consumed by all model families and a default
``StandardTrainer`` that handles:
  - node-level semi-supervised training on a single graph
  - epoch loop driven by the callback system (see callbacks.py)
  - integration with ExperimentLogger

A model only needs to implement ``BaseModel`` (see components/base.py).

Usage:
    trainer = StandardTrainer(cfg)
    output, metrics = trainer.fit(model, batch, evaluator, logger)

    # Custom callbacks:
    trainer = StandardTrainer(cfg, callbacks=[
        EarlyStoppingCallback(patience=30),
        LoggingCallback(every_n_epochs=5),
    ])
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from framework.core.config import ExperimentConfig
from framework.core.registry import REGISTRY
from framework.engine.callbacks import (
    Callback,
    EarlyStoppingCallback,
    LoggingCallback,
    LRSchedulerCallback,
    TrainerState,
    _call_hooks,
)
from framework.engine.running_stats import (
    EpochStats,
    MovingAverage,
    TestStats,
    TrainStats,
)

# ─────────────────────────────────────────────────────────────────────────────
# Abstract base
# ─────────────────────────────────────────────────────────────────────────────


class BaseTrainer(ABC):
    """Common interface for all trainers."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg

    @abstractmethod
    def fit(
        self,
        model: Any,
        batch: Any,
        evaluator: Any,
        logger: Any,
        rep: int = 0,
    ) -> Dict[str, float]:
        """Train the model for one full repeat and return test metrics."""


# ─────────────────────────────────────────────────────────────────────────────
# Resolve device
# ─────────────────────────────────────────────────────────────────────────────


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


# ─────────────────────────────────────────────────────────────────────────────
# StandardTrainer
# ─────────────────────────────────────────────────────────────────────────────


@REGISTRY.trainer("standard")
class StandardTrainer(BaseTrainer):
    """Node-classification trainer using the full-graph message-passing approach.

    Assumes:
      - model.forward(batch) → ModelOutput
      - model is a nn.Module
      - batch.train_mask / val_mask / test_mask control which nodes contribute

    The training loop is fully driven by the callback system. By default,
    ``StandardTrainer`` wires up three built-in callbacks:

    1. ``EarlyStoppingCallback`` — monitors val_loss, tracks best model state
    2. ``LRSchedulerCallback``   — steps the LR scheduler each epoch
    3. ``LoggingCallback``       — periodic log lines

    Override by passing your own ``callbacks`` list to the constructor.

    Parameters
    ----------
    cfg : ExperimentConfig
        Full experiment config.
    callbacks : list[Callback] | None
        Optional explicit callback list. If ``None``, defaults are built from
        ``cfg.trainer``.
    """

    def __init__(
        self,
        cfg: ExperimentConfig,
        callbacks: Optional[List[Callback]] = None,
    ) -> None:
        super().__init__(cfg)
        self._extra_callbacks: List[Callback] = callbacks or []

    # ── Public ────────────────────────────────────────────────────────────────

    def fit(
        self,
        model: "torch.nn.Module",
        batch: Any,
        evaluator: Any,
        logger: Any,
        rep: int = 0,
    ) -> TrainStats:
        cfg = self.cfg
        tcfg = cfg.trainer

        device = _resolve_device(tcfg.device)
        model = model.to(device)
        batch_d = batch.to(device)

        optimizer = torch.optim.Adam(
            model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay
        )

        # ── Build default callbacks from config ───────────────────────────────
        callbacks = self._build_default_callbacks(optimizer, tcfg)
        # Merge with any extra callbacks injected via PipelineBuilder
        callbacks = callbacks + self._extra_callbacks

        # ── Shared mutable state passed to all callbacks ───────────────────────
        state = TrainerState(model=model, logger=logger, cfg=cfg)

        # ── Running stats ─────────────────────────────────────────────────────
        loss_ma = MovingAverage(size=50)
        epoch_history: list[EpochStats] = []
        best_val_auroc = float("nan")
        best_epoch = 0

        # ── Training loop ─────────────────────────────────────────────────────
        t0 = time.time()
        _call_hooks(callbacks, "on_train_begin", state)

        for epoch in range(tcfg.epochs):
            t_epoch = time.time()
            state.epoch = epoch
            _call_hooks(callbacks, "on_epoch_begin", state)

            # ─ Train step ─────────────────────────────────────────────────────
            model.train()
            optimizer.zero_grad()
            output = model(batch_d)

            if output.loss is not None:
                loss = output.loss
            else:
                train_logits = output.logits[batch_d.train_mask]
                train_labels = batch_d.labels[batch_d.train_mask].long()
                loss = F.cross_entropy(train_logits, train_labels)

            if tcfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), tcfg.grad_clip_norm
                )

            loss.backward()
            optimizer.step()
            loss_val = loss.item()
            loss_ma.add(loss_val)
            state.train_loss = loss_val
            _call_hooks(callbacks, "on_batch_end", state, loss=state.train_loss)

            # ─ Validation ─────────────────────────────────────────────────────
            model.eval()
            with torch.no_grad():
                val_out = model(batch_d)
                if val_out.loss is not None:
                    val_loss = val_out.loss.item()
                else:
                    vl = val_out.logits[batch_d.val_mask]
                    vy = batch_d.labels[batch_d.val_mask].long()
                    val_loss = (
                        F.cross_entropy(vl, vy).item()
                        if vl.shape[0] > 0
                        else float("inf")
                    )
            state.val_loss = val_loss
            _call_hooks(callbacks, "on_validation_end", state, val_loss=val_loss)

            epoch_stat = EpochStats(
                epoch=epoch,
                loss=loss_val,
                train_loss_ma=loss_ma.mean(),
                val_loss=val_loss,
                elapsed_s=time.time() - t_epoch,
            )
            epoch_history.append(epoch_stat)

            if not isinstance(best_val_auroc, float) or val_loss < -best_val_auroc:
                best_val_auroc = -val_loss  # proxy via neg-loss until real AUC
                best_epoch = epoch

            _call_hooks(callbacks, "on_epoch_end", state)

            if state.should_stop:
                break

        _call_hooks(callbacks, "on_train_end", state)

        # ── Restore best model weights ────────────────────────────────────────
        if state.best_state is not None:
            model.load_state_dict(state.best_state)

        # ── Evaluate ─────────────────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            final_out = model(batch_d)

        final_out_cpu = _output_to_cpu(final_out)
        batch_cpu = batch.to("cpu")

        evaluator.reset()
        evaluator.update(final_out_cpu, batch_cpu)
        metrics_dict = evaluator.compute()

        elapsed = time.time() - t0
        if logger:
            logger.save_checkpoint(state.best_state or {}, rep=rep)
            if final_out_cpu.embeddings is not None:
                logger.save_embeddings(final_out_cpu.embeddings, rep=rep)
            if final_out_cpu.probabilities is not None:
                logger.save_predictions(final_out_cpu.probabilities, rep=rep)
            logger.log_metrics(metrics_dict, rep=rep, elapsed=elapsed)

        # ── Package into TrainStats ───────────────────────────────────────────
        test_stats = TestStats(
            auroc=float(metrics_dict.get("auroc", float("nan"))),
            auprc=float(metrics_dict.get("auprc", float("nan"))),
            brier=float(metrics_dict.get("brier", float("nan"))),
            n_test=int(metrics_dict.get("n_test", 0)),
        )
        return TrainStats(
            test=test_stats,
            best_epoch=best_epoch,
            best_val_auroc=best_val_auroc,
            epoch_history=epoch_history,
            total_elapsed_s=elapsed,
            n_epochs_run=len(epoch_history),
            early_stopped=state.should_stop,
            rep=rep,
        )

    # ── Private ───────────────────────────────────────────────────────────────

    def _build_default_callbacks(
        self, optimizer: torch.optim.Optimizer, tcfg: Any
    ) -> List[Callback]:
        """Build the default callback stack from trainer config."""
        cbs: List[Callback] = []

        # 1. Early stopping
        cbs.append(EarlyStoppingCallback(patience=tcfg.patience))

        # 2. LR scheduler (optional)
        if tcfg.lr_scheduler == "plateau":
            plateau_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, factor=0.5, patience=10
            )
            cbs.append(LRSchedulerCallback(plateau_sched))
        elif tcfg.lr_scheduler == "cosine":
            cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=tcfg.epochs
            )
            cbs.append(LRSchedulerCallback(cosine_sched))

        # 3. Logging
        cbs.append(
            LoggingCallback(
                every_n_epochs=self.cfg.logging.log_every_n_epochs,
            )
        )

        return cbs


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _output_to_cpu(output: Any) -> Any:
    """Move all tensor fields in a ModelOutput to CPU."""
    from framework.core.data import ModelOutput

    def _c(v: Any) -> Any:
        if isinstance(v, torch.Tensor):
            return v.detach().cpu()
        return v

    return ModelOutput(
        logits=_c(output.logits),
        probabilities=_c(output.probabilities),
        embeddings=_c(output.embeddings),
        survival_logits=_c(output.survival_logits),
        loss=_c(output.loss),
        aux={k: _c(v) for k, v in output.aux.items()},
    )
