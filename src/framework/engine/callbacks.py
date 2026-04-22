"""
engine/callbacks.py — Tianshou-style Callback System
======================================================
Provides a lifecycle hook mechanism for the training loop.

Design
------
The ``Callback`` abstract class defines hooks that are called at specific
points in the training loop. ``StandardTrainer`` iterates over a list of
callbacks at each hook point, giving each callback a chance to inspect or
modify trainer state.

Built-in callbacks
------------------
- ``EarlyStoppingCallback``  — best-model tracking + patience
- ``LRSchedulerCallback``    — wraps a torch LR scheduler
- ``LoggingCallback``        — periodic log lines via ExperimentLogger

Usage (PipelineBuilder)
-----------------------
>>> result = (
...     PipelineBuilder.from_yaml("configs/gcn_kidney.yaml")
...     .with_callback(LoggingCallback(every_n_epochs=20))
...     .with_callback(EarlyStoppingCallback(patience=30))
...     .run()
... )
"""

from __future__ import annotations

from abc import ABC
from typing import Any, Dict, List, Optional

import torch

# ─────────────────────────────────────────────────────────────────────────────
# Abstract base
# ─────────────────────────────────────────────────────────────────────────────


class Callback(ABC):
    """Abstract base class for training callbacks.

    Subclasses override whichever hooks they need. All hooks receive a
    ``TrainerState`` object that exposes the mutable trainer state (epoch
    counter, best loss, ``should_stop`` flag, etc.) and the current
    ``model``, ``batch``, and ``logger``.
    """

    # ── Hook entry-points ────────────────────────────────────────────────────

    def on_train_begin(self, state: "TrainerState") -> None:
        """Called once before the epoch loop starts."""

    def on_epoch_begin(self, state: "TrainerState") -> None:
        """Called at the start of every epoch."""

    def on_batch_end(self, state: "TrainerState", loss: float) -> None:
        """Called after the forward/backward pass for each epoch's batch."""

    def on_validation_end(self, state: "TrainerState", val_loss: float) -> None:
        """Called after validation at the end of each epoch."""

    def on_epoch_end(self, state: "TrainerState") -> None:
        """Called at the end of every epoch (after validation)."""

    def on_train_end(self, state: "TrainerState") -> None:
        """Called once after the epoch loop finishes (or early-stops)."""


# ─────────────────────────────────────────────────────────────────────────────
# TrainerState — mutable dataclass shared across callbacks
# ─────────────────────────────────────────────────────────────────────────────


class TrainerState:
    """Shared mutable state passed to every callback hook.

    Attributes
    ----------
    epoch : int
        Current epoch index (0-based).
    train_loss : float
        Training loss for the current epoch.
    val_loss : float
        Validation loss for the current epoch.
    best_val_loss : float
        Best validation loss seen so far.
    best_state : dict | None
        Snapshot of model state dict at the best validation loss.
    should_stop : bool
        If any callback sets this to ``True`` the trainer will break the
        epoch loop after the current epoch finishes.
    model : torch.nn.Module
        Current model being trained.
    logger : Any
        Experiment logger (ExperimentLogger or None).
    extra : dict
        Free-form extra information that callbacks can read/write.
    """

    def __init__(self, model: Any, logger: Any, cfg: Any) -> None:
        self.epoch: int = 0
        self.train_loss: float = float("inf")
        self.val_loss: float = float("inf")
        self.best_val_loss: float = float("inf")
        self.best_state: Optional[Dict[str, Any]] = None
        self.should_stop: bool = False
        self.model = model
        self.logger = logger
        self.cfg = cfg
        self.extra: Dict[str, Any] = {}


# ─────────────────────────────────────────────────────────────────────────────
# Built-in callbacks
# ─────────────────────────────────────────────────────────────────────────────


class EarlyStoppingCallback(Callback):
    """Monitors validation loss and stops training when no improvement.

    Also snapshots the model's state dict at the best validation loss so
    the trainer can restore it after the loop ends.

    Parameters
    ----------
    patience : int
        Number of epochs to wait for improvement before stopping.
    min_delta : float
        Minimum decrease in val_loss to qualify as an improvement.
    """

    def __init__(self, patience: int = 50, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self._counter: int = 0

    def on_train_begin(self, state: TrainerState) -> None:
        self._counter = 0

    def on_validation_end(self, state: TrainerState, val_loss: float) -> None:
        if val_loss < state.best_val_loss - self.min_delta:
            state.best_val_loss = val_loss
            state.best_state = {
                k: v.clone() for k, v in state.model.state_dict().items()
            }
            self._counter = 0
        else:
            self._counter += 1
            if self._counter >= self.patience:
                state.should_stop = True
                if state.logger:
                    state.logger.info(
                        f"  [EarlyStopping] Triggered at epoch {state.epoch} "
                        f"(patience={self.patience})"
                    )


class LRSchedulerCallback(Callback):
    """Wraps a PyTorch LR scheduler and steps it each epoch.

    Automatically detects ``ReduceLROnPlateau`` and passes ``val_loss``.

    Parameters
    ----------
    scheduler : torch.optim.lr_scheduler._LRScheduler | ReduceLROnPlateau
        An already-constructed PyTorch LR scheduler.
    """

    def __init__(self, scheduler: Any) -> None:
        self.scheduler = scheduler

    def on_validation_end(self, state: TrainerState, val_loss: float) -> None:
        if isinstance(
            self.scheduler,
            torch.optim.lr_scheduler.ReduceLROnPlateau,
        ):
            self.scheduler.step(val_loss)
        else:
            self.scheduler.step()


class LoggingCallback(Callback):
    """Emits a log line every *n* epochs via ExperimentLogger.

    Parameters
    ----------
    every_n_epochs : int
        Frequency (in epochs) at which to log. Defaults to 10.
    """

    def __init__(self, every_n_epochs: int = 10) -> None:
        self.every_n_epochs = every_n_epochs

    def on_epoch_end(self, state: TrainerState) -> None:
        if state.logger and state.epoch % self.every_n_epochs == 0:
            state.logger.info(
                f"  epoch {state.epoch:4d}"
                f"  train_loss={state.train_loss:.4f}"
                f"  val_loss={state.val_loss:.4f}"
                f"  best={state.best_val_loss:.4f}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# Helper — run a hook list
# ─────────────────────────────────────────────────────────────────────────────


def _call_hooks(
    callbacks: List[Callback],
    hook: str,
    state: TrainerState,
    **kwargs: Any,
) -> None:
    """Iterate over callbacks and invoke ``hook`` on each."""
    for cb in callbacks:
        getattr(cb, hook)(state, **kwargs)
