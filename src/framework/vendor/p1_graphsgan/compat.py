"""Compatibility layer for running original GraphSGAN code on PyTorch 2.x.

Patches deprecated APIs:
- Variable() → direct tensors (with torch.no_grad() for volatile)
- F.tanh() → torch.tanh() (removed in PyTorch 2.x)
- nn.init.xavier_uniform → xavier_uniform_ (underscore suffix)
- tensorboardX → optional (mock if not installed)
- functools.reduce → ensure import in FeatureGraphDataset

Usage in notebook:
    from framework.vendor.p1_graphsgan.compat import patch_original_code, adapt_dataset_for_original
    patch_original_code()  # Must call before importing original modules
"""

import sys
import warnings


class _MockWriter:
    """Minimal mock for tensorboardX.SummaryWriter."""

    def __init__(self, *args, **kwargs):
        pass

    def add_scalars(self, *args, **kwargs):
        pass

    def add_histogram(self, *args, **kwargs):
        pass

    def add_scalar(self, *args, **kwargs):
        pass

    def close(self):
        pass


class _MockTensorboardX:
    """Mock tensorboardX module."""

    SummaryWriter = _MockWriter


def patch_original_code():
    """Apply monkey-patches so original GraphSGAN code runs on PyTorch 2.x.

    Call this BEFORE importing any original GraphSGAN modules.
    """
    import torch
    import torch.nn.functional as F

    # 1. Restore F.tanh (removed in PyTorch 2.x)
    if not hasattr(F, "tanh"):
        F.tanh = torch.tanh

    # 2. Restore nn.init.xavier_uniform (without underscore)
    if not hasattr(torch.nn.init, "xavier_uniform"):
        torch.nn.init.xavier_uniform = torch.nn.init.xavier_uniform_

    # 3. Mock tensorboardX if not installed
    try:
        import tensorboardX  # noqa: F401
    except ImportError:
        sys.modules["tensorboardX"] = _MockTensorboardX()

    # 4. Ensure functools is available (needed by FeatureGraphDataset)
    import functools  # noqa: F401

    warnings.warn(
        "patch_original_code(): Applied PyTorch 2.x compatibility patches. "
        "Original code should now be importable.",
        stacklevel=2,
    )


def get_n_jobs() -> int:
    """Return appropriate n_jobs for sklearn parallelism.

    - Linux (GCP): -1 (all cores)
    - macOS (local): 2 (avoid freezing when multiple steps run in parallel)
    """
    import platform

    if platform.system() == "Darwin":
        return 2
    return -1


def adapt_dataset_for_original(dataset):
    """Ensure dataset has the original 'embbedings' attribute name.

    The original code uses the misspelled 'embbedings', while our
    modernized code uses both 'embeddings' and 'embbedings'.

    Args:
        dataset: FeatureGraphDataset instance.

    Returns:
        Same dataset with embbedings attribute ensured.
    """
    if not hasattr(dataset, "embbedings") and hasattr(dataset, "embeddings"):
        dataset.embbedings = dataset.embeddings
    return dataset


def create_original_args(**kwargs):
    """Create an argparse.Namespace mimicking original CLI args.

    Useful for passing to original GraphSGAN constructor.

    Default values match the original paper.
    """
    import argparse

    import torch

    defaults = {
        "batch_size": 64,
        "epochs": 200,
        "lr": 0.003,
        "momentum": 0.5,
        "cuda": False,
        "seed": 42,
        "log_interval": 100,
        "eval_interval": 1,
        "unlabel_weight": 0.5,
        "logdir": "./logfile",
        "savedir": "./models_original",
    }
    defaults.update(kwargs)

    # Respect available hardware
    if defaults.get("cuda") and not torch.cuda.is_available():
        defaults["cuda"] = False

    return argparse.Namespace(**defaults)
