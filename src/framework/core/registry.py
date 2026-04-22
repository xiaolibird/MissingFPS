"""
core/registry.py — Component Registry
======================================
Implements the central Registry pattern used throughout the framework.
Each component type (dataset, builder, model, metric) has its own sub-registry.

Usage:
    # Register a class
    @REGISTRY.dataset("kidney")
    class KidneyDataset(BaseDataset):
        ...

    # Instantiate from config dict
    dataset = REGISTRY.build("dataset", {"type": "kidney", "split": 0.2})
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional


class Registry:
    """A named registry mapping string keys to classes.

    Parameters
    ----------
    name : str
        Human-readable name for this registry (e.g. "dataset", "model").
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._registry: Dict[str, type] = {}

    def register(self, key: str, cls: Optional[type] = None) -> Callable:
        """Register a class under ``key``.

        Can be used as a decorator::

            @DATASETS.register("kidney")
            class KidneyDataset(BaseDataset): ...

        Or called directly::

            DATASETS.register("kidney", KidneyDataset)
        """
        if cls is not None:
            self._registry[key] = cls
            return cls

        def decorator(c: type) -> type:
            self._registry[key] = c
            return c

        return decorator

    def __call__(self, key: str) -> Callable:
        """Shorthand: @registry("key")"""
        return self.register(key)

    def build(self, key: str, cfg: Any = None, **kwargs: Any) -> Any:
        """Instantiate a registered class.

        Parameters
        ----------
        key : str
            Registry key.
        cfg : dict | dataclass | None
            Config dict or dataclass instance. If the class accepts a ``cfg``
            constructor argument it will be passed as-is; otherwise a dict cfg
            is unpacked as keyword arguments.
        **kwargs
            Extra keyword arguments merged into ``cfg`` when it is a dict.
        """
        if key not in self._registry:
            available = list(self._registry.keys())
            raise KeyError(
                f"[Registry:{self._name}] Unknown key '{key}'. "
                f"Available: {available}"
            )
        cls = self._registry[key]

        import inspect

        sig = inspect.signature(cls)

        # If cfg is not a plain dict (e.g. an ExperimentConfig dataclass),
        # pass it directly as 'cfg' kwarg when the constructor accepts it.
        if cfg is not None and not isinstance(cfg, dict):
            if "cfg" in sig.parameters:
                return cls(cfg=cfg, **kwargs)
            # Fall through: try to pass as positional if possible, else raise
            raise TypeError(
                f"[Registry:{self._name}] Class '{cls.__name__}' does not accept "
                f"a 'cfg' argument and cfg is not a dict ({type(cfg).__name__})."
            )

        if cfg is None:
            cfg = {}
        merged = {**cfg, **kwargs}

        if "cfg" in sig.parameters:
            return cls(cfg=merged)
        return cls(**merged)

    def list(self) -> list[str]:
        return list(self._registry.keys())

    def __contains__(self, key: str) -> bool:
        return key in self._registry

    def __repr__(self) -> str:
        return f"Registry(name={self._name!r}, keys={self.list()})"


# ─────────────────────────────────────────────────────────────────────────────
# Global registries — import these everywhere
# ─────────────────────────────────────────────────────────────────────────────


class _GlobalRegistry:
    """Namespace holding one Registry per component family."""

    def __init__(self) -> None:
        self.dataset = Registry("dataset")
        self.builder = Registry("builder")
        self.model = Registry("model")
        self.metric = Registry("metric")
        self.trainer = Registry("trainer")
        self.method = Registry("method")

    def build(
        self, family: str, key: str, cfg: Dict[str, Any] | None = None, **kw
    ) -> Any:
        return getattr(self, family).build(key, cfg, **kw)


REGISTRY = _GlobalRegistry()
