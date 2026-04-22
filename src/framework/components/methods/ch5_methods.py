from typing import Any, Dict

from framework.core.registry import REGISTRY

# Make registry handle methods if it doesn't already
if not hasattr(REGISTRY, "method"):
    from framework.core.registry import Registry

    REGISTRY.method = Registry("method")


@REGISTRY.model("gct")
class MissingAwareGCTModel:
    """Missing-Aware Graph Convolutional Transformer (P2)."""

    def __init__(self, cfg: Dict[str, Any] | None = None):
        self.cfg = cfg or {}


@REGISTRY.model("graphsgan")
class GraphSGANModel:
    """GraphSGAN Model (P1)."""

    def __init__(self, cfg: Dict[str, Any] | None = None):
        self.cfg = cfg or {}


@REGISTRY.method("grape")
class GRAPEMethod:
    """GRAPE End-to-End Method."""

    def __init__(self, cfg: Dict[str, Any] | None = None):
        self.cfg = cfg or {}


@REGISTRY.method("ch4_magct")
class Ch4MissingAwareGCTMethod:
    """Ch4 Missing-Aware GCT pipeline method."""

    def __init__(self, cfg: Dict[str, Any] | None = None):
        self.cfg = cfg or {}


@REGISTRY.method("ch3_graphsgan")
class Ch3GraphSGANMethod:
    """Ch3 GraphSGAN pipeline method."""

    def __init__(self, cfg: Dict[str, Any] | None = None):
        self.cfg = cfg or {}
