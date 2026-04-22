from framework.components.base import (
    BaseDataset,  # noqa: F401
    BaseGraphBuilder,  # noqa: F401
    BaseMethod,  # noqa: F401
    BaseModel,  # noqa: F401
)

# Auto-import all registrable components so decorators fire
from framework.components.builders import knn_jaccard  # noqa: F401
from framework.components.datasets import (
    crc_dataset,  # noqa: F401
    kidney_dataset,  # noqa: F401
    mock_dataset,  # noqa: F401
)
from framework.components.methods import (
    ch5_methods,  # noqa: F401
    sklearn_methods,  # noqa: F401
)
from framework.components.models import (
    gcn,  # noqa: F401
    gct_model,  # noqa: F401
)
