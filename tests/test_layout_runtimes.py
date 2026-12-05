from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from cells2table.models.PaddlePaddle import (
    PaddlePaddleDocLayoutV3Model,
    PaddlePaddleDocLayoutV4Model,
    PaddlePaddleLayoutModel,
)
from cells2table.utils.image import read_image
from cells2table.utils.inference import InferenceRuntime
from tests.gt_utils import UPDATE_GT, verify_detection

# Ground-truth file stem -> model class
MODELS: dict[str, type[PaddlePaddleLayoutModel]] = {
    "pp_doclayoutv3": PaddlePaddleDocLayoutV3Model,
    "pp_doclayoutv4": PaddlePaddleDocLayoutV4Model,
}


@pytest.fixture
def test_image() -> NDArray[np.uint8]:
    return read_image(Path(__file__).parent / "data" / "images" / "layout.png")


@pytest.mark.parametrize("runtime", list(InferenceRuntime))
@pytest.mark.parametrize("model_name", MODELS.keys())
def test_layout(model_name: str, runtime: InferenceRuntime, test_image: NDArray) -> None:
    model = MODELS[model_name](runtime=runtime)
    result = model([test_image])

    # The ground truth comes from Transformers, the other runtimes are compared to it
    verify_detection(
        Path(__file__).parent / "data" / "gt" / f"{model_name}.json",
        result[0],
        UPDATE_GT and runtime == InferenceRuntime.TRANSFORMERS,
        with_class=True,
    )
