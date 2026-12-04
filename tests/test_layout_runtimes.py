from pathlib import Path

import cv2
import pytest
from numpy.typing import NDArray

from cells2table.models.PaddlePaddle import (
    PaddlePaddleDocLayoutV3Model,
    PaddlePaddleDocLayoutV4Model,
    PaddlePaddleLayoutModel,
)
from cells2table.utils.inference import InferenceRuntime
from tests.gt_utils import verify_classifieddetection

MODELS: dict[str, type[PaddlePaddleLayoutModel]] = {
    "pp_doclayoutv3": PaddlePaddleDocLayoutV3Model,
    "pp_doclayoutv4": PaddlePaddleDocLayoutV4Model,
}


@pytest.fixture(params=MODELS.keys())
def model_name(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def model_cls(model_name: str) -> type[PaddlePaddleLayoutModel]:
    return MODELS[model_name]


@pytest.fixture
def test_file_path() -> Path:
    return Path(__file__).parent / "data" / "images" / "layout.png"


@pytest.fixture
def test_image(test_file_path: Path) -> NDArray:
    return cv2.imread(test_file_path)  # ty:ignore[invalid-explicit-return]


@pytest.fixture
def gt_file_path(model_name: str) -> Path:
    return Path(__file__).parent / "data" / "gt" / f"{model_name}.json"


def test_onnxruntime(
    model_cls: type[PaddlePaddleLayoutModel],
    test_image: NDArray,
    gt_file_path: Path,
) -> None:
    model = model_cls(runtime=InferenceRuntime.ONNXRUNTIME)
    result = model([test_image])
    verify_classifieddetection(gt_file_path, result[0], key="detection")


def test_opencv(
    model_cls: type[PaddlePaddleLayoutModel],
    test_image: NDArray,
    gt_file_path: Path,
) -> None:
    model = model_cls(runtime=InferenceRuntime.OPENCV)
    result = model([test_image])
    verify_classifieddetection(gt_file_path, result[0], False, key="detection")


def test_transformers(
    model_cls: type[PaddlePaddleLayoutModel],
    test_image: NDArray,
    gt_file_path: Path,
) -> None:
    model = model_cls(runtime=InferenceRuntime.TRANSFORMERS)
    result = model([test_image])
    verify_classifieddetection(gt_file_path, result[0], False, key="detection")
