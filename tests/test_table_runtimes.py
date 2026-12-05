from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from cells2table.pipelines import DefaultTablePipeline
from cells2table.pipelines.classification_detection import ClassificationDetectionPipeline
from cells2table.utils.image import read_image
from cells2table.utils.inference import InferenceRuntime
from tests.gt_utils import UPDATE_GT, verify_classification, verify_detection

# Detection model index -> ground-truth key
DETECTION_KEYS = {0: "detection_wired", 1: "detection_wireless"}


@pytest.fixture(scope="module", params=list(InferenceRuntime))
def pipeline(request: pytest.FixtureRequest) -> ClassificationDetectionPipeline:
    return DefaultTablePipeline(runtime=request.param)


@pytest.fixture
def update_gt(pipeline: ClassificationDetectionPipeline) -> bool:
    # The ground truth comes from Transformers, the other runtimes are compared to it
    return UPDATE_GT and pipeline.classification_model.runtime == InferenceRuntime.TRANSFORMERS


@pytest.fixture
def test_image() -> NDArray[np.uint8]:
    return read_image(Path(__file__).parent / "data" / "images" / "wired.png")


@pytest.fixture
def gt_file_path() -> Path:
    return Path(__file__).parent / "data" / "gt" / "wired.json"


def test_classification(
    pipeline: ClassificationDetectionPipeline,
    test_image: NDArray,
    gt_file_path: Path,
    update_gt: bool,
) -> None:
    result = pipeline.classification_model([test_image])
    verify_classification(gt_file_path, result[0], update_gt)


@pytest.mark.parametrize("model_idx", DETECTION_KEYS.keys())
def test_detection(
    pipeline: ClassificationDetectionPipeline,
    model_idx: int,
    test_image: NDArray,
    gt_file_path: Path,
    update_gt: bool,
) -> None:
    result = pipeline.detection_models[model_idx]([test_image])
    verify_detection(gt_file_path, result[0], update_gt, key=DETECTION_KEYS[model_idx])
