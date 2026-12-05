"""Tests for running models and pipelines on several images at once."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from cells2table.datamodels import Table
from cells2table.models.PaddlePaddle import (
    PaddlePaddleTableClassificationModel,
    PaddlePaddleWiredCellDetectionModel,
)
from cells2table.models.tasks import Classification, ClassificationModel
from cells2table.pipelines import DefaultTablePipeline
from cells2table.utils.image import read_image
from cells2table.utils.inference import InferenceRuntime


@pytest.fixture(scope="module")
def images() -> list[NDArray[np.uint8]]:
    # Images of different sizes, so each one is resized and rescaled differently
    images_dir = Path(__file__).parent / "data" / "images"
    return [read_image(images_dir / "wired.png"), read_image(images_dir / "layout.png")]


@pytest.mark.parametrize("runtime", list(InferenceRuntime))
def test_models_batch_matches_single(
    runtime: InferenceRuntime, images: list[NDArray[np.uint8]]
) -> None:
    classification_model = PaddlePaddleTableClassificationModel(runtime=runtime)
    batch = classification_model(images)
    single = [classification_model([img])[0] for img in images]

    assert [c.id for c in batch] == [c.id for c in single]
    np.testing.assert_allclose(
        [c.confidence for c in batch], [c.confidence for c in single], atol=1e-4
    )

    detection_model = PaddlePaddleWiredCellDetectionModel(runtime=runtime)
    batch = [list(dets) for dets in detection_model(images)]
    single = [list(detection_model([img])[0]) for img in images]

    for batch_dets, single_dets in zip(batch, single, strict=True):
        assert len(batch_dets) == len(single_dets)
        np.testing.assert_allclose(
            [d.bbox for d in batch_dets], [d.bbox for d in single_dets], atol=0.1
        )


class FixedClassificationModel(ClassificationModel):
    """Stand-in classification model that predicts the given classes, in order."""

    id2label = PaddlePaddleTableClassificationModel.id2label

    def __init__(self, class_ids: list[int]) -> None:
        # No weights to load
        self.class_ids = class_ids

    def __call__(self, input: list[NDArray[np.uint8]]) -> list[Classification]:
        assert len(input) == len(self.class_ids)
        return [Classification(np.float32(1.0), class_id) for class_id in self.class_ids]


def test_pipeline_routes_images_and_keeps_order(images: list[NDArray[np.uint8]]) -> None:
    pipeline = DefaultTablePipeline()

    # The same image is sent to both detection models, which give different results
    inputs = [images[0], images[0], images[1]]
    class_ids = [1, 0, 0]
    pipeline.classification_model = FixedClassificationModel(class_ids)

    tables = list(pipeline(inputs))

    expected = [
        Table.from_detections(pipeline.detection_models[pipeline.assigned_model_idx(c)]([img])[0])
        for img, c in zip(inputs, class_ids)
    ]
    assert tables == expected
    assert tables[0] != tables[1]
