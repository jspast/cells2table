from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from cells2table.models.tasks.base import BaseModel, Prediction


@dataclass(frozen=True, slots=True)
class Detection(Prediction):
    """Result type for object detection.

    Attributes:
        confidence: Confidence score (0-1).
        bbox: Bounding box as [x_min, y_min, x_max, y_max] array.
    """

    bbox: np.ndarray


@dataclass(frozen=True, slots=True)
class ClassifiedDetection(Detection):
    """Result type for object detection with classification.

    Attributes:
        confidence: Confidence score (0-1).
        bbox: Bounding box as [x_min, y_min, x_max, y_max] array.
        id: Class ID.
    """

    id: int


def filter_detections(
    detections: Iterable[Detection | ClassifiedDetection],
    conf_threshold: float,
) -> list[Detection | ClassifiedDetection]:
    """Filter detections by confidence threshold.

    Args:
        detections: List of detections.
        conf_threshold: Minimum confidence score (0-1).

    Returns:
        Filtered detections above threshold.
    """
    return [d for d in detections if d.confidence > conf_threshold]


class DetectionModel(BaseModel, ABC):
    """Base interface for object detection models."""

    @abstractmethod
    def __call__(
        self,
        input: Any,
        conf_threshold: float = 0.5,
    ) -> Sequence[Iterator[Detection]]:
        """Run detection inference.

        Args:
            input: List of images.
            conf_threshold: Minimum confidence threshold (0-1).

        Returns:
            List of iterators, one per image, yielding Detection objects.
        """


class ClassifiedDetectionModel(DetectionModel, ABC):
    """Base interface for detection models with class labels.

    Attributes:
        id2label: Mapping from class ID to human-readable label.
    """

    id2label: ClassVar[dict[int, str]]

    @abstractmethod
    def __call__(
        self,
        input: Any,
        conf_threshold: float = 0.5,
    ) -> Sequence[Iterator[ClassifiedDetection]]:
        """Run detection inference with classification.

        Args:
            input: List of images.
            conf_threshold: Minimum confidence threshold (0-1).

        Returns:
            List of iterators, one per image, yielding ClassifiedDetection objects.
        """
