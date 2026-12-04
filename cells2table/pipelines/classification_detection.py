import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, ClassVar

from cells2table.datamodels import Table
from cells2table.models.tasks import ClassificationModel, DetectionModel
from cells2table.models.tasks.detection import Detection, filter_detections
from cells2table.pipelines.base import BasePipeline
from cells2table.utils.inference import InferenceRuntime

logger = logging.getLogger(__name__)


class ClassificationDetectionPipeline(BasePipeline, ABC):
    """Base class for standard classification and detection pipelines.

    This pipeline first classifies each input image to select appropriate
    detection model, then runs detection on the classified images, and finally
    builds table structures from the detections.

    Attributes:
        classification_model: Model for table type classification.
        detection_models: List of detection models.
    """

    _classification_model_cls: ClassVar[type[ClassificationModel]]
    _detection_model_classes: ClassVar[tuple[type[DetectionModel], ...]]

    classification_model: ClassificationModel
    detection_models: list[DetectionModel]

    def __init__(
        self,
        models_path: Path | str | None = None,
        runtime: InferenceRuntime | None = None,
    ) -> None:
        """Initialize the pipeline models.

        Args:
            models_path: Directory with the weights of the models, each in a subdirectory named
                after its repository. If None, the weights are downloaded.
            runtime: Inference runtime. If None, it is selected automatically.
        """
        self.classification_model = self._classification_model_cls(models_path, runtime)
        self.detection_models = [cls(models_path, runtime) for cls in self._detection_model_classes]

    @classmethod
    def download(cls, runtime: InferenceRuntime, local_dir: Path | str | None = None) -> None:
        """Download the weights of all the pipeline models.

        Args:
            runtime: Inference runtime the weights are for.
            local_dir: Directory to download to. If None, the download platform's cache is used.
        """
        for model_cls in (cls._classification_model_cls, *cls._detection_model_classes):
            model_cls.download(runtime, local_dir)

    def __call__(
        self, input: Sequence[Any], conf_threshold: float = 0.5, **kwargs
    ) -> Iterable[Table]:
        """Run the pipeline on input images.

        Args:
            input: Sequence of input images (BGR format, uint8).
            conf_threshold: Confidence threshold for detections (0-1).

        Returns:
            Iterable of Table objects with computed structure.
        """
        model_idxs = []

        for i, c in enumerate(self.classification_model(input)):
            logger.info(
                "Image %d classified as '%s' with %.4f confidence",
                i,
                self.classification_model.id2label[c.id],
                c.confidence,
            )
            model_idxs.append(self.assigned_model_idx(c.id))

        # Run each detection model on the images assigned to it
        detections: list[Iterator[Iterator[Detection]]] = []
        for model_idx, model in enumerate(self.detection_models):
            images = [img for img, idx in zip(input, model_idxs) if idx == model_idx]
            detections.append(iter(model(images, conf_threshold) if images else []))

        for model_idx in model_idxs:
            yield Table.from_detections(next(detections[model_idx]))

    def debug(
        self,
        image,
        detection_model_idx: int | None = None,
    ) -> tuple[Table, list[Detection]]:
        """Debug pipeline by returning unfiltered detections.

        Args:
            image: Input image.
            detection_model_idx: Force specific detection model. If None, use classifier.

        Returns:
            Tuple of (Table with threshold filtering, all raw detections).
        """
        if detection_model_idx is None:
            c = self.classification_model([image])[0]
            logger.info(
                "Image classified as '%s' with %.4f confidence",
                self.classification_model.id2label[c.id],
                c.confidence,
            )

            model_idx = self.assigned_model_idx(c.id)
        else:
            model_idx = detection_model_idx

        detections = list(self.detection_models[model_idx]([image], 0.0)[0])

        table = Table.from_detections(filter_detections(detections, 0.5))

        return table, detections

    @staticmethod
    @abstractmethod
    def assigned_model_idx(pred_class_id: int) -> int:
        """Map classification result to detection model index.

        Args:
            pred_class_id: Class ID from classification model.

        Returns:
            Index of detection model to use.
        """
