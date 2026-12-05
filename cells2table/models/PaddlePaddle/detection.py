import logging
from collections.abc import Iterator, Sequence
from typing import ClassVar, override

import cv2
import numpy as np
from numpy.typing import NDArray

from cells2table.models.runtimes import ONNXRuntimeModel, OpenCVModel, TransformersModel
from cells2table.models.tasks import ClassifiedDetection, ClassifiedDetectionModel
from cells2table.utils.image import bgr_to_rgb

logger = logging.getLogger(__name__)


class PaddlePaddleDetectionModel(
    ClassifiedDetectionModel, ONNXRuntimeModel, OpenCVModel, TransformersModel
):
    """Base class for PaddlePaddle's DETR-based detection models (RT-DETR, PP-DocLayout).

    Input images are BGR, like the rest of the library, but the models expect RGB.

    The ONNX models take the original image shapes, the resized images and the scale factors.
    They return the detections of all images, one per row, followed by the number of detections
    of each image.
    """

    _input_shape: ClassVar[tuple[int, int]]

    _onnx_input_names = ("im_shape", "image", "scale_factor")
    _onnx_output_names = ("fetch_name_0", "fetch_name_1")

    @override
    def _transformers_init(self) -> None:
        super()._transformers_init()

        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self._transformers_model = AutoModelForObjectDetection.from_pretrained(self.model_path)
        self._transformers_processor = AutoImageProcessor.from_pretrained(self.model_path)

    def __call__(
        self,
        input: Sequence[NDArray[np.uint8]],
        conf_threshold: float = 0.5,
    ) -> list[Iterator[ClassifiedDetection]]:
        return self._run(input, conf_threshold)

    @staticmethod
    def _onnx_boxes(detections: NDArray) -> NDArray:
        """Extract boxes from raw ONNX detections.

        By default, the columns are the class id, score, x_min, y_min, x_max and y_max.

        Args:
            detections: Raw detections, one row per detection, with the class id and score in the
                first two columns.

        Returns:
            Boxes as an (N, 4) array of [x_min, y_min, x_max, y_max].
        """
        return detections[:, 2:6]

    @classmethod
    def _onnx_preprocess(cls, input: Sequence[NDArray[np.uint8]]) -> NDArray:
        out = np.empty((len(input), 3, *cls._input_shape), dtype=np.float32)

        for i, img in enumerate(input):
            resized = cv2.resize(bgr_to_rgb(img), cls._input_shape, interpolation=cv2.INTER_CUBIC)
            np.multiply(resized.transpose(2, 0, 1), np.float32(1.0 / 255.0), out=out[i])

        return out

    @classmethod
    def _onnx_postprocess(
        cls,
        detections: NDArray,
        counts: NDArray,
        scale_factors: NDArray,
        conf_threshold: float,
    ) -> list[Iterator[ClassifiedDetection]]:
        results = []

        for dets, (scale_h, scale_w) in zip(
            np.split(detections, np.cumsum(counts)[:-1]), scale_factors
        ):
            dets = dets[dets[:, 1] > conf_threshold]
            boxes = cls._onnx_boxes(dets) * (scale_w, scale_h, scale_w, scale_h)

            results.append(
                ClassifiedDetection(score, box, int(class_id))
                for class_id, score, box in zip(dets[:, 0], dets[:, 1], boxes)
            )

        return results

    def _onnx_run(
        self,
        input: Sequence[NDArray[np.uint8]],
        conf_threshold: float = 0.5,
    ) -> list[Iterator[ClassifiedDetection]]:
        logger.debug("Started preprocessing")

        original_shapes = np.asarray([img.shape[:2] for img in input], dtype=np.float32)
        scale_factors = original_shapes / np.asarray(self._input_shape, dtype=np.float32)
        images = self._onnx_preprocess(input)

        logger.debug("Started running the model")

        detections, counts = self._onnx_infer([original_shapes, images, scale_factors])

        logger.debug("Started postprocessing")

        result = self._onnx_postprocess(detections, counts, scale_factors, conf_threshold)

        logger.debug("Done postprocessing")

        return result

    def _transformers_run(
        self,
        input: Sequence[NDArray[np.uint8]],
        conf_threshold: float = 0.5,
    ) -> list[Iterator[ClassifiedDetection]]:
        logger.debug("Started preprocessing")

        images = [bgr_to_rgb(img) for img in input]
        inputs = self._transformers_processor(images=images, return_tensors="pt").to(
            self._transformers_model.device
        )

        logger.debug("Started running the model")

        output = self._transformers_model(**inputs)

        logger.debug("Started postprocessing")

        results = self._transformers_processor.post_process_object_detection(
            output, conf_threshold, target_sizes=[img.shape[:2] for img in input]
        )

        logger.debug("Done postprocessing")

        return [
            (
                ClassifiedDetection(score.item(), box.detach().numpy(), class_id.item())
                for score, box, class_id in zip(res["scores"], res["boxes"], res["labels"])
            )
            for res in results
        ]
