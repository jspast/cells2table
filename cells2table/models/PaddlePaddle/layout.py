import logging
from abc import abstractmethod
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import ClassVar, override

import cv2
import numpy as np
from numpy.typing import NDArray

from cells2table.models.runtimes import ONNXRuntimeModel, OpenCVModel, TransformersModel
from cells2table.models.tasks import ClassifiedDetection, ClassifiedDetectionModel
from cells2table.utils.download import DownloadOption, DownloadPlatform
from cells2table.utils.inference import InferenceRuntime

logger = logging.getLogger(__name__)


class PaddlePaddleLayoutModel(
    ClassifiedDetectionModel, ONNXRuntimeModel, OpenCVModel, TransformersModel
):
    """Base class for PaddlePaddle's PP-DocLayout family of layout detection models.

    Subclasses define where the weights are downloaded from and how to decode the boxes from the
    raw ONNX output (`_onnx_boxes`).
    """

    _max_detections = 300
    _input_shape = (800, 800)

    _onnx_input_names = ("im_shape", "image", "scale_factor")
    _onnx_output_names = ("fetch_name_0", "fetch_name_1")

    _onnx_dirname: ClassVar[str]
    _transformers_dirname: ClassVar[str]

    id2label: ClassVar[dict[int, str]] = {
        0: "abstract",
        1: "algorithm",
        2: "aside_text",
        3: "chart",
        4: "content",
        5: "display_formula",
        6: "doc_title",
        7: "figure_title",
        8: "footer",
        9: "footer_image",
        10: "footnote",
        11: "formula_number",
        12: "header",
        13: "header_image",
        14: "image",
        15: "inline_formula",
        16: "number",
        17: "paragraph_title",
        18: "reference",
        19: "reference_content",
        20: "seal",
        21: "table",
        22: "text",
        23: "vertical_text",
        24: "vision_footnote",
    }

    def __init__(
        self,
        model_path: Path | str | None = None,
        runtime: InferenceRuntime | None = None,
    ) -> None:
        super().__init__(model_path, runtime)

        match self._runtime:
            case InferenceRuntime.ONNXRUNTIME:
                self._onnxruntime_init(model_path)
                self._run_fn = self._onnxruntime_run
            case InferenceRuntime.OPENCV:
                self._opencv_init(model_path)
                self._run_fn = self._opencv_run
            case InferenceRuntime.TRANSFORMERS:
                self._transformers_init(model_path)
                self._run_fn = self._transformers_run
            case _:
                raise ValueError(
                    f"Unsupported runtime '{self._runtime}' for model {self.__class__}"
                )

    @override
    def _transformers_init(self, model_path: Path | str | None = None) -> None:
        super()._transformers_init(model_path=model_path)

        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self._transformers_model = AutoModelForObjectDetection.from_pretrained(self.model_path)
        self._transformers_processor = AutoImageProcessor.from_pretrained(self.model_path)

    def __call__(
        self,
        input: Sequence[NDArray[np.uint8]],
        conf_threshold: float = 0.5,
    ) -> list[Iterator[ClassifiedDetection]]:
        return self._run_fn(input, conf_threshold)

    @classmethod
    def _onnx_preprocess(cls, input: Sequence[NDArray[np.uint8]]) -> NDArray:
        out = np.empty((len(input), 3, cls._input_shape[0], cls._input_shape[1]), dtype=np.float32)

        for i, img in enumerate(input):
            resized = cv2.resize(img, cls._input_shape, interpolation=cv2.INTER_CUBIC)
            out[i] = resized.transpose(2, 0, 1) * (1.0 / 255.0)

        return out

    @staticmethod
    @abstractmethod
    def _onnx_boxes(detections: NDArray) -> NDArray:
        """Extract boxes from raw ONNX detections.

        Args:
            detections: Raw detections, one row per detection, with the class id and score in the
                first two columns.

        Returns:
            Boxes as an (N, 4) array of [x_min, y_min, x_max, y_max].
        """

    @classmethod
    def _onnx_postprocess(
        cls,
        pred: Sequence,
        scale_factors: Sequence[tuple[int, int] | NDArray],
        conf_threshold: float,
    ) -> list[Iterator[ClassifiedDetection]]:
        last_cell_idx = 0
        cells = pred[0]

        generators = []

        for i, count in enumerate(pred[1]):
            c = cells[last_cell_idx : last_cell_idx + count]
            c = c[c[:, 1] > conf_threshold]
            last_cell_idx += count

            if not c.size:
                generators.append(iter([]))
                continue

            sx, sy = scale_factors[i]
            ids = c[:, 0]
            scores = c[:, 1]
            boxes = cls._onnx_boxes(c)
            boxes[:, [0, 2]] *= sy
            boxes[:, [1, 3]] *= sx

            generators.append(
                (ClassifiedDetection(score, box, id) for score, box, id in zip(scores, boxes, ids))
            )

        return generators

    def _onnxruntime_run(
        self,
        input: Sequence[NDArray[np.uint8]],
        conf_threshold: float = 0.5,
    ) -> list[Iterator[ClassifiedDetection]]:
        logger.debug("Started preprocessing")

        original_shapes = np.asarray([img.shape[:2] for img in input], dtype=np.float32)
        scale_factors = original_shapes / np.asarray(self._input_shape, dtype=np.float32)
        imgs = self._onnx_preprocess(input)

        input_dict = dict(zip(self._onnx_input_names, [original_shapes, imgs, scale_factors]))

        logger.debug("Done preprocessing")
        logger.debug("Started running the model")

        output = self._onnxruntime_session.run(self._onnx_output_names, input_dict)

        logger.debug("Done running the model")
        logger.debug("Started postprocessing")

        result = self._onnx_postprocess(output, scale_factors, conf_threshold)

        logger.debug("Done postprocessing")

        return result

    def _opencv_run(
        self,
        input: Sequence[NDArray[np.uint8]],
        conf_threshold: float = 0.5,
    ) -> list[Iterator[ClassifiedDetection]]:
        logger.debug("Started preprocessing")

        original_shapes = np.asarray([img.shape[:2] for img in input], dtype=np.float32)
        scale_factors = original_shapes / np.asarray(self._input_shape, dtype=np.float32)
        imgs = self._onnx_preprocess(input)

        self._opencv_net.setInput(original_shapes, name="im_shape")
        self._opencv_net.setInput(imgs, name="image")
        self._opencv_net.setInput(scale_factors, name="scale_factor")

        logger.debug("Done preprocessing")
        logger.debug("Started running the model")

        output = self._opencv_net.forward()

        logger.debug("Done running the model")
        logger.debug("Started postprocessing")

        result = self._onnx_postprocess(
            [output, np.repeat(self._max_detections, len(input))],
            scale_factors,
            conf_threshold,
        )

        logger.debug("Done postprocessing")

        return result

    def _transformers_run(
        self,
        input: Sequence[NDArray[np.uint8]],
        conf_threshold: float = 0.5,
    ) -> list[Iterator[ClassifiedDetection]]:
        logger.debug("Started preprocessing")

        inputs = self._transformers_processor(
            images=input,
            return_tensors="pt",
        ).to(self._transformers_model.device)

        logger.debug("Done preprocessing")
        logger.debug("Started running the model")

        output = self._transformers_model(**inputs)

        logger.debug("Done running the model")
        logger.debug("Started postprocessing")

        result = self._transformers_processor.post_process_object_detection(
            output, conf_threshold, target_sizes=[img.shape[:2] for img in input]
        )

        # TODO: Extract reading order
        generators = []
        for res in result:
            generators.append(
                ClassifiedDetection(score.item(), box.detach().numpy(), class_id.item())
                for score, box, class_id in zip(res["scores"], res["boxes"], res["labels"])
            )

        logger.debug("Done postprocessing")

        return generators


class PaddlePaddleDocLayoutV3Model(PaddlePaddleLayoutModel):
    """PP-DocLayoutV3 layout detection model from PaddlePaddle."""

    _onnx_repo: ClassVar[str] = "PaddlePaddle/PP-DocLayoutV3_onnx"
    _onnx_path: ClassVar[str] = "inference.onnx"
    _onnx_download_options: ClassVar[list[DownloadOption]] = [
        DownloadOption(DownloadPlatform.HUGGINGFACE, _onnx_repo, (_onnx_path,)),
    ]
    _onnx_dirname = "PaddlePaddle--PP-DocLayoutV3_onnx"

    _transformers_repo: ClassVar[str] = "PaddlePaddle/PP-DocLayoutV3_safetensors"
    _transformers_download_options: ClassVar[list[DownloadOption]] = [
        DownloadOption(DownloadPlatform.HUGGINGFACE, _transformers_repo),
    ]
    _transformers_dirname = "PaddlePaddle--PP-DocLayoutV3_safetensors"

    @staticmethod
    @override
    def _onnx_boxes(detections: NDArray) -> NDArray:
        # Columns: class id, score, x_min, y_min, x_max, y_max, reading order
        return detections[:, 2:6]


class PaddlePaddleDocLayoutV4Model(PaddlePaddleLayoutModel):
    """PP-DocLayoutV4 layout detection model from PaddlePaddle.

    The model predicts quadrilaterals, which are converted to their enclosing boxes.
    """

    _onnx_repo: ClassVar[str] = "PaddlePaddle/PP-DocLayoutV4_onnx"
    _onnx_path: ClassVar[str] = "inference.onnx"
    _onnx_download_options: ClassVar[list[DownloadOption]] = [
        DownloadOption(DownloadPlatform.HUGGINGFACE, _onnx_repo, (_onnx_path,)),
    ]
    _onnx_dirname = "PaddlePaddle--PP-DocLayoutV4_onnx"

    _transformers_repo: ClassVar[str] = "PaddlePaddle/PP-DocLayoutV4_safetensors"
    _transformers_download_options: ClassVar[list[DownloadOption]] = [
        DownloadOption(DownloadPlatform.HUGGINGFACE, _transformers_repo),
    ]
    _transformers_dirname = "PaddlePaddle--PP-DocLayoutV4_safetensors"

    @staticmethod
    @override
    def _onnx_boxes(detections: NDArray) -> NDArray:
        # Columns: class id, score, then the (x, y) of the four corners, clockwise from top-left
        corners = detections[:, 2:10].reshape(-1, 4, 2)
        return np.concatenate((corners.min(axis=1), corners.max(axis=1)), axis=1)
