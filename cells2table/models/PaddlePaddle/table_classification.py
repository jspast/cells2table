import logging
from collections.abc import Sequence
from typing import ClassVar, override

import cv2
import numpy as np
from numpy.typing import NDArray

from cells2table.models.runtimes import ONNXRuntimeModel, OpenCVModel, TransformersModel
from cells2table.models.tasks import Classification, ClassificationModel
from cells2table.utils.image import bgr_to_rgb

logger = logging.getLogger(__name__)


class PaddlePaddleTableClassificationModel(
    ClassificationModel, ONNXRuntimeModel, OpenCVModel, TransformersModel
):
    """Table classification model (PP-LCNet) from PaddlePaddle: wired or wireless."""

    id2label: ClassVar[dict[int, str]] = {0: "wired", 1: "wireless"}

    _onnx_repo = "jspast/paddlepaddle-table-models-onnx"
    _onnx_path = "table_cls.onnx"
    _onnx_input_names = ("x",)
    _onnx_output_names = ("fetch_name_0",)

    _transformers_repo = "PaddlePaddle/PP-LCNet_x1_0_table_cls_safetensors"

    @override
    def _transformers_init(self) -> None:
        super()._transformers_init()

        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self._transformers_model = AutoModelForImageClassification.from_pretrained(self.model_path)
        self._transformers_processor = AutoImageProcessor.from_pretrained(self.model_path)

    def __call__(self, input: Sequence[NDArray[np.uint8]]) -> list[Classification]:
        return self._run(input)

    @classmethod
    def _onnx_preprocess(cls, input: Sequence[NDArray[np.uint8]]) -> NDArray:
        """PP-LCNet image preprocessing pipeline, matching PaddleX.

        The image is resized by its shorter edge with OpenCV's bilinear interpolation,
        center-cropped, converted to RGB and normalized with the ImageNet mean and std.

        The Transformers image processor differs from PaddleX: it resizes with an antialiased
        bilinear interpolation, which changes the confidence noticeably.

        Args:
            input: Sequence of HxWxC uint8 images (C=3, assumed BGR).

        Output:
            list of CxHxW float32 tensors (RGB order), normalized with PP-LCNet mean/std.
        """
        resize_short = 256  # shorter edge after resize
        crop_size = 224  # center crop size

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        out = np.empty((len(input), 3, crop_size, crop_size), dtype=np.float32)

        for i, img in enumerate(input):
            if img.ndim != 3 or img.shape[2] != 3:
                raise ValueError(f"Expected HxWx3 image, got shape={img.shape}")
            if img.dtype != np.uint8:
                raise ValueError(f"Expected uint8 image, got dtype={img.dtype}")

            # Resize while preserving aspect ratio using the shorter edge as reference
            h, w = img.shape[:2]
            scale = resize_short / min(h, w)
            new_size = (round(w * scale), round(h * scale))
            resized = np.asarray(
                cv2.resize(img, new_size, interpolation=cv2.INTER_LINEAR), dtype=np.uint8
            )

            # Center-crop
            top = (new_size[1] - crop_size) // 2
            left = (new_size[0] - crop_size) // 2
            cropped = bgr_to_rgb(resized[top : top + crop_size, left : left + crop_size])

            out[i] = (
                cropped.transpose(2, 0, 1).astype(np.float32) / 255.0 - mean[:, None, None]
            ) / std[:, None, None]

        return out

    @staticmethod
    def _postprocess(probs: NDArray) -> list[Classification]:
        return [Classification(p.max(), int(p.argmax())) for p in probs]

    def _onnx_run(self, input: Sequence[NDArray[np.uint8]]) -> list[Classification]:
        logger.debug("Started preprocessing")

        images = self._onnx_preprocess(input)

        logger.debug("Started running the model")

        (probs,) = self._onnx_infer([images])

        logger.debug("Started postprocessing")

        result = self._postprocess(probs)

        logger.debug("Done postprocessing")

        return result

    def _transformers_run(self, input: Sequence[NDArray[np.uint8]]) -> list[Classification]:
        logger.debug("Started preprocessing")

        import torch.nn.functional as F

        # The image processor expects BGR images, and converts them to RGB
        inputs = self._transformers_processor(images=input, return_tensors="pt").to(
            self._transformers_model.device
        )

        logger.debug("Started running the model")

        output = self._transformers_model(**inputs)

        logger.debug("Started postprocessing")

        probs = F.softmax(output.last_hidden_state, dim=-1).detach().numpy()
        result = self._postprocess(probs)

        logger.debug("Done postprocessing")

        return result
