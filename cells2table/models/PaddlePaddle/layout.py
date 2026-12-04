from typing import ClassVar, override

import numpy as np
from numpy.typing import NDArray

from cells2table.models.PaddlePaddle.detection import PaddlePaddleDetectionModel


class PaddlePaddleLayoutModel(PaddlePaddleDetectionModel):
    """Base class for PaddlePaddle's PP-DocLayout family of layout detection models."""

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

    _input_shape = (800, 800)

    _onnx_path = "inference.onnx"


class PaddlePaddleDocLayoutV3Model(PaddlePaddleLayoutModel):
    """PP-DocLayoutV3 layout detection model from PaddlePaddle.

    Its ONNX detections also have the reading order as their last column, which is not used.
    """

    _onnx_repo = "PaddlePaddle/PP-DocLayoutV3_onnx"
    _transformers_repo = "PaddlePaddle/PP-DocLayoutV3_safetensors"


class PaddlePaddleDocLayoutV4Model(PaddlePaddleLayoutModel):
    """PP-DocLayoutV4 layout detection model from PaddlePaddle.

    The model predicts quadrilaterals, which are converted to their enclosing boxes.
    """

    _onnx_repo = "PaddlePaddle/PP-DocLayoutV4_onnx"
    _transformers_repo = "PaddlePaddle/PP-DocLayoutV4_safetensors"

    @staticmethod
    @override
    def _onnx_boxes(detections: NDArray) -> NDArray:
        # Columns: class id, score, then the (x, y) of the four corners, clockwise from top-left
        corners = detections[:, 2:10].reshape(-1, 4, 2)
        return np.concatenate((corners.min(axis=1), corners.max(axis=1)), axis=1)
