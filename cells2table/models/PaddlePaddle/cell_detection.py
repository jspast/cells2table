from typing import ClassVar

from cells2table.models.PaddlePaddle.detection import PaddlePaddleDetectionModel


class PaddlePaddleCellDetectionModel(PaddlePaddleDetectionModel):
    """Table cell detection model (RT-DETR-L) from PaddlePaddle."""

    id2label: ClassVar[dict[int, str]] = {0: "cell"}

    _input_shape = (640, 640)

    _onnx_repo = "jspast/paddlepaddle-table-models-onnx"


class PaddlePaddleWiredCellDetectionModel(PaddlePaddleCellDetectionModel):
    """Cell detection model for tables with visible borders."""

    _onnx_path = "wired_table_cell_det.onnx"
    _transformers_repo = "PaddlePaddle/RT-DETR-L_wired_table_cell_det_safetensors"


class PaddlePaddleWirelessCellDetectionModel(PaddlePaddleCellDetectionModel):
    """Cell detection model for tables without visible borders."""

    _onnx_path = "wireless_table_cell_det.onnx"
    _transformers_repo = "PaddlePaddle/RT-DETR-L_wireless_table_cell_det_safetensors"
