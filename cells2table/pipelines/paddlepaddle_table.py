from cells2table.models.PaddlePaddle import (
    PaddlePaddleTableClassificationModel,
    PaddlePaddleWiredCellDetectionModel,
    PaddlePaddleWirelessCellDetectionModel,
)
from cells2table.pipelines.classification_detection import ClassificationDetectionPipeline
from cells2table.utils.inference import InferenceRuntime


class PaddlePaddleTablePipeline(ClassificationDetectionPipeline):
    """Complete table detection pipeline using PaddlePaddle models.

    This pipeline combines table classification (wired vs. wireless) with
    cell detection.

    The wired detection model is used for tables with visible borders,
    while the wireless model is used for tables without visible borders.
    """

    _default_runtime = InferenceRuntime.ONNXRUNTIME

    _classification_model_cls = PaddlePaddleTableClassificationModel
    _detection_model_classes = (
        PaddlePaddleWiredCellDetectionModel,
        PaddlePaddleWirelessCellDetectionModel,
    )

    @staticmethod
    def assigned_model_idx(pred_class_id: int) -> int:
        """Map classification result to detection model.

        Args:
            pred_class_id: Class ID (0=wired, 1=wireless).

        Returns:
            Detection model index (0 for wired, 1 for wireless).
        """

        return pred_class_id
