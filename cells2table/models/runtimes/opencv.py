from abc import ABC
from collections.abc import Sequence

from numpy.typing import NDArray

from cells2table.utils.inference import InferenceRuntime, enabled_inference_runtimes

try:
    import cv2

    HAS_OPENCV = True
    enabled_inference_runtimes.add(InferenceRuntime.OPENCV)

except ImportError:
    HAS_OPENCV = False

from cells2table.models.runtimes.onnx import ONNXModel


class OpenCVModel(ONNXModel, ABC):
    """Base interface for OpenCV models."""

    _opencv_net: cv2.dnn.Net

    def _opencv_init(self) -> None:
        self._opencv_net = cv2.dnn.readNet(self.model_path / self._onnx_path)
        self._onnx_infer = self._opencv_infer
        self._run = self._onnx_run

    def _opencv_infer(self, inputs: Sequence[NDArray]) -> list[NDArray]:
        for name, value in zip(self._onnx_input_names, inputs):
            self._opencv_net.setInput(value, name)

        return list(self._opencv_net.forward(list(self._onnx_output_names)))

    @classmethod
    def supported_inference_runtimes(cls) -> list[InferenceRuntime]:
        runtimes = super().supported_inference_runtimes()
        runtimes.insert(0, InferenceRuntime.OPENCV)
        return runtimes
