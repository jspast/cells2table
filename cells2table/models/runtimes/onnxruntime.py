from abc import ABC
from collections.abc import Sequence
from typing import cast

from numpy.typing import NDArray

from cells2table.utils.inference import InferenceRuntime, enabled_inference_runtimes

try:
    import onnxruntime as ort

    HAS_ONNXRUNTIME = True
    enabled_inference_runtimes.add(InferenceRuntime.ONNXRUNTIME)

except ImportError:
    HAS_ONNXRUNTIME = False

from cells2table.models.runtimes.onnx import ONNXModel


class ONNXRuntimeModel(ONNXModel, ABC):
    """Base interface for ONNX Runtime models."""

    _onnxruntime_session: ort.InferenceSession

    def _onnxruntime_init(self) -> None:
        providers_priority = [
            "CUDAExecutionProvider",
            "MIGraphXExecutionProvider",
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ]
        available_providers = ort.get_available_providers()

        self._onnxruntime_session = ort.InferenceSession(
            self.model_path / self._onnx_path,
            providers=[p for p in providers_priority if p in available_providers],
        )
        self._onnx_infer = self._onnxruntime_infer
        self._run = self._onnx_run

    def _onnxruntime_infer(self, inputs: Sequence[NDArray]) -> list[NDArray]:
        # The models only have dense tensor outputs, which ONNX Runtime returns as arrays
        outputs = self._onnxruntime_session.run(
            self._onnx_output_names, dict(zip(self._onnx_input_names, inputs))
        )
        return cast(list[NDArray], outputs)

    @classmethod
    def supported_inference_runtimes(cls) -> list[InferenceRuntime]:
        runtimes = super().supported_inference_runtimes()
        runtimes.insert(0, InferenceRuntime.ONNXRUNTIME)
        return runtimes
