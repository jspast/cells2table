from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

from numpy.typing import NDArray

from cells2table.models.tasks.base import BaseModel
from cells2table.utils.download import DownloadOption, DownloadPlatform
from cells2table.utils.inference import InferenceRuntime


class ONNXModel(BaseModel, ABC):
    """Base interface for models run from an ONNX file, by ONNX Runtime or OpenCV."""

    _onnx_repo: ClassVar[str]
    _onnx_path: ClassVar[str]
    _onnx_input_names: ClassVar[tuple[str, ...]]
    _onnx_output_names: ClassVar[tuple[str, ...]]

    _onnx_infer: Callable[[Sequence[NDArray]], list[NDArray]]
    """Run the ONNX model on inputs ordered as `_onnx_input_names`. Set by the runtime."""

    @classmethod
    def download_options(cls, runtime: InferenceRuntime) -> list[DownloadOption]:
        if runtime in (InferenceRuntime.ONNXRUNTIME, InferenceRuntime.OPENCV):
            return [DownloadOption(DownloadPlatform.HUGGINGFACE, cls._onnx_repo, (cls._onnx_path,))]
        return super().download_options(runtime)

    @abstractmethod
    def _onnx_run(self, input: Any, *args, **kwargs):
        """Run inference with `_onnx_infer`, including pre- and postprocessing."""
