from abc import ABC, abstractmethod
from typing import Any, ClassVar

from cells2table.utils.inference import InferenceRuntime, enabled_inference_runtimes

try:
    from transformers import PreTrainedModel

    HAS_TRANSFORMERS = True
    enabled_inference_runtimes.add(InferenceRuntime.TRANSFORMERS)

except ImportError:
    HAS_TRANSFORMERS = False


from cells2table.models.tasks.base import BaseModel
from cells2table.utils.download import DownloadOption, DownloadPlatform


class TransformersModel(BaseModel, ABC):
    """Base interface for Transformers models.

    Subclasses extend `_transformers_init` to load `_transformers_model` and
    `_transformers_processor` from `model_path`.
    """

    _transformers_repo: ClassVar[str]

    _transformers_model: PreTrainedModel
    _transformers_processor: Any

    def _transformers_init(self) -> None:
        self._run = self._transformers_run

    @classmethod
    def download_options(cls, runtime: InferenceRuntime) -> list[DownloadOption]:
        if runtime == InferenceRuntime.TRANSFORMERS:
            return [DownloadOption(DownloadPlatform.HUGGINGFACE, cls._transformers_repo)]
        return super().download_options(runtime)

    @classmethod
    def supported_inference_runtimes(cls) -> list[InferenceRuntime]:
        runtimes = super().supported_inference_runtimes()
        runtimes.insert(0, InferenceRuntime.TRANSFORMERS)
        return runtimes

    @abstractmethod
    def _transformers_run(self, input: Any, *args, **kwargs):
        pass
