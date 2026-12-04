from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cells2table.utils.download import DownloadOption, select_download_option
from cells2table.utils.inference import InferenceRuntime, select_inference_runtime


class BaseModel(ABC):
    """Base interface for models of any type.

    Models mix in the runtime classes from `cells2table.models.runtimes`. For each runtime, they
    provide the download options of the weights and an `_<runtime>_init` method, which loads the
    weights from `model_path` and sets `_run`.
    """

    model_path: Path
    _run: Callable[..., Any]

    def __init__(
        self,
        model_path: Path | str | None = None,
        runtime: InferenceRuntime | None = None,
    ) -> None:
        """Load the model.

        Args:
            model_path: Directory with the model weights, or a directory with the weights of
                several models, each in a subdirectory named after its repository (see
                `DownloadOption.dirname`). If None, the weights are downloaded.
            runtime: Inference runtime. If None, it is selected automatically.
        """
        supported = self.supported_inference_runtimes()

        if runtime is None:
            self._runtime = select_inference_runtime(supported)
        elif runtime in supported:
            self._runtime = InferenceRuntime(runtime)
        else:
            raise ValueError(f"Unsupported runtime '{runtime}' for model {type(self).__name__}")

        self.model_path = self._resolve_model_path(model_path)
        getattr(self, f"_{self._runtime}_init")()

    @property
    def runtime(self) -> InferenceRuntime:
        return self._runtime

    @abstractmethod
    def __call__(self, input: Any):
        pass

    @classmethod
    def supported_inference_runtimes(cls) -> list[InferenceRuntime]:
        return []

    @classmethod
    def download_options(cls, runtime: InferenceRuntime) -> list[DownloadOption]:
        """Where the weights for the given runtime can be downloaded from."""
        raise ValueError(f"Unsupported runtime '{runtime}' for model {cls.__name__}")

    @classmethod
    def download(cls, runtime: InferenceRuntime, local_dir: Path | str | None = None) -> Path:
        """Download the weights for the given runtime.

        Args:
            runtime: Inference runtime the weights are for.
            local_dir: Directory to download to, in a subdirectory named after the repository.
                If None, the download platform's cache is used.

        Returns:
            Path to the downloaded weights.
        """
        option = select_download_option(cls.download_options(runtime))
        return option.download(
            local_dir=None if local_dir is None else Path(local_dir) / option.dirname
        )

    def _resolve_model_path(self, model_path: Path | str | None) -> Path:
        if model_path is None:
            return self.download(self._runtime)

        path = Path(model_path)
        for option in self.download_options(self._runtime):
            if (path / option.dirname).is_dir():
                return path / option.dirname

        return path


@dataclass(frozen=True, slots=True)
class Prediction:
    """Base result type for model predictions."""

    confidence: np.float32
