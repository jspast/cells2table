import os
from typing import Annotated, Any, ClassVar

from pydantic import BaseModel, Field, model_validator


class ConfidenceThresholdOptions(BaseModel):
    """Options with a confidence threshold for detections.

    The threshold defaults to the `<KIND>_CONFIDENCE_THRESHOLD` environment variable, if set
    (e.g. `PPDOCLAYOUTV4_CONFIDENCE_THRESHOLD`), or else 0.5.
    """

    kind: ClassVar[str]

    confidence_threshold: Annotated[
        float,
        Field(ge=0.0, le=1.0, description="Minimum confidence score to keep a detection."),
    ] = 0.5

    @model_validator(mode="before")
    @classmethod
    def _confidence_threshold_from_env(cls, data: Any) -> Any:
        if isinstance(data, dict) and "confidence_threshold" not in data:
            env_value = os.environ.get(f"{cls.kind.upper()}_CONFIDENCE_THRESHOLD")
            if env_value is not None:
                return {**data, "confidence_threshold": env_value}
        return data
