"""Docling layout plugin for PP-DocLayoutV3."""

from typing import ClassVar

from cells2table.docling.layout import (
    CustomDoclingLayoutModel,
    CustomDoclingLayoutOptions,
    _confidence_threshold_field,
)
from cells2table.models.PaddlePaddle import PaddlePaddleDocLayoutV3Model


class CustomDoclingPPDocLayoutV3Options(CustomDoclingLayoutOptions):
    kind: ClassVar[str] = "ppdoclayoutv3"

    confidence_threshold: float = _confidence_threshold_field("PPDOCLAYOUTV3_CONFIDENCE_THRESHOLD")


class CustomDoclingPPDocLayoutV3Model(CustomDoclingLayoutModel):
    _model_cls = PaddlePaddleDocLayoutV3Model

    @classmethod
    def get_options_type(cls) -> type[CustomDoclingPPDocLayoutV3Options]:
        return CustomDoclingPPDocLayoutV3Options


# Plugin factory
def layout_engines():
    return {"layout_engines": [CustomDoclingPPDocLayoutV3Model]}
