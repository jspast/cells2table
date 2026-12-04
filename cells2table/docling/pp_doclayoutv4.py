"""Docling layout plugin for PP-DocLayoutV4."""

from typing import ClassVar

from cells2table.docling.layout import (
    CustomDoclingLayoutModel,
    CustomDoclingLayoutOptions,
    _confidence_threshold_field,
)
from cells2table.models.PaddlePaddle import PaddlePaddleDocLayoutV4Model


class CustomDoclingPPDocLayoutV4Options(CustomDoclingLayoutOptions):
    kind: ClassVar[str] = "ppdoclayoutv4"

    confidence_threshold: float = _confidence_threshold_field("PPDOCLAYOUTV4_CONFIDENCE_THRESHOLD")


class CustomDoclingPPDocLayoutV4Model(CustomDoclingLayoutModel):
    _model_cls = PaddlePaddleDocLayoutV4Model

    @classmethod
    def get_options_type(cls) -> type[CustomDoclingPPDocLayoutV4Options]:
        return CustomDoclingPPDocLayoutV4Options


# Plugin factory
def layout_engines():
    return {"layout_engines": [CustomDoclingPPDocLayoutV4Model]}
