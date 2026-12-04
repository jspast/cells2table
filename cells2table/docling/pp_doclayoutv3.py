"""Docling layout plugin for PP-DocLayoutV3."""

from typing import ClassVar

from cells2table.docling.layout import CustomDoclingLayoutModel, CustomDoclingLayoutOptions
from cells2table.models.PaddlePaddle import PaddlePaddleDocLayoutV3Model


class CustomDoclingPPDocLayoutV3Options(CustomDoclingLayoutOptions):
    kind: ClassVar[str] = "ppdoclayoutv3"


class CustomDoclingPPDocLayoutV3Model(CustomDoclingLayoutModel):
    _model_cls = PaddlePaddleDocLayoutV3Model
    _options_cls = CustomDoclingPPDocLayoutV3Options


# Plugin factory
def layout_engines():
    return {"layout_engines": [CustomDoclingPPDocLayoutV3Model]}
