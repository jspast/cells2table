"""Docling layout plugin for PP-DocLayoutV4."""

from typing import ClassVar

from cells2table.docling.layout import CustomDoclingLayoutModel, CustomDoclingLayoutOptions
from cells2table.models.PaddlePaddle import PaddlePaddleDocLayoutV4Model


class CustomDoclingPPDocLayoutV4Options(CustomDoclingLayoutOptions):
    kind: ClassVar[str] = "ppdoclayoutv4"


class CustomDoclingPPDocLayoutV4Model(CustomDoclingLayoutModel):
    _model_cls = PaddlePaddleDocLayoutV4Model
    _options_cls = CustomDoclingPPDocLayoutV4Options


# Plugin factory
def layout_engines():
    return {"layout_engines": [CustomDoclingPPDocLayoutV4Model]}
