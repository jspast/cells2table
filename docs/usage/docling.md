# Docling

[Docling](https://docling-project.github.io/docling/) is a great Python library for parsing documents of diverse formats.
It features a [plugins system](https://docling-project.github.io/docling/concepts/plugins/) that allows extending its capabilities with custom models.

Using Docling is the recommended way to integrate our pipelines and models in a complete pipeline, with native text extraction from PDFs, OCR, picture annotation, serialization to formats such as Markdown, and hierarchical chunking.

## CLI

Starting from Docling [v2.120.0](https://github.com/docling-project/docling/releases/tag/v2.120.0), table structure and layout plugins can be used directly with `docling` CLI.

To check the available external plugins, one can run:

``` sh
docling --show-external-plugins
```

If cells2table is properly installed, it should show some plugins:

```
           Available layout engines
┏━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┓
┃          Name ┃ Plugin        ┃ Package     ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━┩
│ ppdoclayoutv3 │ ppdoclayoutv3 │ cells2table │
│ ppdoclayoutv4 │ ppdoclayoutv4 │ cells2table │
└───────────────┴───────────────┴─────────────┘
          Available table engines
┏━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━┓
┃        Name ┃ Plugin      ┃ Package     ┃
┡━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━┩
│ cells2table │ cells2table │ cells2table │
└─────────────┴─────────────┴─────────────┘
```

Each layout plugin runs a different model: `ppdoclayoutv3` ([PP-DocLayoutV3](../models/pp_doclayoutv3.md)) and `ppdoclayoutv4` ([PP-DocLayoutV4](../models/pp_doclayoutv4.md)).

Those plugins can then be used easily:

``` sh
docling --allow-external-plugins --table-structure-engine=cells2table --layout-engine=ppdoclayoutv4 <source>
```

## Python

Using from Python is also easy:

``` python hl_lines="15-17"
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import (
    DocumentConverter,
    ImageFormatOption,
    PdfFormatOption,
)

from cells2table.docling import (
    CustomDoclingPPDocLayoutV4Options,
    CustomDoclingTableStructureOptions,
)

pipeline_options = PdfPipelineOptions(
    allow_external_plugins=True,
    layout_options=CustomDoclingPPDocLayoutV4Options(),
    table_structure_options=CustomDoclingTableStructureOptions(),
)

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        InputFormat.IMAGE: ImageFormatOption(pipeline_options=pipeline_options),
    }
)

result = converter.convert("path/to/document.pdf")
print(result.document.export_to_markdown())
```
