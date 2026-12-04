"""Tests for layout Docling plugins."""

import importlib
import importlib.metadata as im
from pathlib import Path

import pytest
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, PipelineOptions
from docling.document_converter import (
    DocumentConverter,
    ImageFormatOption,
    PdfFormatOption,
)

from cells2table.docling import (
    CustomDoclingLayoutModel,
    CustomDoclingLayoutOptions,
    CustomDoclingPPDocLayoutV3Model,
    CustomDoclingPPDocLayoutV4Model,
)

from .gt_utils import verify_text

PLUGINS: dict[str, type[CustomDoclingLayoutModel]] = {
    "ppdoclayoutv3": CustomDoclingPPDocLayoutV3Model,
    "ppdoclayoutv4": CustomDoclingPPDocLayoutV4Model,
}


@pytest.fixture(params=PLUGINS.keys())
def plugin_name(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def model_cls(plugin_name: str) -> type[CustomDoclingLayoutModel]:
    return PLUGINS[plugin_name]


@pytest.fixture
def options(model_cls: type[CustomDoclingLayoutModel]) -> CustomDoclingLayoutOptions:
    return model_cls.get_options_type()()


def test_plugin_is_discoverable(plugin_name: str) -> None:
    """Test that the plugin is registered via entry points."""

    entry_points = im.entry_points(group="docling")
    names = [ep.name for ep in entry_points]
    assert plugin_name in names, f"Plugin '{plugin_name}' not found in entry points"


def test_model_initializes(
    plugin_name: str,
    model_cls: type[CustomDoclingLayoutModel],
    options: CustomDoclingLayoutOptions,
) -> None:
    """Test that the layout model can be initialized from its options."""

    # Check that options instance has the 'kind' field
    assert hasattr(options, "kind"), f"{type(options).__name__} must have a 'kind' field"
    assert options.kind == plugin_name, f"Expected kind='{plugin_name}', got '{options.kind}'"

    model = model_cls(
        artifacts_path=None,
        options=options,
        accelerator_options=AcceleratorOptions(),
    )
    assert model.options == options


def test_layout_engines_factory(
    plugin_name: str, model_cls: type[CustomDoclingLayoutModel]
) -> None:
    """Test that the plugin factory returns the model."""

    entry_point = next(ep for ep in im.entry_points(group="docling") if ep.name == plugin_name)
    engines = importlib.import_module(entry_point.value).layout_engines()
    assert "layout_engines" in engines
    assert engines["layout_engines"] == [model_cls]


@pytest.fixture
def pipeline_options(options: CustomDoclingLayoutOptions) -> PipelineOptions:
    return PdfPipelineOptions(
        allow_external_plugins=True,
        layout_options=options,
        do_ocr=False,
    )


@pytest.fixture
def converter(pipeline_options: PipelineOptions) -> DocumentConverter:
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=pipeline_options),
        },
    )


@pytest.fixture
def test_file_path() -> Path:
    return Path(__file__).parent / "data" / "images" / "layout.pdf"


@pytest.fixture
def gt_file_path(plugin_name: str) -> Path:
    return Path(__file__).parent / "data" / "gt" / f"{plugin_name.replace('pp', 'pp_', 1)}.md"


def test_conversion(converter: DocumentConverter, test_file_path: Path, gt_file_path: Path) -> None:
    result = converter.convert(test_file_path)
    md = result.document.export_to_markdown()

    verify_text(gt_file_path, md)
