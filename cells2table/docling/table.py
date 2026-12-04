from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Annotated, ClassVar

import numpy

try:
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import Cluster, Page, Table, TableStructurePrediction
    from docling.datamodel.document import ConversionResult
    from docling.datamodel.pipeline_options import BaseTableStructureOptions
    from docling.datamodel.settings import settings
    from docling.models.base_table_model import BaseTableStructureModel
    from docling.utils.profiling import TimeRecorder
    from docling_core.types.doc.base import BoundingBox
    from docling_core.types.doc.document import TableCell
    from docling_core.types.doc.labels import DocItemLabel
    from docling_core.types.doc.page import TextCell
    from PIL import ImageDraw
    from pydantic import Field
    from rtree import index
except ImportError:
    raise ImportError("docling is not installed. Unable to initialize plugin.")

from cells2table.datamodels import Table as PluginTable
from cells2table.docling.options import ConfidenceThresholdOptions
from cells2table.pipelines import DefaultTablePipeline
from cells2table.utils.inference import InferenceRuntime
from cells2table.utils.visualize import rgb_to_bgr


def _match_texts(
    bboxes: list[BoundingBox],
    text_cells: list[TextCell],
    textcell_overlap: float,
) -> list[str]:
    """Return matched text for each bbox while preserving text-cell order."""
    if not bboxes:
        return []
    if not text_cells:
        return [""] * len(bboxes)

    p = index.Property()
    p.dimension = 2
    spatial_index = index.Index(properties=p)
    cell_bboxes: list[BoundingBox] = []

    for cell_idx, tc in enumerate(text_cells):
        tc_bbox = tc.rect.to_bounding_box()
        cell_bboxes.append(tc_bbox)
        if tc_bbox.area() > 0:
            spatial_index.insert(cell_idx, tc_bbox.as_tuple())

    matched_texts: list[str] = []
    for bbox in bboxes:
        overlapping = []
        for cell_idx in sorted(spatial_index.intersection(bbox.as_tuple())):
            tc_bbox = cell_bboxes[cell_idx]
            if (
                tc_bbox.get_intersection_bbox(bbox) is not None
                and tc_bbox.intersection_over_self(bbox) > textcell_overlap
            ):
                overlapping.append(text_cells[cell_idx].text.strip())
        matched_texts.append(" ".join(overlapping))

    return matched_texts


def build_docling_table(
    table: PluginTable,
    table_cluster: Cluster,
    page: Page,
    scale: float,
    textcell_overlap: float = 0.3,
) -> Table:
    origin = table_cluster.bbox
    bboxes = [
        BoundingBox(
            l=float(cell.bbox.l) / scale + origin.l,
            t=float(cell.bbox.t) / scale + origin.t,
            r=float(cell.bbox.r) / scale + origin.l,
            b=float(cell.bbox.b) / scale + origin.t,
        )
        for cell in table.cells
    ]
    texts = _match_texts(bboxes, table_cluster.cells, textcell_overlap)

    table_cells = []
    for cell, bbox, text in zip(table.cells, bboxes, texts):
        if not text.strip() and page._backend:
            text = page._backend.get_text_in_rect(bbox)

        table_cells.append(
            TableCell(
                bbox=bbox,
                row_span=cell.row_span,
                col_span=cell.col_span,
                start_row_offset_idx=cell.row,
                end_row_offset_idx=cell.row + cell.row_span,
                start_col_offset_idx=cell.col,
                end_col_offset_idx=cell.col + cell.col_span,
                text=text,
            )
        )

    return Table(
        otsl_seq=[],
        table_cells=table_cells,
        num_rows=table.num_rows,
        num_cols=table.num_cols,
        id=table_cluster.id,
        page_no=page.page_no,
        cluster=table_cluster,
        label=table_cluster.label,
    )


class CustomDoclingTableStructureOptions(ConfidenceThresholdOptions, BaseTableStructureOptions):
    kind: ClassVar[str] = "cells2table"

    runtime: Annotated[
        InferenceRuntime, Field(description="Inference runtime to use. Defaults to ONNXRuntime.")
    ] = DefaultTablePipeline._default_runtime


class CustomDoclingTableStructureModel(BaseTableStructureModel):
    def __init__(
        self,
        enabled: bool,
        artifacts_path: Path | None,
        options: CustomDoclingTableStructureOptions,
        accelerator_options: AcceleratorOptions,
        **kwargs,
    ):
        self.enabled = enabled

        if self.enabled:
            self.pipeline = DefaultTablePipeline(artifacts_path, options.runtime)

            self.options = options

            # TODO: decide how to deal with accelerator options
            # device = decide_device(accelerator_options.device)

            self.scale = 2.0  # Scale up table input images to 144 dpi

    @classmethod
    def get_options_type(cls) -> type[BaseTableStructureOptions]:
        return CustomDoclingTableStructureOptions

    def predict_tables(
        self,
        conv_res: ConversionResult,
        pages: Sequence[Page],
    ) -> Sequence[TableStructurePrediction]:

        pages = list(pages)
        predictions: list[TableStructurePrediction] = []

        table_images: list[numpy.ndarray] = []
        table_clusters: list[Cluster] = []
        cluster_page: list[int] = []

        for i, page in enumerate(pages):
            table_prediction = page.predictions.tablestructure or TableStructurePrediction()
            page.predictions.tablestructure = table_prediction
            predictions.append(table_prediction)

            if (
                page._backend is None
                or not page._backend.is_valid()
                or page.size is None
                or page.predictions.layout is None
            ):
                continue

            clusters = [
                cluster
                for cluster in page.predictions.layout.clusters
                if cluster.label in [DocItemLabel.TABLE, DocItemLabel.DOCUMENT_INDEX]
            ]

            if not clusters:
                continue

            cluster_page.extend([i] * len(clusters))
            table_clusters.extend(clusters)

            page_image = numpy.asarray(page.get_image(scale=self.scale))

            for cluster in clusters:
                bbox = cluster.bbox

                table_image = rgb_to_bgr(
                    page_image[
                        round(bbox.t * self.scale) : round(bbox.b * self.scale),
                        round(bbox.l * self.scale) : round(bbox.r * self.scale),
                    ]
                )

                table_images.append(table_image)

        if len(table_images) == 0:
            return predictions

        with TimeRecorder(conv_res, "table_structure"):
            tables = self.pipeline(table_images, self.options.confidence_threshold)

        for table, cluster, page_idx in zip(tables, table_clusters, cluster_page):
            page = pages[page_idx]
            assert page.predictions.tablestructure is not None

            docling_table = build_docling_table(table, cluster, page, self.scale)

            page.predictions.tablestructure.table_map[cluster.id] = docling_table

            if settings.debug.visualize_tables:
                self.draw_table_and_cells(
                    conv_res,
                    page,
                    page.predictions.tablestructure.table_map.values(),
                )

        return predictions

    def draw_table_and_cells(
        self,
        conv_res: ConversionResult,
        page: Page,
        tbl_list: Iterable[Table],
        show: bool = False,
    ):
        assert page._backend is not None
        assert page.size is not None

        image = page._backend.get_page_image()  # make new image to avoid drawing on the saved ones

        scale_x = image.width / page.size.width
        scale_y = image.height / page.size.height

        draw = ImageDraw.Draw(image)

        def scaled(bbox: BoundingBox) -> list[tuple[float, float]]:
            x0, y0, x1, y1 = bbox.as_tuple()
            return [(x0 * scale_x, y0 * scale_y), (x1 * scale_x, y1 * scale_y)]

        for table_element in tbl_list:
            draw.rectangle(scaled(table_element.cluster.bbox), outline="red")

            for cell in table_element.cluster.cells:
                draw.rectangle(scaled(cell.rect.to_bounding_box()), outline="green")

            for tc in table_element.table_cells:
                if tc.bbox is not None:
                    rect = scaled(tc.bbox)
                    width = 3 if tc.column_header else 1
                    draw.rectangle(rect, outline="blue", width=width)
                    draw.text(
                        (rect[0][0] + 3, rect[0][1] + 3),
                        text=f"{tc.start_row_offset_idx}, {tc.start_col_offset_idx}",
                        fill="black",
                    )

        if show:
            image.show()
        else:
            out_path: Path = (
                Path(settings.debug.debug_output_path) / f"debug_{conv_res.input.file.stem}"
            )
            out_path.mkdir(parents=True, exist_ok=True)

            out_file = out_path / f"table_struct_page_{page.page_no:05}.png"
            image.save(str(out_file), format="png")


# Plugin factory
def table_structure_engines():
    return {"table_structure_engines": [CustomDoclingTableStructureModel]}
