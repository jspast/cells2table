"""Tests for building the table structure from cell bounding boxes."""

import numpy as np

from cells2table.datamodels import Table
from cells2table.models.tasks import Detection


def table_from_boxes(boxes: list[tuple[float, float, float, float]]) -> Table:
    """Build a table from (l, t, r, b) cell boxes."""
    return Table.from_detections(
        Detection(np.float32(1.0), np.array(box, dtype=np.float32)) for box in boxes
    )


def cell_positions(table: Table) -> set[tuple[int, int, int, int]]:
    """(row, col, row_span, col_span) of each cell."""
    return {(c.row, c.col, c.row_span, c.col_span) for c in table.cells}


def test_grid() -> None:
    # 2 rows of 3 cells, each 100x50
    table = table_from_boxes([(x, y, x + 100, y + 50) for y in (0, 50) for x in (0, 100, 200)])

    assert (table.num_rows, table.num_cols) == (2, 3)
    assert cell_positions(table) == {(r, c, 1, 1) for r in range(2) for c in range(3)}


def test_row_span() -> None:
    # The first column has one cell spanning both rows
    table = table_from_boxes([(0, 0, 100, 100), (100, 0, 200, 50), (100, 50, 200, 100)])

    assert (table.num_rows, table.num_cols) == (2, 2)
    assert cell_positions(table) == {(0, 0, 2, 1), (0, 1, 1, 1), (1, 1, 1, 1)}


def test_col_span() -> None:
    # The first row has one cell spanning both columns
    table = table_from_boxes([(0, 0, 200, 50), (0, 50, 100, 100), (100, 50, 200, 100)])

    assert (table.num_rows, table.num_cols) == (2, 2)
    assert cell_positions(table) == {(0, 0, 1, 2), (1, 0, 1, 1), (1, 1, 1, 1)}


def test_jitter_within_tolerance() -> None:
    # Detected boxes are a few pixels off from the ideal 2x2 grid
    table = table_from_boxes(
        [(0, 2, 100, 50), (103, 0, 200, 52), (0, 50, 98, 100), (100, 48, 200, 100)]
    )

    assert (table.num_rows, table.num_cols) == (2, 2)
    assert cell_positions(table) == {(r, c, 1, 1) for r in range(2) for c in range(2)}


def test_no_cells() -> None:
    table = table_from_boxes([])

    assert (table.num_rows, table.num_cols) == (0, 0)
    assert table.cells == []
