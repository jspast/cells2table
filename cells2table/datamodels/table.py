from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from cells2table.datamodels import BoundingBox
from cells2table.models.tasks import Detection


@dataclass(slots=True)
class Cell:
    """A single cell in a table structure.

    Attributes:
        bbox: Bounding box coordinates.
        row: Row index (0-based).
        col: Column index (0-based).
        row_span: Number of rows spanned.
        col_span: Number of columns spanned.
    """

    bbox: BoundingBox
    row: int
    col: int
    row_span: int = 1
    col_span: int = 1


@dataclass(slots=True)
class Table:
    """Table structure with cell layout.

    Attributes:
        cells: List of cells in the table.
        num_rows: Number of rows in the table.
        num_cols: Number of columns in the table.
    """

    cells: list[Cell] = field(default_factory=list)
    num_rows: int = 0
    num_cols: int = 0

    @classmethod
    def from_detections(cls, cells_det: Iterable[Detection], tolerance: float = 10) -> Table:
        """Create a Table from cell detections.

        Args:
            cells_det: Iterable of Detection objects with cell bboxes.
            tolerance: Pixel tolerance for grouping cells into rows/columns.

        Returns:
            Table with computed structure.
        """
        table = cls()

        for cell_det in cells_det:
            bbox = BoundingBox.from_array(cell_det.bbox)
            cell = Cell(bbox=bbox, row=0, col=0)
            table.cells.append(cell)

        table.compute_structure(tolerance)
        return table

    def compute_structure(self, tolerance: float) -> None:
        """Compute row and column structure.

        Args:
            tolerance: Pixel tolerance for grouping cells.
        """
        self.num_rows = self._assign_axis("t", "b", "row", "row_span", tolerance)
        self.num_cols = self._assign_axis("l", "r", "col", "col_span", tolerance)

    def _assign_axis(self, start: str, end: str, index: str, span: str, tolerance: float) -> int:
        """Assign the position and span of each cell along one axis.

        Cells whose start coordinates are within `tolerance` of each other share a position.
        A cell spans the positions that start before its end coordinate.

        Args:
            start: Bounding box attribute where cells start along the axis ("t" or "l").
            end: Bounding box attribute where cells end along the axis ("b" or "r").
            index: Cell attribute to store the position in ("row" or "col").
            span: Cell attribute to store the span in ("row_span" or "col_span").
            tolerance: Pixel tolerance for grouping cells.

        Returns:
            Number of positions along the axis.
        """
        if not self.cells:
            return 0

        spos = None  # Spatial position
        lpos = 0  # Logical position
        spanning: list[Cell] = []

        for cell in sorted(self.cells, key=lambda c: getattr(c.bbox, start)):
            cell_spos = getattr(cell.bbox, start)

            # First cell
            if spos is None:
                spos = cell_spos

            # New position
            elif cell_spos - spos > tolerance:
                lpos += 1
                spos = cell_spos

                # Check for the end of spanning cells
                still_spanning = []
                for c in spanning:
                    if getattr(c.bbox, end) - spos < tolerance:
                        setattr(c, span, lpos - getattr(c, index))
                    else:
                        still_spanning.append(c)
                spanning = still_spanning

            setattr(cell, index, lpos)
            spanning.append(cell)

        # End all cells
        for c in spanning:
            setattr(c, span, 1 + lpos - getattr(c, index))

        return lpos + 1
