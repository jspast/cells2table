import json
from collections.abc import Iterable
from os import getenv
from pathlib import Path
from typing import Any

from cells2table.models.tasks import Classification, ClassifiedDetection, Detection

UPDATE_GT = bool(int(getenv("CELLS2TABLE_UPDATE_GT", "0")))

# Absolute tolerance for confidence results. The ONNX preprocessing of PP-DocLayoutV3 clips
# bicubic overshoot (like PaddleX) while its Transformers image processor does not.
CONFIDENCE_TOLERANCE = 0.01

# Absolute tolerance for classification confidence. The ONNX preprocessing of PP-LCNet resizes
# with OpenCV's bilinear interpolation (like PaddleX), while its Transformers image processor
# uses an antialiased bilinear interpolation.
CLASSIFICATION_CONFIDENCE_TOLERANCE = 0.1

# Absolute tolerance for positional results in pixels
POSITION_TOLERANCE = 1


def _update_gt_json(gt_file_path: Path, key: str, value: Any) -> None:
    gt_file_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        gt_dict = json.loads(gt_file_path.read_text())
    except FileNotFoundError:
        gt_dict = {}

    gt_dict[key] = value
    gt_file_path.write_text(json.dumps(gt_dict), encoding="utf-8")


def _read_gt_json(gt_file_path: Path, key: str) -> Any:
    return json.loads(gt_file_path.read_text())[key]


def verify_text(gt_file_path: Path, text: str, update_gt: bool = UPDATE_GT) -> None:
    if update_gt:
        gt_file_path.parent.mkdir(parents=True, exist_ok=True)
        gt_file_path.write_text(text, encoding="utf-8")

    else:
        gt_text = gt_file_path.read_text(encoding="utf-8")
        assert text == gt_text, f"Ground-truth:\n{gt_text}\n\nResult:\n{text}"


def verify_classification(
    gt_file_path: Path,
    result: Classification,
    update_gt: bool = UPDATE_GT,
    key: str = "classification",
) -> None:
    if update_gt:
        res = {"class": result.id, "confidence": round(float(result.confidence), 4)}
        _update_gt_json(gt_file_path, key, res)

    else:
        gt = _read_gt_json(gt_file_path, key)

        assert gt["class"] == result.id
        assert abs(gt["confidence"] - result.confidence) < CLASSIFICATION_CONFIDENCE_TOLERANCE


def verify_detection(
    gt_file_path: Path,
    result: Iterable[Detection],
    update_gt: bool = UPDATE_GT,
    key: str = "detection",
    with_class: bool = False,
) -> None:
    """Verify detections against the ground truth, including their class if `with_class`."""
    res = sorted(result, key=lambda d: d.bbox[0] + 100 * d.bbox[1])

    if update_gt:
        gt_list = []
        for r in res:
            gt = {
                "bbox": dict(zip("ltrb", (round(float(v), 2) for v in r.bbox[:4]))),
                "confidence": round(float(r.confidence), 4),
            }
            if with_class:
                assert isinstance(r, ClassifiedDetection)
                gt = {"class": int(r.id), **gt}
            gt_list.append(gt)

        _update_gt_json(gt_file_path, key, gt_list)

    else:
        for gt, r in zip(_read_gt_json(gt_file_path, key), res, strict=True):
            if with_class:
                assert isinstance(r, ClassifiedDetection)
                assert gt["class"] == r.id
            for gt_value, value in zip((gt["bbox"][k] for k in "ltrb"), r.bbox[:4]):
                assert abs(gt_value - value) < POSITION_TOLERANCE
            assert abs(gt["confidence"] - r.confidence) < CONFIDENCE_TOLERANCE
