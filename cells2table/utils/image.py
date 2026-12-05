from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


def read_image(path: Path | str) -> NDArray[np.uint8]:
    """Read an image file as a BGR uint8 array.

    Raises:
        FileNotFoundError: If the image can not be read.
    """
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return np.asarray(image, dtype=np.uint8)


def bgr_to_rgb(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def rgb_to_bgr(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    return np.asarray(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), dtype=np.uint8)
