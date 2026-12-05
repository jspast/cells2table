import cv2
import numpy as np
from numpy.typing import NDArray


def bgr_to_rgb(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # ty:ignore[invalid-explicit-return]


def rgb_to_bgr(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # ty:ignore[invalid-explicit-return]
