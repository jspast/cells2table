"""Compare the inference speed of each model across the inference runtimes.

Usage: uv run python scripts/bench_runtimes.py [--warmup N] [--repeat N]
"""

import argparse
import statistics
import time
from collections.abc import Iterator
from pathlib import Path

from cells2table.models.PaddlePaddle import (
    PaddlePaddleDocLayoutV3Model,
    PaddlePaddleDocLayoutV4Model,
    PaddlePaddleTableClassificationModel,
    PaddlePaddleWiredCellDetectionModel,
    PaddlePaddleWirelessCellDetectionModel,
)
from cells2table.utils.image import read_image
from cells2table.utils.inference import InferenceRuntime

IMAGES = Path(__file__).parents[1] / "tests" / "data" / "images"

# Model class -> test image
MODELS = {
    PaddlePaddleTableClassificationModel: "wired.png",
    PaddlePaddleWiredCellDetectionModel: "wired.png",
    PaddlePaddleWirelessCellDetectionModel: "wired.png",
    PaddlePaddleDocLayoutV3Model: "layout.png",
    PaddlePaddleDocLayoutV4Model: "layout.png",
}


def silence_runtimes() -> None:
    try:
        import onnxruntime

        onnxruntime.set_default_logger_severity(3)  # errors only
    except ImportError:
        pass
    try:
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()
    except ImportError:
        pass


def run(model, image) -> None:
    """Run the model, consuming the lazy detection results so postprocessing is timed too."""
    for result in model([image]):
        if isinstance(result, Iterator):
            list(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--warmup", type=int, default=3, help="untimed runs before timing")
    parser.add_argument("--repeat", type=int, default=10, help="timed runs")
    args = parser.parse_args()

    silence_runtimes()

    print(f"{'model':<40} {'runtime':<14} {'load (s)':>9} {'median (ms)':>12} {'min (ms)':>9}")

    for model_cls, image_name in MODELS.items():
        image = read_image(IMAGES / image_name)

        for runtime in InferenceRuntime:
            start = time.perf_counter()
            model = model_cls(runtime=runtime)
            load = time.perf_counter() - start

            for _ in range(args.warmup):
                run(model, image)

            times = []
            for _ in range(args.repeat):
                start = time.perf_counter()
                run(model, image)
                times.append((time.perf_counter() - start) * 1000)

            print(
                f"{model_cls.__name__.removeprefix('PaddlePaddle'):<40} {runtime:<14} "
                f"{load:>9.2f} {statistics.median(times):>12.1f} {min(times):>9.1f}"
            )


if __name__ == "__main__":
    main()
