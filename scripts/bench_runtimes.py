"""Compare the inference speed of each model across the inference runtimes.

Usage: uv run python scripts/bench_runtimes.py [--warmup N] [--repeat N] [--batch N]
           [--models NAME ...] [--runtimes RUNTIME ...] [--onnx FILE ...]

With --onnx, the ONNX runtimes load each given file instead of the model's downloaded ONNX file,
to compare modified versions of a model (use --models to select the model they belong to).
"""

import argparse
import statistics
import tempfile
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

ONNX_RUNTIMES = (InferenceRuntime.ONNXRUNTIME, InferenceRuntime.OPENCV)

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


def run(model, images) -> None:
    """Run the model, consuming the lazy detection results so postprocessing is timed too."""
    for result in model(images):
        if isinstance(result, Iterator):
            list(result)


def model_dir(model_cls, onnx_file: Path, tmp: Path) -> Path:
    """Directory where the model finds the given file under its expected ONNX file name."""
    directory = tmp / onnx_file.stem
    directory.mkdir(exist_ok=True)
    link = directory / model_cls._onnx_path
    if not link.exists():
        link.symlink_to(onnx_file.resolve())
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--warmup", type=int, default=3, help="untimed runs before timing")
    parser.add_argument("--repeat", type=int, default=10, help="timed runs")
    parser.add_argument("--batch", type=int, default=1, help="images per run")
    parser.add_argument("--models", nargs="+", help="only models whose class name contains these")
    parser.add_argument(
        "--runtimes", nargs="+", type=InferenceRuntime, help="only these inference runtimes"
    )
    parser.add_argument(
        "--onnx", nargs="+", type=Path, help="ONNX files to load instead of the downloaded ones"
    )
    args = parser.parse_args()

    silence_runtimes()

    models = [
        m for m in MODELS if not args.models or any(name in m.__name__ for name in args.models)
    ]
    runtimes = args.runtimes or list(InferenceRuntime)
    if args.onnx:
        runtimes = [r for r in runtimes if r in ONNX_RUNTIMES]

    print(
        f"{'model':<34} {'runtime':<12} {'variant':<24} "
        f"{'load (s)':>9} {'median (ms)':>12} {'min (ms)':>9}"
    )

    with tempfile.TemporaryDirectory() as tmp:
        for model_cls in models:
            images = [read_image(IMAGES / MODELS[model_cls])] * args.batch

            for runtime in runtimes:
                # (variant name, model path): None loads the downloaded weights
                variants = [(f.name, model_dir(model_cls, f, Path(tmp))) for f in args.onnx or []]
                for variant, path in variants or [("default", None)]:
                    start = time.perf_counter()
                    model = model_cls(path, runtime=runtime)
                    load = time.perf_counter() - start

                    for _ in range(args.warmup):
                        run(model, images)

                    times = []
                    for _ in range(args.repeat):
                        start = time.perf_counter()
                        run(model, images)
                        times.append((time.perf_counter() - start) * 1000)

                    print(
                        f"{model_cls.__name__.removeprefix('PaddlePaddle'):<34} {runtime:<12} "
                        f"{variant:<24} {load:>9.2f} {statistics.median(times):>12.1f} "
                        f"{min(times):>9.1f}",
                        flush=True,
                    )
                    del model


if __name__ == "__main__":
    main()
