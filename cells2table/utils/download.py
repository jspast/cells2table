import logging
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

logger = logging.getLogger(__name__)


class DownloadPlatform(StrEnum):
    HUGGINGFACE = "huggingface"


enabled_download_platforms: set[DownloadPlatform] = set()

try:
    from huggingface_hub import snapshot_download, try_to_load_from_cache
    from huggingface_hub.utils import disable_progress_bars

    HAS_HUGGINGFACE = True
    enabled_download_platforms.add(DownloadPlatform.HUGGINGFACE)

except ImportError:
    HAS_HUGGINGFACE = False


@dataclass(frozen=True, slots=True)
class DownloadOption:
    platform: DownloadPlatform
    repo_id: str
    files: tuple[str, ...] | None = None

    @property
    def dirname(self) -> str:
        """Name of the directory the repository is downloaded to, inside a models directory."""
        return self.repo_id.replace("/", "--")

    def download(self, *, local_dir: Path | str | None = None) -> Path:
        match self.platform:
            case DownloadPlatform.HUGGINGFACE:
                return hf_download(
                    self.repo_id,
                    files=None if self.files is None else list(self.files),
                    local_dir=local_dir,
                )


def select_download_option(supported: list[DownloadOption]) -> DownloadOption:
    for p in enabled_download_platforms:
        for o in supported:
            if p == o.platform:
                return o

    raise ValueError(
        "No supported download option found.\n"
        f"No supported platform { {o.platform for o in supported} } "
        f"is available ({enabled_download_platforms})."
    )


def hf_download(
    repo_id: str,
    *,
    files: list[str] | None = None,
    local_dir: Path | str | None = None,
) -> Path:
    """Download a repository from Hugging Face and return its path."""

    disable_progress_bars()

    if local_dir is None and files:
        cached_path = try_to_load_from_cache(repo_id=repo_id, filename=files[0])
        if isinstance(cached_path, str):
            logger.info("Repo %s cached, no need to redownload", repo_id)
            return Path(cached_path).parent

    logger.info("Downloading HF repo %s", repo_id)
    return Path(snapshot_download(repo_id=repo_id, allow_patterns=files, local_dir=local_dir))
