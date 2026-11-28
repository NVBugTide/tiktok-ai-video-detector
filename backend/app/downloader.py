"""Downloads a single TikTok video into a temporary folder using yt-dlp."""
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

import yt_dlp

FULL_LINK_HOSTS = {"tiktok.com", "www.tiktok.com", "m.tiktok.com"}
SHORT_LINK_HOSTS = {"vm.tiktok.com", "vt.tiktok.com"}
VIDEO_ID_PATTERN = re.compile(r"/video/(\d+)")


class InvalidVideoUrl(ValueError):
    """The link is not a TikTok video link we are willing to fetch."""


class VideoDownloadError(RuntimeError):
    """yt-dlp could not fetch the video (network error, private video, blocked, ...)."""


class VideoRejected(VideoDownloadError):
    """The video exists but breaks one of our limits, such as length or file size."""


def validate_tiktok_url(url: str) -> str:
    """Return the cleaned URL, or raise InvalidVideoUrl.

    Only TikTok hosts are accepted so the server can never be pointed at
    arbitrary addresses, including ones inside our own network.
    """
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()

    if parsed.scheme not in ("http", "https"):
        raise InvalidVideoUrl("Only http and https links are supported")
    if parsed.username or parsed.password or parsed.port:
        raise InvalidVideoUrl("Links with credentials or custom ports are not supported")

    if host in SHORT_LINK_HOSTS:
        return parsed.geturl()
    if host in FULL_LINK_HOSTS:
        if not VIDEO_ID_PATTERN.search(parsed.path):
            raise InvalidVideoUrl("The link must point to a single TikTok video (…/video/<id>)")
        return parsed.geturl()

    raise InvalidVideoUrl("Only TikTok video links are supported")


def video_id_from_url(url: str) -> str | None:
    match = VIDEO_ID_PATTERN.search(urlparse(url).path)
    return match.group(1) if match else None


class TikTokDownloader:
    def __init__(self, max_video_seconds: int, max_download_mb: int):
        self.max_video_seconds = max_video_seconds
        self.max_download_bytes = max_download_mb * 1024 * 1024

    @contextmanager
    def download(self, url: str) -> Iterator[tuple[str, Path]]:
        """Yield (video_id, path). The file and its folder are deleted afterwards."""
        with tempfile.TemporaryDirectory(prefix="tiktok_") as folder:
            yield self._download_into(url, Path(folder))

    def _download_into(self, url: str, folder: Path) -> tuple[str, Path]:
        rejection_reason = None

        def check_before_download(info: dict, *, incomplete: bool) -> str | None:
            # yt-dlp calls this once the metadata is known; returning a string skips the download.
            nonlocal rejection_reason
            if incomplete:
                return None

            if not info.get("extractor_key", "").startswith("TikTok"):
                rejection_reason = "The link did not resolve to a TikTok video"
            elif (info.get("duration") or 0) > self.max_video_seconds:
                rejection_reason = (
                    f"The video is {info['duration']:.0f} seconds long; "
                    f"the limit is {self.max_video_seconds} seconds"
                )
            return rejection_reason

        options = {
            "format": "best[ext=mp4][vcodec!=none]/best[vcodec!=none]",
            "outtmpl": str(folder / "%(id)s.%(ext)s"),
            "max_filesize": self.max_download_bytes,
            "match_filter": check_before_download,
            "noplaylist": True,
            "playlist_items": "1",
            "socket_timeout": 15,
            "retries": 2,
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
        }

        try:
            with yt_dlp.YoutubeDL(options) as downloader:
                info = downloader.extract_info(url, download=True)
        except yt_dlp.utils.DownloadError as error:
            message = str(error).removeprefix("ERROR: ").strip()
            raise VideoDownloadError(message) from error

        if rejection_reason:
            raise VideoRejected(rejection_reason)

        downloaded_files = [path for path in folder.iterdir() if path.is_file() and path.suffix != ".part"]
        if not downloaded_files:
            size_limit_mb = self.max_download_bytes // (1024 * 1024)
            raise VideoRejected(f"The video was not downloaded; it may be larger than {size_limit_mb} MB")

        video_id = str(info.get("id")) if info and info.get("id") else downloaded_files[0].stem
        return video_id, downloaded_files[0]
