"""Property-based tests for image caching deduplication.

Feature: setwall-mcp, Property 1: Image caching deduplication

**Validates: Requirements 3.1, 3.2**

For any two pin images with identical byte content, the system should compute
the same SHA-256 Content_Hash and store only one copy on disk regardless of
the order images are downloaded.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from setwall.scraper import download_image

# ─── Strategies ───

# Arbitrary non-empty image bytes. We prepend a minimal valid PNG header so
# Pillow can open the result without error, then append random payload bytes.
# Using a real PNG avoids mocking Pillow while keeping the test honest.
_PNG_HEADER = (
    b"\x89PNG\r\n\x1a\n"  # PNG signature
    b"\x00\x00\x00\rIHDR"  # IHDR chunk length + type
    b"\x00\x00\x00\x01"  # width  = 1
    b"\x00\x00\x00\x01"  # height = 1
    b"\x08\x02"  # bit depth 8, color type 2 (RGB)
    b"\x00\x00\x00"  # compression, filter, interlace
    b"\x90wS\xde"  # CRC
    b"\x00\x00\x00\x0cIDATx"  # IDAT chunk
    b"\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05"
    b"\x18\xd8N"  # CRC
    b"\x00\x00\x00\x00IEND"  # IEND chunk
    b"\xaeB`\x82"  # CRC
)

# Strategy that produces distinct byte payloads by varying a suffix.
# We keep the PNG header constant so every generated value is a valid 1x1 PNG
# that Pillow can open, but the raw bytes (and therefore the SHA-256) differ.
image_bytes_st = st.binary(min_size=1, max_size=200).map(
    lambda suffix: _PNG_HEADER + suffix
)

# Pairs of image byte contents guaranteed to be different
distinct_image_pair_st = st.tuples(image_bytes_st, image_bytes_st).filter(
    lambda pair: pair[0] != pair[1]
)

# Image URLs — only the path segment varies; we never hit the network.
image_url_st = st.from_regex(
    r"\Ahttps://i\.pinimg\.com/originals/[a-f0-9]{2}/[a-f0-9]{2}/[a-f0-9]{6}\.png\Z",
    fullmatch=True,
)


# ─── Helpers ───


def _mock_httpx_response(image_bytes: bytes) -> MagicMock:
    """Build a mock httpx response returning the given bytes."""
    resp = MagicMock()
    resp.content = image_bytes
    resp.status_code = 200
    resp.headers = {"content-type": "image/png"}
    resp.raise_for_status = MagicMock()
    return resp


def _patch_httpx(response: MagicMock):
    """Patch the guarded-fetch seam to yield *response*'s bytes.

    download_image now routes every fetch through
    ``setwall.netsafety.fetch_bytes_guarded`` (SSRF/size/shape guards), so
    that is the seam — the response mock's shape is preserved so every
    property test's call site stays untouched.
    """
    ctype = response.headers.get("content-type")
    return patch(
        "setwall.netsafety.fetch_bytes_guarded",
        new=AsyncMock(return_value=(response.content, ctype)),
    )


def _files_in_images_dir(tmp_path: Path) -> list[Path]:
    """List all files inside the images/ subdirectory."""
    images_dir = tmp_path / "images"
    if not images_dir.exists():
        return []
    return sorted(images_dir.iterdir())


# ─── Property Tests ───


class TestImageCachingDeduplication:
    """Property 1: Image caching deduplication.

    **Validates: Requirements 3.1, 3.2**
    """

    @given(content=image_bytes_st)
    @settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    async def test_identical_bytes_produce_same_hash(
        self, content: bytes
    ) -> None:
        """Identical byte content always produces the same SHA-256 hash."""
        expected_hash = hashlib.sha256(content).hexdigest()

        with tempfile.TemporaryDirectory() as tmp_dir:
            resp = _mock_httpx_response(content)
            with _patch_httpx(resp):
                _, hash1, _, _, _, _ = await download_image(
                    "https://i.pinimg.com/originals/aa/bb/cc1111.png",
                    tmp_dir,
                )

            assert hash1 == expected_hash

    @given(pair=distinct_image_pair_st)
    @settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    async def test_different_bytes_produce_different_hashes(
        self, pair: tuple[bytes, bytes]
    ) -> None:
        """Different byte content produces different SHA-256 hashes."""
        content_a, content_b = pair

        with tempfile.TemporaryDirectory() as tmp_dir:
            resp_a = _mock_httpx_response(content_a)
            with _patch_httpx(resp_a):
                _, hash_a, _, _, _, _ = await download_image(
                    "https://i.pinimg.com/originals/aa/bb/aaaaaa.png",
                    tmp_dir,
                )

            resp_b = _mock_httpx_response(content_b)
            with _patch_httpx(resp_b):
                _, hash_b, _, _, _, _ = await download_image(
                    "https://i.pinimg.com/originals/cc/dd/bbbbbb.png",
                    tmp_dir,
                )

            assert hash_a != hash_b

    @given(content=image_bytes_st)
    @settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    async def test_duplicate_download_creates_single_file(
        self, content: bytes
    ) -> None:
        """Downloading the same content twice results in only one file on disk."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            resp = _mock_httpx_response(content)

            # First download
            with _patch_httpx(resp):
                path1, hash1, _, _, _, _ = await download_image(
                    "https://i.pinimg.com/originals/aa/bb/first1.png",
                    tmp_dir,
                )

            # Second download — same bytes, different source URL
            with _patch_httpx(resp):
                path2, hash2, _, _, _, _ = await download_image(
                    "https://i.pinimg.com/originals/ee/ff/second.png",
                    tmp_dir,
                )

            # Same hash
            assert hash1 == hash2
            # Same local path
            assert path1 == path2
            # Only one file on disk
            files = _files_in_images_dir(Path(tmp_dir))
            matching = [f for f in files if hash1 in f.name]
            assert len(matching) == 1
