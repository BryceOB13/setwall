"""Getting image bytes onto the wire in whatever form a provider demands.

Most video models will not accept bytes — they want a URL they can fetch. This
server is local, with board images on disk, so something has to bridge that.

The bridge is a ladder, cheapest and most private first:

1. **Inline.** The model takes base64 or a data URI and the payload fits. No
   third party ever fetches anything. Preferred whenever available.
2. **The image's existing public URL.** Board pins came from Pinterest's CDN and
   `pins.image_url` already holds that address, so for board images we usually
   do not need to host anything at all — the picture is already on the internet.
3. **Provider-side upload.** The provider stores the bytes for us and hands back
   a URL it can fetch. This is the route for images with no public
   address, which in practice means anything we generated — the fusion still
   being the important case.
4. **A configured object store.** A pluggable hook for teams that want their own
   bucket. Nothing is built in; supply an uploader or this rung is skipped.

If no rung applies the resolver raises with the specific reason, rather than
letting the request fail somewhere inside the provider's HTTP handler.
"""

from __future__ import annotations

import base64
import logging
import mimetypes
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import httpx

from ..exceptions import GenerationError
from ..redact import redact
from .registry import ModelProfile, WireForm

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

UPLOAD_TIMEOUT_S = 120.0


@dataclass(frozen=True, slots=True)
class ImageRef:
    """One image, in whatever forms we currently know how to reach it.

    Attributes:
        local_path: Cached file on disk, if any.
        data: Raw bytes, if already in memory.
        public_url: An address the open internet can fetch. For board pins this
            is the Pinterest CDN URL captured at scrape time.
        mime: Content type.
        durable_url: Whether ``public_url`` is expected to keep working. CDN
            addresses rotate, so a pin's URL is usable but not dependable; an
            address we uploaded ourselves is.
        origin: Where this image came from, for provenance in responses.
    """

    local_path: str | None = None
    data: bytes | None = None
    public_url: str | None = None
    mime: str = "image/png"
    durable_url: bool = False
    origin: str = ""

    @classmethod
    def from_pin(cls, local_image_path: str | None, image_url: str | None) -> ImageRef:
        """Build a reference to a scraped board pin.

        The Pinterest address is carried alongside the cached file precisely so
        that URL-only providers cost us nothing to satisfy.
        """
        mime, _ = mimetypes.guess_type(local_image_path or image_url or "")
        # Only a real http(s) address is a public URL. keep_generation stores
        # kept frames as ``generated://<hash>``; handing that to a provider as
        # rung 1 of the transport ladder made every kickback render fail at the
        # wire. Anything else falls through to inline/upload.
        public = image_url if (image_url or "").startswith(("http://", "https://")) else None
        from ..storage import resolve_cached_image

        return cls(
            local_path=resolve_cached_image(local_image_path),
            public_url=public,
            mime=mime if mime and mime.startswith("image/") else "image/jpeg",
            durable_url=False,
            origin="pinterest",
        )

    @classmethod
    def from_generated(cls, local_path: str, mime: str = "image/png") -> ImageRef:
        """Build a reference to something we generated, which has no public URL."""
        return cls(local_path=local_path, mime=mime, origin="generated")

    def read_bytes(self) -> bytes:
        """Materialize the bytes, reading from disk if needed.

        Raises:
            GenerationError: If neither bytes nor a readable file are available.
        """
        if self.data is not None:
            return self.data
        if self.local_path:
            try:
                return Path(self.local_path).read_bytes()
            except OSError as exc:
                raise GenerationError(f"Cannot read image {self.local_path}: {exc}") from exc
        raise GenerationError("ImageRef has neither bytes nor a local path")

    def size_bytes(self) -> int:
        """Byte length, without holding the whole file if we can avoid it."""
        if self.data is not None:
            return len(self.data)
        if self.local_path:
            try:
                return Path(self.local_path).stat().st_size
            except OSError:
                return 0
        return 0


@dataclass(frozen=True, slots=True)
class WireImage:
    """An image rendered into the exact form one provider's field expects."""

    form: WireForm
    value: str
    via: str
    """Which rung of the ladder produced this, for provenance and debugging."""


class ObjectStoreUploader(Protocol):
    """Hook for hosting bytes yourself.

    Deliberately not implemented here — supplying a bucket is a deployment
    decision, not a library one. Implement this and pass it to the resolver to
    enable the last rung.
    """

    async def upload(self, data: bytes, mime: str) -> str:
        """Store bytes and return a publicly fetchable URL."""
        ...


class TransportResolver:
    """Renders an :class:`ImageRef` into the form a given model accepts."""

    def __init__(
        self,
        *,
        api_key_provider: Callable[[str], str | None] | None = None,
        object_store: ObjectStoreUploader | None = None,
        trust_public_urls: bool = True,
    ):
        """
        Args:
            api_key_provider: Returns the auth token for a provider name; needed
                only for provider-side uploads.
            object_store: Optional uploader enabling the final rung.
            trust_public_urls: Whether an image's existing public URL may be
                handed to a provider. Set False if you would rather upload
                everything than rely on a third-party CDN staying reachable, or
                to avoid telling a provider where an image came from.
        """
        self._api_key_provider = api_key_provider
        self._object_store = object_store
        self._trust_public_urls = trust_public_urls

    async def resolve(self, ref: ImageRef, profile: ModelProfile) -> WireImage:
        """Render ``ref`` for ``profile``, walking the ladder.

        Raises:
            GenerationError: If no rung applies, naming what was missing.
        """
        tried: list[str] = []

        # Rung 1 — an address the internet can already reach. Preferred when the
        # image is ALREADY public, because sending bytes we did not need to send
        # costs payload (base64 inflates by a third) for no privacy gain: the
        # picture is on the open web either way. Generated images have no public
        # URL and fall through to inline below.
        if (
            WireForm.HTTPS_URL in profile.accepts
            and ref.public_url
            and self._trust_public_urls
        ):
            logger.debug("Using existing public URL for %s image", ref.origin or "unknown")
            return WireImage(WireForm.HTTPS_URL, ref.public_url, "existing_public_url")

        # Rung 2 — inline, when the model takes bytes and they fit.
        if profile.accepts_inline():
            size = ref.size_bytes()
            # Inline payloads are usually capped well below the URL limit
            # (Runway: 5MB as a data URI against 16MB by URL).
            limit = profile.inline_limit()
            # base64 inflates by roughly a third; compare against the encoded size.
            encoded_estimate = int(size * 4 / 3) + 64
            if limit is None or encoded_estimate <= limit:
                data = ref.read_bytes()
                encoded = base64.b64encode(data).decode("ascii")
                if WireForm.DATA_URI in profile.accepts:
                    return WireImage(
                        WireForm.DATA_URI, f"data:{ref.mime};base64,{encoded}", "inline"
                    )
                return WireImage(WireForm.BASE64, encoded, "inline")
            tried.append(
                f"inline (encoded ~{encoded_estimate} bytes exceeds limit {limit})"
            )

        if WireForm.HTTPS_URL not in profile.accepts:
            raise GenerationError(
                f"{profile.key} accepts only {[f.value for f in profile.accepts]} and the "
                f"image could not be sent that way: {'; '.join(tried) or 'no inline support'}."
            )

        if ref.public_url:
            tried.append("existing public URL (disabled by trust_public_urls=False)")
        else:
            tried.append("existing public URL (image has none — generated locally?)")

        # Rung 3 — let the provider host it.
        if profile.upload_endpoint:
            url = await self._upload_to_provider(ref, profile)
            return WireImage(WireForm.HTTPS_URL, url, "provider_upload")
        tried.append("provider upload (this model declares no upload_endpoint)")

        # Rung 4 — host it ourselves, if someone wired that up.
        if self._object_store is not None:
            url = await self._object_store.upload(ref.read_bytes(), ref.mime)
            return WireImage(WireForm.HTTPS_URL, url, "object_store")
        tried.append("object store (none configured)")

        raise GenerationError(
            f"{profile.key} requires a fetchable URL and none could be produced. "
            f"Tried: {'; '.join(tried)}. Either use a model that accepts inline bytes, "
            f"pick a provider offering uploads, or configure an object store."
        )

    async def resolve_many(
        self, refs: list[ImageRef], profile: ModelProfile
    ) -> list[WireImage]:
        """Resolve several images for the same model, preserving order."""
        if len(refs) > profile.max_images:
            raise GenerationError(
                f"{profile.key} accepts at most {profile.max_images} image(s), got {len(refs)}. "
                f"Fit the selection to capacity before transport."
            )
        return [await self.resolve(r, profile) for r in refs]

    async def _upload_to_provider(self, ref: ImageRef, profile: ModelProfile) -> str:
        """POST bytes to the provider's storage and return the resulting URL."""
        assert profile.upload_endpoint  # guarded by caller

        if profile.provider == "runway":
            # Runway's storage is a two-step presigned flow (ticket, then a
            # multipart FORM POST — a PUT 403s) under Bearer auth. The generic
            # single POST below is fal's shape and fails there. Live-confirmed
            # 2026-08-19; the returned runway:// URI is valid in any image slot.
            from .adapters.runway import upload_ephemeral

            ext = ".png" if (ref.mime or "").endswith("png") else ".jpg"
            caller_key = (
                self._api_key_provider("runway") if self._api_key_provider else None
            )
            return await upload_ephemeral(
                ref.read_bytes(), f"reference{ext}", ref.mime or "image/jpeg",
                api_key=caller_key,
            )

        headers: dict[str, str] = {}
        if self._api_key_provider is not None:
            key = self._api_key_provider(profile.provider)
            if key:
                headers["Authorization"] = f"Key {key}"

        data = ref.read_bytes()
        try:
            async with httpx.AsyncClient(timeout=UPLOAD_TIMEOUT_S) as http:
                resp = await http.post(
                    profile.upload_endpoint,
                    headers=headers,
                    files={"file": ("image", data, ref.mime)},
                )
        except httpx.HTTPError as exc:
            raise GenerationError(
                f"Upload to {profile.provider} storage failed: {exc}"
            ) from exc

        if resp.status_code >= 400:
            raise GenerationError(
                f"Upload to {profile.provider} storage returned HTTP "
                f"{resp.status_code}: {redact(resp.text)}"
            )

        url = _extract_url(resp)
        if not url:
            # This body's PURPOSE is to carry the uploaded file's address, so
            # an unrecognized shape here is guaranteed to hold a signed URL —
            # never echo it raw.
            raise GenerationError(
                f"Upload to {profile.provider} storage succeeded but no URL was found "
                f"in the response: {redact(resp.text)}"
            )
        logger.info("Uploaded %d bytes to %s storage", len(data), profile.provider)
        return url


def _extract_url(resp: httpx.Response) -> str | None:
    """Pull a URL out of an upload response, tolerating provider shapes."""
    try:
        body = resp.json()
    except ValueError:
        text = resp.text.strip()
        return text if text.startswith("http") else None
    if isinstance(body, str):
        return body if body.startswith("http") else None
    if isinstance(body, dict):
        for key in ("access_url", "url", "file_url", "download_url", "public_url"):
            value = body.get(key)
            if isinstance(value, str) and value.startswith("http"):
                return value
    return None


def with_public_url(ref: ImageRef, url: str) -> ImageRef:
    """Return a copy of ``ref`` that now has a durable public address."""
    return replace(ref, public_url=url, durable_url=True)
