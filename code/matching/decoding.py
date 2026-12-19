"""
Deterministic image decoding, raw byte hashing, BT.601 integer-floor luminance
extraction, and strict vs. truncated-JPEG diagnostic reporting.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFile


@dataclass(frozen=True)
class DecodeRecord:
    md5: str
    sha256_file: str
    file_size_bytes: int
    image_format: str
    image_mode: str
    has_transparency: bool
    width: int
    height: int
    strict_decode_ok: bool
    strict_decode_error: str
    recovered_decode_ok: bool
    strict_pixel_sha256_bt601: str
    recovered_pixel_sha256_bt601: str
    pil_convert_l_sha256: str
    bottom16_row_std: float
    recovery_limitation: str


def compute_file_digests(path: Path) -> Tuple[str, str, int]:
    """Compute MD5, SHA-256, and byte size from raw file bytes."""
    h_md5 = hashlib.md5()
    h_sha = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h_md5.update(chunk)
            h_sha.update(chunk)
            size += len(chunk)
    return h_md5.hexdigest(), h_sha.hexdigest(), size


def _to_opaque_rgb_array(im: Image.Image) -> Tuple[np.ndarray, bool]:
    """
    Convert any PIL image ('L', 'RGB', 'RGBA', 'P', 'LA', etc.) to contiguous RGB uint8
    deterministically, handling palette/alpha transparency by compositing over black.
    """
    mode = im.mode
    has_tr = mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in im.info)
    if mode == "L":
        gray = np.asarray(im, dtype=np.uint8)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        return rgb, False
    if has_tr:
        rgba = im.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.uint8)
        alpha = arr[:, :, 3]
        actual_tr = bool(alpha.min() < 255)
        if actual_tr:
            # Composite onto opaque black background deterministically
            bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            comp = Image.alpha_composite(bg, rgba).convert("RGB")
            return np.asarray(comp, dtype=np.uint8), True
        return np.asarray(rgba.convert("RGB"), dtype=np.uint8), False
    return np.asarray(im.convert("RGB"), dtype=np.uint8), False


def luminance_bt601_floor(rgb: np.ndarray) -> np.ndarray:
    """
    Compute 8-bit ITU-R BT.601 luminance via exact integer floor arithmetic:
      Y = floor((299*R + 587*G + 114*B) / 1000)
    Note: for pure grayscale inputs where R == G == B == v, (1000*v)//1000 == v.
    """
    r = rgb[:, :, 0].astype(np.int32)
    g = rgb[:, :, 1].astype(np.int32)
    b = rgb[:, :, 2].astype(np.int32)
    y = (299 * r + 587 * g + 114 * b) // 1000
    return y.astype(np.uint8)


def decode_image_with_diagnostics(
    path: str | Path,
) -> Tuple[DecodeRecord, Optional[np.ndarray]]:
    """
    Decode an image strictly first (`LOAD_TRUNCATED_IMAGES=False`). If strict decoding
    fails, attempt truncated recovery while explicitly flagging `strict_decode_ok=False`
    and recording tail-row statistics and recovery caveats.

    Returns (DecodeRecord, luminance_u8_or_None).
    """
    p = Path(path)
    md5, sha_file, size_bytes = compute_file_digests(p)

    prev_flag = ImageFile.LOAD_TRUNCATED_IMAGES
    strict_ok = False
    strict_err = ""
    fmt = "UNKNOWN"
    mode = "UNKNOWN"
    has_tr = False
    width = 0
    height = 0
    lum: Optional[np.ndarray] = None
    pil_l_sha = "DECODE_ERROR"
    strict_px_sha = "DECODE_ERROR"
    rec_px_sha = "DECODE_ERROR"
    recovered_ok = False
    bottom16_std = 0.0
    limitation = ""

    try:
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        try:
            with Image.open(p) as im:
                fmt = im.format or "UNKNOWN"
                mode = im.mode
                width, height = im.size
                im.load()
                rgb, has_tr = _to_opaque_rgb_array(im)
                lum = luminance_bt601_floor(rgb)
                strict_ok = True
                recovered_ok = True
                strict_px_sha = hashlib.sha256(lum.tobytes()).hexdigest()
                rec_px_sha = strict_px_sha
                # Also record PIL .convert('L') digest separately for comparison
                if has_tr:
                    pil_l_sha = hashlib.sha256(
                        Image.fromarray(rgb, mode="RGB").convert("L").tobytes()
                    ).hexdigest()
                else:
                    pil_l_sha = hashlib.sha256(im.convert("L").tobytes()).hexdigest()
                tail_rows = lum[-min(16, lum.shape[0]) :, :]
                bottom16_std = float(tail_rows.std())
        except Exception as exc:
            strict_ok = False
            strict_err = f"{type(exc).__name__}: {exc}"

            # Attempt recovery explicitly flagged as unstable/incomplete
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            try:
                with Image.open(p) as im_rec:
                    fmt = im_rec.format or fmt
                    mode = im_rec.mode
                    width, height = im_rec.size
                    im_rec.load()
                    rgb, has_tr = _to_opaque_rgb_array(im_rec)
                    lum = luminance_bt601_floor(rgb)
                    recovered_ok = True
                    rec_px_sha = hashlib.sha256(lum.tobytes()).hexdigest()
                    pil_l_sha = hashlib.sha256(im_rec.convert("L").tobytes()).hexdigest()
                    tail_rows = lum[-min(16, lum.shape[0]) :, :]
                    bottom16_std = float(tail_rows.std())
                    if bottom16_std == 0.0:
                        limitation = (
                            "TRUNCATED_JPEG_RECOVERY: trailing >=16 scanlines are constant-filled "
                            "(lossy decoder padding; exact pixel hash unstable across decoders)."
                        )
                    else:
                        limitation = (
                            "TRUNCATED_JPEG_RECOVERY: partial trailing MCU stream recovered; "
                            "strict_pixel_sha256 remains DECODE_ERROR because output depends on decoder recovery."
                        )
            except Exception as rec_exc:
                recovered_ok = False
                lum = None
                limitation = f"UNRECOVERABLE_DECODE_FAILURE: {type(rec_exc).__name__}: {rec_exc}"
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = prev_flag

    if strict_ok and has_tr:
        limitation = f"ALPHA_TRANSPARENCY_COMPOSITED_ON_BLACK (orig_mode={mode}, fmt={fmt})"
    elif strict_ok and fmt == "GIF" and p.suffix.lower() in (".jpg", ".jpeg"):
        limitation = f"CONTAINER_EXTENSION_MISMATCH (actual_fmt=GIF, ext={p.suffix})"

    rec = DecodeRecord(
        md5=md5,
        sha256_file=sha_file,
        file_size_bytes=size_bytes,
        image_format=fmt,
        image_mode=mode,
        has_transparency=has_tr,
        width=width,
        height=height,
        strict_decode_ok=strict_ok,
        strict_decode_error=strict_err,
        recovered_decode_ok=recovered_ok,
        strict_pixel_sha256_bt601=strict_px_sha,
        recovered_pixel_sha256_bt601=rec_px_sha,
        pil_convert_l_sha256=pil_l_sha,
        bottom16_row_std=round(bottom16_std, 4),
        recovery_limitation=limitation,
    )
    return rec, lum
