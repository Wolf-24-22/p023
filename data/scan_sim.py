"""Seeded scanner/camera degradation simulator and symmetric final save pipeline.

Each simulated "device" is a named parameter set (DeviceProfile) with a
distinct 2D FIR noise-coloring kernel so that self-supervised fingerprint
training (NoiseNet + SiamesePatchLoss) can learn device-characteristic
spatial-frequency residual signatures rather than page content.

SHORTCUT RULE (Critical — see docs/DESIGN_NOTES.md):
Pristine and tampered pages MUST pass through `final_save_pipeline(...)`
with the EXACT same logic, format, chroma subsampling, metadata stripping,
and a `page_seed` that depends ONLY on the document/page identity — NEVER
on `is_tampered`. Otherwise a detector can cheat by reading JPEG header,
file size, or double-compression artifacts instead of finding tampering.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Literal

import cv2
import numpy as np
from PIL import Image

ResampleKernel = Literal["nearest", "bilinear", "bicubic", "lanczos"]

_CV2_INTERP: dict[ResampleKernel, int] = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}


@dataclass(frozen=True)
class DeviceProfile:
    """Named simulated scanner/camera parameter set (pseudo-label for NoiseNet)."""

    device_id: int
    name: str
    dpi: int
    resample_kernel: ResampleKernel
    blur_sigma: tuple[float, float]  # (sigma_x, sigma_y)
    paper_texture_std: float
    illumination_grad: float
    max_rotation_deg: float
    halftone_strength: float
    shot_noise_std: float
    read_noise_std: float
    color_kernel: tuple[tuple[float, ...], ...]  # 3x3 FIR noise-coloring kernel
    device_jpeg_q: int
    gamma: float = 1.0


@dataclass(frozen=True)
class AcquisitionMetadata:
    """Metadata recorded during simulated device acquisition."""

    device_id: int
    device_name: str
    dpi: int
    rotation_deg: float
    device_jpeg_q: int


@dataclass(frozen=True)
class SavePipelineMetadata:
    """Metadata emitted by the shared final save pipeline."""

    final_jpeg_q: int
    post_rescale: float
    post_jpeg_q: int | None
    height: int
    width: int
    num_bytes: int


# Six distinct simulated capture devices with orthogonal 3x3 noise-coloring kernels
# so their residual spatial spectra are genuinely separable (yet subtle to the eye).
DEVICE_PROFILES: tuple[DeviceProfile, ...] = (
    DeviceProfile(
        device_id=0,
        name="flatbed_300_ccd",
        dpi=300,
        resample_kernel="bicubic",
        blur_sigma=(0.35, 0.35),
        paper_texture_std=1.6,
        illumination_grad=0.03,
        max_rotation_deg=0.8,
        halftone_strength=0.0,
        shot_noise_std=1.2,
        read_noise_std=2.4,
        # Horizontally correlated CCD readout pattern.
        color_kernel=((0.0, 0.0, 0.0), (0.35, 0.90, 0.35), (0.0, 0.0, 0.0)),
        device_jpeg_q=92,
        gamma=1.0,
    ),
    DeviceProfile(
        device_id=1,
        name="office_mfp_200_cis",
        dpi=200,
        resample_kernel="bilinear",
        blur_sigma=(0.55, 0.45),
        paper_texture_std=2.1,
        illumination_grad=0.05,
        max_rotation_deg=1.3,
        halftone_strength=0.02,
        shot_noise_std=1.5,
        read_noise_std=2.9,
        # Vertically correlated CIS bar scan pattern.
        color_kernel=((0.0, 0.38, 0.0), (0.0, 0.88, 0.0), (0.0, 0.38, 0.0)),
        device_jpeg_q=86,
        gamma=0.97,
    ),
    DeviceProfile(
        device_id=2,
        name="mobile_cam_high",
        dpi=450,
        resample_kernel="lanczos",
        blur_sigma=(0.25, 0.30),
        paper_texture_std=1.4,
        illumination_grad=0.08,
        max_rotation_deg=1.8,
        halftone_strength=0.0,
        shot_noise_std=2.2,
        read_noise_std=2.2,
        # Diagonal CMOS demosaicing residual correlation.
        color_kernel=((0.35, 0.0, -0.20), (0.0, 0.92, 0.0), (-0.20, 0.0, 0.35)),
        device_jpeg_q=90,
        gamma=1.04,
    ),
    DeviceProfile(
        device_id=3,
        name="old_scanner_150_halftone",
        dpi=150,
        resample_kernel="bilinear",
        blur_sigma=(0.75, 0.75),
        paper_texture_std=3.0,
        illumination_grad=0.06,
        max_rotation_deg=1.5,
        halftone_strength=0.05,
        shot_noise_std=1.8,
        read_noise_std=3.2,
        # Opposite diagonal band-pass correlation.
        color_kernel=((-0.22, 0.0, 0.36), (0.0, 0.88, 0.0), (0.36, 0.0, -0.22)),
        device_jpeg_q=80,
        gamma=0.94,
    ),
    DeviceProfile(
        device_id=4,
        name="archival_600_lownoise",
        dpi=600,
        resample_kernel="bicubic",
        blur_sigma=(0.15, 0.15),
        paper_texture_std=1.1,
        illumination_grad=0.02,
        max_rotation_deg=0.4,
        halftone_strength=0.0,
        shot_noise_std=0.9,
        read_noise_std=1.9,
        # Sharp high-frequency checkerboard residual signature.
        color_kernel=((0.0, -0.28, 0.0), (-0.28, 1.0, -0.28), (0.0, -0.28, 0.0)),
        device_jpeg_q=95,
        gamma=1.01,
    ),
    DeviceProfile(
        device_id=5,
        name="thermal_fax_200",
        dpi=200,
        resample_kernel="nearest",
        blur_sigma=(0.50, 0.70),
        paper_texture_std=2.6,
        illumination_grad=0.04,
        max_rotation_deg=1.1,
        halftone_strength=0.04,
        shot_noise_std=1.6,
        read_noise_std=3.0,
        # Asymmetric horizontal high-pass + smoothing mix.
        color_kernel=((-0.30, 0.25, 0.30), (0.0, 0.85, 0.0), (0.30, -0.25, -0.30)),
        device_jpeg_q=82,
        gamma=0.96,
    ),
)

DEVICE_BY_NAME: dict[str, DeviceProfile] = {p.name: p for p in DEVICE_PROFILES}


def get_device_profile(device_id_or_name: int | str) -> DeviceProfile:
    """Lookup a simulated DeviceProfile by integer ID or name."""
    if isinstance(device_id_or_name, int):
        for prof in DEVICE_PROFILES:
            if prof.device_id == device_id_or_name:
                return prof
        raise ValueError(f"Unknown device_id: {device_id_or_name}")
    if device_id_or_name in DEVICE_BY_NAME:
        return DEVICE_BY_NAME[device_id_or_name]
    raise ValueError(f"Unknown device name: {device_id_or_name!r}")


def resample_image(
    img: np.ndarray,
    scale_factor: float,
    kernel: ResampleKernel = "bicubic",
    roundtrip_to_original: bool = True,
) -> np.ndarray:
    """Apply controlled resampling to an image or patch (used in D1 and scan sim)."""
    if abs(scale_factor - 1.0) < 1e-6:
        return img.copy()
    h, w = img.shape[:2]
    new_h = max(4, int(round(h * scale_factor)))
    new_w = max(4, int(round(w * scale_factor)))
    interp = _CV2_INTERP[kernel]
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    if not roundtrip_to_original:
        return resized
    back_interp = cv2.INTER_AREA if scale_factor > 1.0 and kernel == "bilinear" else interp
    return cv2.resize(resized, (w, h), interpolation=back_interp)


def _jpeg_roundtrip(img_rgb: np.ndarray, quality: int) -> tuple[np.ndarray, bytes]:
    """Encode RGB uint8 image to JPEG bytes with stripped metadata & fixed 4:2:0 subsampling."""
    q = int(np.clip(quality, 10, 100))
    buf = io.BytesIO()
    pil_img = Image.fromarray(img_rgb, mode="RGB")
    # subsampling=2 forces 4:2:0 consistently and writes no EXIF/comment metadata.
    pil_img.save(buf, format="JPEG", quality=q, optimize=False, subsampling=2)
    raw_bytes = buf.getvalue()
    decoded = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"), dtype=np.uint8)
    return decoded, raw_bytes


def jpeg_recompress(img_rgb: np.ndarray, quality: int) -> np.ndarray:
    """In-memory JPEG recompression helper returning RGB uint8 array."""
    decoded, _ = _jpeg_roundtrip(img_rgb, quality)
    return decoded


def simulate_device_acquisition(
    img_rgb: np.ndarray,
    device_profile: DeviceProfile,
    rng: np.random.Generator,
    apply_device_jpeg: bool = True,
) -> tuple[np.ndarray, AcquisitionMetadata]:
    """Apply realistic scanner/camera degradations and device-characteristic noise fingerprint."""
    h, w = img_rgb.shape[:2]
    work = img_rgb.astype(np.float32)

    # 1. Optical resolution scaling (round-trip back to working canvas size).
    rel_scale = float(np.clip(device_profile.dpi / 300.0, 0.5, 1.8))
    if abs(rel_scale - 1.0) > 1e-3:
        work = resample_image(work, rel_scale, kernel=device_profile.resample_kernel, roundtrip_to_original=True)

    # 2. Slight mechanical rotation filled with matching paper edge tone.
    angle = float(rng.uniform(-device_profile.max_rotation_deg, device_profile.max_rotation_deg))
    if abs(angle) > 0.05:
        border_tone = tuple(float(v) for v in np.median(work[[0, -1], :, :].reshape(-1, 3), axis=0))
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        work = cv2.warpAffine(
            work,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_tone,
        )

    # 3. Optical PSF blur.
    sx, sy = device_profile.blur_sigma
    if sx > 0.05 or sy > 0.05:
        work = cv2.GaussianBlur(work, (0, 0), sigmaX=max(0.05, sx), sigmaY=max(0.05, sy))

    # 4. Smooth illumination gradient (vignette / uneven scanner lamp).
    if device_profile.illumination_grad > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        yy = (yy / max(1, h - 1)) - 0.5
        xx = (xx / max(1, w - 1)) - 0.5
        gx = float(rng.uniform(-1.0, 1.0))
        gy = float(rng.uniform(-1.0, 1.0))
        rad = xx * xx + yy * yy
        illum = 1.0 + device_profile.illumination_grad * (0.6 * (gx * xx + gy * yy) - 0.8 * rad)
        work = work * illum[:, :, None]

    # 5. Subtle paper fiber texture (low-amplitude spatially filtered grain).
    if device_profile.paper_texture_std > 0:
        paper_noise = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        paper_noise = cv2.GaussianBlur(paper_noise, (0, 0), sigmaX=1.2, sigmaY=1.2)
        std = float(np.std(paper_noise)) + 1e-6
        paper_noise = paper_noise / std * device_profile.paper_texture_std
        work = work + paper_noise[:, :, None]

    # 6. Mild print-scan halftone screen modulation.
    if device_profile.halftone_strength > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        halftone = np.sin(0.95 * xx + phase) * np.sin(0.95 * yy + phase * 0.5)
        work = work + halftone[:, :, None] * (device_profile.halftone_strength * 255.0 * 0.25)

    # 7. Gamma curve.
    if abs(device_profile.gamma - 1.0) > 1e-3:
        work = np.clip(work, 0.0, 255.0)
        work = 255.0 * np.power(work / 255.0, device_profile.gamma)

    # 8. Device-characteristic colored sensor noise (read + shot noise filtered by H_d).
    norm_kernel = np.asarray(device_profile.color_kernel, dtype=np.float32)
    norm_kernel = norm_kernel / (float(np.linalg.norm(norm_kernel)) + 1e-6)
    white = rng.normal(0.0, 1.0, size=(h, w, 3)).astype(np.float32)
    colored = np.empty_like(white)
    for ch in range(3):
        colored[:, :, ch] = cv2.filter2D(white[:, :, ch], ddepth=-1, kernel=norm_kernel, borderType=cv2.BORDER_REFLECT)
    signal_amp = np.sqrt(np.clip(work / 255.0, 0.0, 1.0)) * device_profile.shot_noise_std + device_profile.read_noise_std
    work = work + colored * signal_amp

    acquired = np.clip(np.rint(work), 0, 255).astype(np.uint8)
    if apply_device_jpeg:
        acquired = jpeg_recompress(acquired, device_profile.device_jpeg_q)

    meta = AcquisitionMetadata(
        device_id=device_profile.device_id,
        device_name=device_profile.name,
        dpi=device_profile.dpi,
        rotation_deg=angle,
        device_jpeg_q=device_profile.device_jpeg_q,
    )
    return acquired, meta


def final_save_pipeline(
    img_rgb: np.ndarray,
    page_seed: int,
    quality_range: tuple[int, int] = (75, 96),
    post_rescale: float = 1.0,
    post_jpeg_q: int | None = None,
    resample_kernel: ResampleKernel = "bicubic",
) -> tuple[np.ndarray, bytes, SavePipelineMetadata]:
    """Identical final save pipeline applied symmetrically to BOTH pristine and tampered pages.

    Why this exists (viva explanation):
    If tampered pages were JPEG-saved one extra time or with a different quality
    distribution than pristine pages, a trivial classifier looking only at file
    size or JPEG quantization tables could achieve high AUROC without detecting
    the edit itself (a fatal shortcut). Therefore, `final_jpeg_q` is drawn strictly
    from `np.random.default_rng(page_seed)` — independent of `is_tampered` — and
    both pristine and tampered pages are encoded once through this exact function
    with identical chroma subsampling (4:2:0) and stripped metadata.
    """
    if img_rgb.dtype != np.uint8 or img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError(f"Expected uint8 (H, W, 3) RGB image, got {img_rgb.dtype} {img_rgb.shape}")

    rng = np.random.default_rng(int(page_seed))
    q_low, q_high = int(quality_range[0]), int(quality_range[1])
    final_q = int(rng.integers(q_low, q_high + 1))

    work = img_rgb
    if abs(post_rescale - 1.0) > 1e-6:
        # Optional "hide-it" post-tamper whole-page rescale attack (D1 robustness).
        work = resample_image(work, post_rescale, kernel=resample_kernel, roundtrip_to_original=True)

    active_q = final_q if post_jpeg_q is None else int(post_jpeg_q)
    decoded, raw_bytes = _jpeg_roundtrip(work, active_q)
    meta = SavePipelineMetadata(
        final_jpeg_q=active_q,
        post_rescale=float(post_rescale),
        post_jpeg_q=post_jpeg_q,
        height=int(decoded.shape[0]),
        width=int(decoded.shape[1]),
        num_bytes=len(raw_bytes),
    )
    return decoded, raw_bytes, meta
