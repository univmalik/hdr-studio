"""Packaged pure film math from dji_action6_gold200_film_v2.py.

The supplied script is the reference; video/CLI/CUDA orchestration is omitted.
OpenCV is imported lazily for CPU reference image processing only.
"""
from __future__ import annotations
import hashlib
import math
from pathlib import Path
from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np

DJI_LUT_FILENAME = 'DJI_OSMO_Action_6_D-LogM_to_Rec709.cube'
DJI_LUT_SHA256 = '1972eb9b05699ba19d4aaa67aaa5fb00b46935c60ba9219183289f79e044cbb2'
DJI_LUT_SIZE = 33
DJI_LUT_ROWS = DJI_LUT_SIZE ** 3
REC709_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
REC2020_LUMA = np.array([0.2627, 0.678, 0.0593], dtype=np.float32)
REC709_TO_REC2020 = np.array([[0.6274039, 0.329283, 0.0433131], [0.0690973, 0.9195404, 0.0113623], [0.0163914, 0.0880133, 0.8955953]], dtype=np.float32)
REC2020_TO_REC709 = np.linalg.inv(REC709_TO_REC2020).astype(np.float32)
HLG_A = np.float32(0.17883277)
HLG_B = np.float32(1.0 - 4.0 * float(HLG_A))
HLG_C = np.float32(0.5 - float(HLG_A) * math.log(4.0 * float(HLG_A)))
HLG_DIFFUSE_SIGNAL = np.float32(0.75)

@dataclass(frozen=True)
class ApproxDLogMTransform:
    """LUT-derived Action 6 D-Log M approximation for the HLG branch.

    The curve and matrix are fitted only from DJI's verified model-specific
    D-Log M to Rec.709 LUT. The highlight expansion is an artistic extension;
    it must not be represented as a measured or manufacturer-published IDT.
    """
    curve_grid: np.ndarray
    curve_values: np.ndarray
    matrix_to_rec2020: np.ndarray
    gray_code: float
    headroom_stops: float
    fit_rmse: float
    low_slope: float
    high_slope: float

@dataclass
class Film35Config:
    """35 mm / KODAK GOLD 200-inspired prototype parameters.

    The film-gate width is physical. Any mm-domain spatial parameter is converted
    to pixels as:
        sigma_px = sigma_mm * image_width_px / gate_width_mm

    Sensitometry is fitted to E-7022 (June 2023), page 4 vector curves.
    Spatial, grain, halation and scan parameters remain prototype approximations.
    """
    stock_name: str = 'KODAK GOLD 200-inspired'
    stock_speed_iso: int = 200
    gate_width_mm: float = 36.0
    exposure_stops: float = 0.0
    reference_gray: float = 0.18
    film_psf_sigma_mm: np.ndarray = field(default_factory=lambda: np.array([0.00255, 0.00285, 0.0033], dtype=np.float32))
    film_psf_strength: float = 0.82
    halation_sigma_mm: tuple[float, float] = (0.035, 0.1)
    halation_weights: tuple[float, float] = (0.76, 0.24)
    halation_base_coeff: np.ndarray = field(default_factory=lambda: np.array([0.105, 0.04, 0.014], dtype=np.float32))
    halation_strength: float = 0.22
    dmin: np.ndarray = field(default_factory=lambda: np.array([0.236013312, 0.630048381, 0.959734446], dtype=np.float32))
    gamma_d: np.ndarray = field(default_factory=lambda: np.array([0.556260293, 0.580160033, 0.61913452], dtype=np.float32))
    toe_x: np.ndarray = field(default_factory=lambda: np.array([-1.225974318, -1.291286266, -1.217636444], dtype=np.float32))
    shoulder_x: np.ndarray = field(default_factory=lambda: np.array([1.628432228, 1.578193556, 1.59828753], dtype=np.float32))
    toe_k: np.ndarray = field(default_factory=lambda: np.array([4.303239801, 3.955383951, 5.975503393], dtype=np.float32))
    shoulder_k: np.ndarray = field(default_factory=lambda: np.array([4.303239801, 3.955383951, 5.975503393], dtype=np.float32))
    adjacency_sigma_mm: float = 0.02
    adjacency_amount: np.ndarray = field(default_factory=lambda: np.array([0.075, 0.07, 0.065], dtype=np.float32))
    grain_sigma_d_mid: np.ndarray = field(default_factory=lambda: np.array([0.005, 0.0065, 0.009], dtype=np.float32))
    grain_spatial_sigma_mm: np.ndarray = field(default_factory=lambda: np.array([0.0038, 0.0042, 0.0048], dtype=np.float32))
    grain_corr: np.ndarray = field(default_factory=lambda: np.array([[1.0, 0.2, 0.1], [0.2, 1.0, 0.18], [0.1, 0.18, 1.0]], dtype=np.float32))
    grain_strength: float = 0.68
    grain_seed: int = 1948
    scan_render_matrix: np.ndarray = field(default_factory=lambda: np.array([[1.045, 0.01, -0.01], [-0.005, 1.02, -0.005], [-0.01, 0.005, 0.95]], dtype=np.float32))
    output_saturation: float = 1.1
    display_white: float = 3.2
    display_exposure_stops: float = 0.0
    scanner_sigma_px: float = 0.12
    render_style: str = 'balanced'
    black_nits: float = 0.005
    gray_nits: float = 26.0
    diffuse_white_nits: float = 203.0
    peak_nits: float = 1000.0
    warmth: float = 0.7
    balanced_saturation: float = 1.08
    highlight_desat: float = 0.45

def validate_dji_lut(path: str | Path) -> Path:
    """Verify the exact DJI Action 6 LUT and its 33^3 payload."""
    lut_path = Path(path).expanduser().resolve()
    if not lut_path.is_file():
        raise FileNotFoundError(f'DJI LUT not found: {lut_path}')
    digest = hashlib.sha256(lut_path.read_bytes()).hexdigest().lower()
    if digest != DJI_LUT_SHA256:
        raise ValueError(f'DJI LUT SHA-256 mismatch. Expected {DJI_LUT_SHA256}, received {digest}: {lut_path}')
    size = None
    rows = 0
    minimum = math.inf
    maximum = -math.inf
    with lut_path.open('r', encoding='utf-8-sig') as stream:
        for raw in stream:
            line = raw.partition('#')[0].strip()
            if not line:
                continue
            parts = line.split()
            if parts[0].upper() == 'LUT_3D_SIZE':
                if len(parts) != 2:
                    raise ValueError(f'Malformed LUT_3D_SIZE line in {lut_path}')
                size = int(parts[1])
                continue
            if len(parts) == 3:
                try:
                    values = tuple((float(value) for value in parts))
                except ValueError:
                    continue
                if not all((math.isfinite(value) for value in values)):
                    raise ValueError(f'Non-finite value in DJI LUT: {lut_path}')
                minimum = min(minimum, *values)
                maximum = max(maximum, *values)
                rows += 1
    if size != DJI_LUT_SIZE or rows != DJI_LUT_ROWS:
        raise ValueError(f'Expected a {DJI_LUT_SIZE}^3 LUT with {DJI_LUT_ROWS} rows; found size={size!r}, rows={rows}')
    if minimum < 0.0 or maximum > 1.0:
        raise ValueError(f'DJI LUT values outside [0,1]: min={minimum}, max={maximum}')
    return lut_path

def load_dji_lut_payload(path: str | Path) -> np.ndarray:
    """Load the already-verified .cube payload in standard R-fastest row order."""
    lut_path = validate_dji_lut(path)
    rows: list[tuple[float, float, float]] = []
    with lut_path.open('r', encoding='utf-8-sig') as stream:
        for raw in stream:
            parts = raw.partition('#')[0].strip().split()
            if len(parts) != 3:
                continue
            try:
                rows.append(tuple((float(value) for value in parts)))
            except ValueError:
                continue
    payload = np.asarray(rows, dtype=np.float32)
    if payload.shape != (DJI_LUT_ROWS, 3):
        raise ValueError(f'Unexpected DJI LUT payload shape: {payload.shape}')
    return payload

def hlg_oetf(scene_linear: np.ndarray) -> np.ndarray:
    """ITU-R BT.2100 HLG OETF for non-negative normalized scene light."""
    x = np.maximum(np.asarray(scene_linear, dtype=np.float32), 0.0)
    logarithmic = HLG_A * np.log(np.maximum(12.0 * x - HLG_B, 1e-12)) + HLG_C
    return np.where(x <= 1.0 / 12.0, np.sqrt(3.0 * x), logarithmic).astype(np.float32)

def hlg_inverse_oetf(signal: np.ndarray | float) -> np.ndarray:
    """Inverse ITU-R BT.2100 HLG OETF."""
    e = np.maximum(np.asarray(signal, dtype=np.float32), 0.0)
    high = (np.exp((e - HLG_C) / HLG_A) + HLG_B) / 12.0
    return np.where(e <= 0.5, e * e / 3.0, high).astype(np.float32)
HLG_DIFFUSE_SCENE = np.float32(hlg_inverse_oetf(HLG_DIFFUSE_SIGNAL))
HLG_MAX_RELATIVE_TO_DIFFUSE = np.float32(1.0 / float(HLG_DIFFUSE_SCENE))

def _curve_response_numpy(encoded: np.ndarray, transform: ApproxDLogMTransform) -> np.ndarray:
    """Evaluate the fitted monotonic response with continuous end extensions."""
    values = np.asarray(encoded, dtype=np.float32)
    flat = values.reshape(-1)
    result = np.interp(flat, transform.curve_grid, transform.curve_values).astype(np.float32)
    below = flat < transform.curve_grid[0]
    above = flat > transform.curve_grid[-1]
    if np.any(below):
        result[below] = transform.curve_values[0] + np.float32(transform.low_slope) * (flat[below] - transform.curve_grid[0])
    if np.any(above):
        result[above] = transform.curve_values[-1] + np.float32(transform.high_slope) * (flat[above] - transform.curve_grid[-1])
    return np.maximum(result.reshape(values.shape), 0.0).astype(np.float32)

def build_approx_dlogm_transform(lut_path: str | Path, headroom_stops: float=3.0) -> ApproxDLogMTransform:
    """Derive the documented Action 6 HDR approximation from DJI's official LUT."""
    payload = load_dji_lut_payload(lut_path)
    size = DJI_LUT_SIZE
    coarse_grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    cube = payload.reshape(size, size, size, 3)
    diagonal = cube[np.arange(size), np.arange(size), np.arange(size)]
    diagonal_linear_709 = rec709_eotf(diagonal)
    neutral_response = np.einsum('ij,j->i', diagonal_linear_709, REC709_LUMA, optimize=True).astype(np.float32)
    neutral_response = np.maximum.accumulate(neutral_response)
    gray_code = float(np.interp(0.18, neutral_response, coarse_grid))
    curve_grid = np.linspace(0.0, 1.0, 4097, dtype=np.float32)
    base_curve = np.interp(curve_grid, coarse_grid, neutral_response).astype(np.float32)
    t = np.clip((curve_grid - gray_code) / max(1.0 - gray_code, 1e-06), 0.0, 1.0)
    smoothstep = t * t * (3.0 - 2.0 * t)
    curve_values = base_curve * np.exp2(np.float32(headroom_stops) * smoothstep)
    curve_values = np.maximum.accumulate(curve_values).astype(np.float32)
    delta = float(curve_grid[1] - curve_grid[0])
    low_slope = float((curve_values[1] - curve_values[0]) / delta)
    high_slope = float((curve_values[-1] - curve_values[-2]) / delta)
    provisional = ApproxDLogMTransform(curve_grid=curve_grid, curve_values=curve_values, matrix_to_rec2020=np.eye(3, dtype=np.float32), gray_code=gray_code, headroom_stops=float(headroom_stops), fit_rmse=math.nan, low_slope=low_slope, high_slope=high_slope)
    b, g, r = np.meshgrid(coarse_grid, coarse_grid, coarse_grid, indexing='ij')
    encoded = np.stack((r, g, b), axis=-1).reshape(-1, 3).astype(np.float32)
    source = _curve_response_numpy(encoded, provisional)
    target_linear_709 = rec709_eotf(payload)
    target_rec2020 = apply_matrix_rgb(target_linear_709, REC709_TO_REC2020)
    mask = np.all((encoded >= 0.125) & (encoded <= 0.4375), axis=1)
    mask &= np.all((payload > 0.001) & (payload < 0.999), axis=1)
    source_fit = source[mask].astype(np.float64)
    target_fit = target_rec2020[mask].astype(np.float64)
    if source_fit.shape[0] < 100:
        raise ValueError('Insufficient unclipped DJI LUT samples for HDR matrix fit')
    predictors = source_fit[:, :2] - source_fit[:, 2, None]
    rows = []
    for channel in range(3):
        coefficients = np.linalg.lstsq(predictors, target_fit[:, channel] - source_fit[:, 2], rcond=None)[0]
        rows.append([coefficients[0], coefficients[1], 1.0 - coefficients.sum()])
    matrix = np.asarray(rows, dtype=np.float32)
    fitted = apply_matrix_rgb(source[mask], matrix)
    fit_rmse = float(np.sqrt(np.mean((fitted - target_rec2020[mask]) ** 2)))
    return ApproxDLogMTransform(curve_grid=curve_grid, curve_values=curve_values, matrix_to_rec2020=matrix, gray_code=gray_code, headroom_stops=float(headroom_stops), fit_rmse=fit_rmse, low_slope=low_slope, high_slope=high_slope)

def approximate_dlogm_to_rec2020(encoded_rgb: np.ndarray, transform: ApproxDLogMTransform) -> np.ndarray:
    """Approximate Action 6 D-Log M RGB as scene-linear Rec.2020."""
    expanded = _curve_response_numpy(encoded_rgb, transform)
    scene = apply_matrix_rgb(expanded, transform.matrix_to_rec2020)
    return compress_negative_rgb_to_gamut(scene, REC2020_LUMA)

def rec709_eotf(encoded: np.ndarray) -> np.ndarray:
    """Inverse BT.709 OETF for DJI LUT output."""
    encoded = np.asarray(encoded, dtype=np.float32)
    linear = np.where(encoded < 0.081, encoded / 4.5, np.power(np.maximum((encoded + 0.099) / 1.099, 0.0), 1.0 / 0.45))
    return np.maximum(linear, 0.0).astype(np.float32)

def rec709_oetf(x: np.ndarray) -> np.ndarray:
    """BT.709 OETF applied to non-negative linear-light RGB."""
    x = np.maximum(x, 0.0).astype(np.float32)
    return np.where(x < 0.018, 4.5 * x, 1.099 * np.power(x, 0.45) - 0.099).astype(np.float32)

def softplus(z: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, k * z) / k

def sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))

def apply_matrix_rgb(img: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return np.einsum('...j,ij->...i', img, matrix, optimize=True).astype(np.float32)

def compress_negative_rgb_to_gamut(rgb: np.ndarray, luma_weights: np.ndarray=REC709_LUMA) -> np.ndarray:
    """Compress negative RGB components toward neutral while preserving luminance.

    Film sensitometry uses log exposure and cannot accept negative channel values.
    Simply clipping them would change both hue and luminance abruptly.

    For pixels whose minimum channel is negative, this operator mixes the RGB vector
    toward the neutral point [Y,Y,Y] by the largest scalar s in [0,1] that makes the
    minimum channel exactly zero. Because both endpoints have the same weighted Y,
    Rec.709 luminance is preserved (up to floating-point error). Values above 1 are
    NOT compressed: scene-linear highlights must retain exposure headroom.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    Y = np.einsum('...j,j->...', rgb, luma_weights, optimize=True).astype(np.float32)
    gray = Y[..., None]
    mn = np.min(rgb, axis=-1)
    denom = Y - mn
    s = np.ones_like(Y, dtype=np.float32)
    mask = (mn < 0.0) & (Y > 0.0) & (denom > 1e-12)
    s[mask] = np.clip(Y[mask] / denom[mask], 0.0, 1.0)
    out = gray + s[..., None] * (rgb - gray)
    out[Y <= 0.0] = 0.0
    return np.maximum(out, 0.0).astype(np.float32)

def compress_rgb_to_unit_gamut(rgb: np.ndarray, luma_weights: np.ndarray=REC709_LUMA) -> np.ndarray:
    """Fit RGB into [0,1] toward neutral while preserving in-range luminance."""
    return compress_rgb_to_bounded_gamut(rgb, 1.0, luma_weights)

def compress_rgb_to_bounded_gamut(rgb: np.ndarray, maximum: float, luma_weights: np.ndarray) -> np.ndarray:
    """Fit RGB into [0, maximum] toward equal RGB while preserving luminance."""
    rgb = np.asarray(rgb, dtype=np.float32)
    y = np.einsum('...j,j->...', rgb, luma_weights, optimize=True).astype(np.float32)
    upper = np.float32(max(float(maximum), 1e-06))
    y = np.clip(y, 0.0, upper)
    delta = rgb - y[..., None]
    scale = np.ones_like(y, dtype=np.float32)
    positive = delta > 1e-12
    positive_limits = np.where(positive, (upper - y[..., None]) / np.maximum(delta, 1e-12), 1.0)
    negative = delta < -1e-12
    negative_limits = np.where(negative, y[..., None] / np.maximum(-delta, 1e-12), 1.0)
    scale = np.minimum(scale, np.min(positive_limits, axis=-1))
    scale = np.minimum(scale, np.min(negative_limits, axis=-1))
    scale = np.clip(scale, 0.0, 1.0)
    return np.clip(y[..., None] + scale[..., None] * delta, 0.0, upper).astype(np.float32)

def gaussian_blur_channel(img2d: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 0.05:
        return img2d.copy()
    import cv2
    return cv2.GaussianBlur(img2d, ksize=(0, 0), sigmaX=float(sigma_px), sigmaY=float(sigma_px), borderType=cv2.BORDER_REFLECT_101)

def gaussian_blur_rgb_same_sigma(img: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 0.05:
        return img.copy()
    import cv2
    return cv2.GaussianBlur(img, ksize=(0, 0), sigmaX=float(sigma_px), sigmaY=float(sigma_px), borderType=cv2.BORDER_REFLECT_101)

def mm_to_px(mm: float | np.ndarray, width_px: int, gate_width_mm: float) -> float | np.ndarray:
    return np.asarray(mm) * (float(width_px) / float(gate_width_mm))

def apply_film_psf(scene: np.ndarray, cfg: Film35Config) -> np.ndarray:
    """Approximate film capture MTF by a channel-dependent Gaussian PSF.

    This is deliberately NOT described as a full source-camera inverse match. A true
    H_target/H_source match requires measuring the actual iPhone acquisition mode.
    """
    if cfg.film_psf_strength <= 0.0:
        return scene
    h, w, _ = scene.shape
    sigma_px = mm_to_px(cfg.film_psf_sigma_mm, w, cfg.gate_width_mm)
    out = np.empty_like(scene)
    for c in range(3):
        blurred = gaussian_blur_channel(scene[..., c], float(sigma_px[c]))
        a = float(np.clip(cfg.film_psf_strength, 0.0, 1.0))
        out[..., c] = scene[..., c] * (1.0 - a) + blurred * a
    return out

def apply_halation(scene: np.ndarray, cfg: Film35Config, luma_weights: np.ndarray=REC709_LUMA) -> np.ndarray:
    """Subtle linear-light halation from a shared luminance exposure field.

    There is intentionally no highlight threshold: in the physical approximation,
    halation is linear in exposure; strong highlights dominate naturally because
    their scene-linear values are much larger.
    """
    if cfg.halation_strength <= 0.0:
        return scene
    h, w, _ = scene.shape
    sigmas_px = [float(mm_to_px(s, w, cfg.gate_width_mm)) for s in cfg.halation_sigma_mm]
    source = np.einsum('...j,j->...', scene, luma_weights, optimize=True).astype(np.float32)
    halo = np.zeros((h, w), dtype=np.float32)
    for sigma_px, weight in zip(sigmas_px, cfg.halation_weights):
        if weight == 0.0:
            continue
        halo += float(weight) * gaussian_blur_channel(source, sigma_px)
    coeff = cfg.halation_base_coeff.reshape(1, 1, 3) * float(cfg.halation_strength)
    return (scene + halo[..., None] * coeff).astype(np.float32)

def film_density_from_scene(scene: np.ndarray, cfg: Film35Config) -> tuple[np.ndarray, np.ndarray]:
    """Convert scene-linear film exposure to per-channel negative density.

    Returns:
        density, stop_map_per_channel
    """
    eps = np.float32(1e-08)
    e = np.maximum(scene, eps)
    x = np.log10(e / np.float32(cfg.reference_gray)).astype(np.float32)
    xt = cfg.toe_x.reshape(1, 1, 3)
    xs = cfg.shoulder_x.reshape(1, 1, 3)
    kt = cfg.toe_k.reshape(1, 1, 3)
    ks = cfg.shoulder_k.reshape(1, 1, 3)
    g = cfg.gamma_d.reshape(1, 1, 3)
    dmin = cfg.dmin.reshape(1, 1, 3)
    d = dmin + g * (softplus(x - xt, kt) - softplus(x - xs, ks))
    stops = x / np.float32(math.log10(2.0))
    return (d.astype(np.float32), stops.astype(np.float32))

def density_at_reference(cfg: Film35Config) -> np.ndarray:
    x = np.zeros((1, 1, 3), dtype=np.float32)
    xt = cfg.toe_x.reshape(1, 1, 3)
    xs = cfg.shoulder_x.reshape(1, 1, 3)
    kt = cfg.toe_k.reshape(1, 1, 3)
    ks = cfg.shoulder_k.reshape(1, 1, 3)
    d = cfg.dmin.reshape(1, 1, 3) + cfg.gamma_d.reshape(1, 1, 3) * (softplus(x - xt, kt) - softplus(x - xs, ks))
    return d.reshape(3).astype(np.float32)

def density_slope_per_stop_at_reference(cfg: Film35Config) -> np.ndarray:
    """dD / d(stop) at 18% gray for each layer."""
    x = 0.0
    dD_dx = cfg.gamma_d * (sigmoid(cfg.toe_k * (x - cfg.toe_x)) - sigmoid(cfg.shoulder_k * (x - cfg.shoulder_x)))
    return (dD_dx * np.float32(math.log10(2.0))).astype(np.float32)

def apply_adjacency(density: np.ndarray, cfg: Film35Config) -> np.ndarray:
    """Mild exposure-domain development adjacency response."""
    if np.max(np.abs(cfg.adjacency_amount)) <= 0.0:
        return density
    h, w, _ = density.shape
    sigma_px = float(mm_to_px(cfg.adjacency_sigma_mm, w, cfg.gate_width_mm))
    blurred = gaussian_blur_rgb_same_sigma(density, sigma_px)
    high = density - blurred
    return (density + high * cfg.adjacency_amount.reshape(1, 1, 3)).astype(np.float32)

def grain_signal_factor(stops: np.ndarray) -> np.ndarray:
    """Smooth approximation of exposure-dependent GOLD density granularity.

    Kodak describes GOLD 200 as its finest-grained color negative stock but does
    not publish layer-resolved sigma-D data. This captures the broad behavior:
      - moderate grain around lower/mid exposures,
      - a gentle local maximum below mid gray,
      - reduced density sigma in high exposures.

    This should eventually be replaced by digitized measured sigma-D LUTs.
    """
    s = np.clip(stops, -10.0, 10.0)
    logistic = 1.0 / (1.0 + np.exp((s - 1.0) / 1.6))
    bump = np.exp(-0.5 * ((s + 1.3) / 1.35) ** 2)
    return (0.62 + 0.38 * logistic + 0.2 * bump).astype(np.float32)

def generate_correlated_grain(shape: tuple[int, int, int], stops: np.ndarray, cfg: Film35Config, rng: np.random.Generator) -> np.ndarray:
    """Generate spatially filtered, cross-layer-correlated density noise."""
    h, w, ch = shape
    assert ch == 3
    z = rng.standard_normal((h, w, 3), dtype=np.float32)
    spatial_sigma_px = mm_to_px(cfg.grain_spatial_sigma_mm, w, cfg.gate_width_mm)
    for c in range(3):
        zc = gaussian_blur_channel(z[..., c], float(spatial_sigma_px[c]))
        zc -= np.float32(zc.mean(dtype=np.float64))
        std = float(zc.std(dtype=np.float64))
        if std < 1e-08:
            std = 1.0
        z[..., c] = zc / np.float32(std)
    corr = cfg.grain_corr.astype(np.float64)
    eig = np.linalg.eigvalsh(corr)
    if eig.min() <= 0:
        raise ValueError('grain_corr must be positive definite')
    L = np.linalg.cholesky(corr).astype(np.float32)
    z = np.einsum('...j,ij->...i', z, L, optimize=True).astype(np.float32)
    factor = grain_signal_factor(stops)
    sigma_map = factor * cfg.grain_sigma_d_mid.reshape(1, 1, 3) * np.float32(cfg.grain_strength)
    return (z * sigma_map).astype(np.float32)

def density_to_positive_scene(density: np.ndarray, cfg: Film35Config) -> np.ndarray:
    """Render negative density into a positive scene-like signal.

    This is a scanned-negative style rendering, not a calibrated print-stock model.
    Around 18% gray, density is normalized by the local characteristic-curve slope;
    toe and shoulder remain compressed because D(logE) is nonlinear away from gray.
    """
    d18 = density_at_reference(cfg).reshape(1, 1, 3)
    slope = density_slope_per_stop_at_reference(cfg).reshape(1, 1, 3)
    stops_equiv = (density - d18) / np.maximum(slope, 1e-06)
    stops_equiv = np.clip(stops_equiv, -16.0, 16.0)
    out = np.float32(cfg.reference_gray) * np.exp2(stops_equiv)
    return out.astype(np.float32)

def extended_reinhard_rgb(x: np.ndarray, white: float) -> np.ndarray:
    """Simple monotonic display compression; white maps approximately to 1."""
    x = np.maximum(x, 0.0).astype(np.float32)
    w2 = np.float32(max(white, 0.001) ** 2)
    return (x * (1.0 + x / w2) / (1.0 + x)).astype(np.float32)

def apply_scan_render_color(positive_rec709: np.ndarray, cfg: Film35Config, luma_weights: np.ndarray=REC709_LUMA) -> np.ndarray:
    """Apply the stock-inspired scanner balance and chroma rendering."""
    colored = apply_matrix_rgb(positive_rec709, cfg.scan_render_matrix)
    y = np.einsum('...j,j->...', colored, luma_weights, optimize=True).astype(np.float32)
    colored = y[..., None] + np.float32(cfg.output_saturation) * (colored - y[..., None])
    return np.maximum(colored, 0.0).astype(np.float32)

def film_process_frame(dji_rec709_rgb: np.ndarray, cfg: Film35Config, rng: np.random.Generator) -> np.ndarray:
    """Process DJI-LUT-normalized Rec.709 RGB into an GOLD-like Rec.709 scan."""
    scene = rec709_eotf(dji_rec709_rgb)
    scene *= np.float32(2.0 ** cfg.exposure_stops)
    scene = apply_film_psf(scene, cfg)
    scene = apply_halation(scene, cfg)
    density, stops = film_density_from_scene(scene, cfg)
    density = apply_adjacency(density, cfg)
    if cfg.grain_strength > 0.0:
        density += generate_correlated_grain(density.shape, stops, cfg, rng)
    if cfg.scanner_sigma_px > 0.05:
        density = gaussian_blur_rgb_same_sigma(density, cfg.scanner_sigma_px)
    positive_rec709 = density_to_positive_scene(density, cfg)
    positive_rec709 *= np.float32(2.0 ** cfg.display_exposure_stops)
    positive_rec709 = apply_scan_render_color(positive_rec709, cfg)
    rec709_linear = extended_reinhard_rgb(positive_rec709, cfg.display_white)
    rec709_linear = compress_rgb_to_unit_gamut(rec709_linear, REC709_LUMA)
    rec709 = rec709_oetf(rec709_linear)
    return np.clip(rec709, 0.0, 1.0).astype(np.float32)

def hdr_luminance_shoulder(positive_rec2020: np.ndarray, luma_weights: np.ndarray=REC2020_LUMA) -> np.ndarray:
    """Preserve diffuse values and smoothly roll highlights into HLG headroom."""
    rgb = np.maximum(np.asarray(positive_rec2020, dtype=np.float32), 0.0)
    y = np.einsum('...j,j->...', rgb, luma_weights, optimize=True).astype(np.float32)
    span = np.float32(HLG_MAX_RELATIVE_TO_DIFFUSE - 1.0)
    rolled = np.where(y <= 1.0, y, 1.0 + span * (1.0 - np.exp(-(y - 1.0) / span))).astype(np.float32)
    scale = np.divide(rolled, y, out=np.zeros_like(rolled), where=y > 1e-12)
    return (rgb * scale[..., None]).astype(np.float32)

def render_rec2020_hlg(positive_rec2020: np.ndarray) -> np.ndarray:
    """Map a positive scan (diffuse white=1) to Rec.2100 HLG signal RGB."""
    shouldered = hdr_luminance_shoulder(positive_rec2020, REC2020_LUMA)
    bounded = compress_rgb_to_bounded_gamut(shouldered, float(HLG_MAX_RELATIVE_TO_DIFFUSE), REC2020_LUMA)
    hlg_scene = bounded * HLG_DIFFUSE_SCENE
    return np.clip(hlg_oetf(hlg_scene), 0.0, 1.0).astype(np.float32)

def configure_hdr_film_space(cfg: Film35Config) -> None:
    """Gold prototype color/halation coefficients are already in Rec.2020."""
    return

def film_process_frame_hlg_legacy(dlogm_rgb: np.ndarray, cfg: Film35Config, rng: np.random.Generator, transform: ApproxDLogMTransform) -> np.ndarray:
    """Process original D-Log M into an GOLD-inspired Rec.2100 HLG frame."""
    scene = approximate_dlogm_to_rec2020(dlogm_rgb, transform)
    scene *= np.float32(2.0 ** cfg.exposure_stops)
    scene = apply_film_psf(scene, cfg)
    scene = apply_halation(scene, cfg, REC2020_LUMA)
    density, stops = film_density_from_scene(scene, cfg)
    density = apply_adjacency(density, cfg)
    if cfg.grain_strength > 0.0:
        density += generate_correlated_grain(density.shape, stops, cfg, rng)
    if cfg.scanner_sigma_px > 0.05:
        density = gaussian_blur_rgb_same_sigma(density, cfg.scanner_sigma_px)
    positive = density_to_positive_scene(density, cfg)
    positive *= np.float32(2.0 ** cfg.display_exposure_stops)
    positive = apply_scan_render_color(positive, cfg, REC2020_LUMA)
    return render_rec2020_hlg(positive)

@dataclass(frozen=True)
class ScanCalibration:
    density_grids: tuple[np.ndarray, ...]
    positive_grids: tuple[np.ndarray, ...]
    positive_white: float

@lru_cache(maxsize=8)
def _cached_scan_calibration(key: tuple) -> ScanCalibration:
    """Neutral-axis scanner calibration; retain the mean fitted Gold response.

    For each record q_c(D) = gray * expm1(ln(2)*(D-Dmin)/m_c) /
    expm1(ln(2)*(Dgray-Dmin)/m_c). Thus Dmin maps to zero and gray is
    unchanged. The common neutral response is sum(w_c*q_c(D_c(E))).
    Three monotone 1-D scanner curves align all records to that response.
    This is a rendering calibration, not a spectral inversion of the film.
    """
    ref, *arrays = key
    dmin, gamma, toe, shoulder, kt, ks = [np.asarray(a, np.float64) for a in arrays]
    x = np.linspace(-8.0, 8.0, 65537, dtype=np.float64)

    def sensitometry(v):
        v = np.asarray(v)[..., None]
        return dmin + gamma * (np.logaddexp(0, kt * (v - toe)) / kt - np.logaddexp(0, ks * (v - shoulder)) / ks)
    d18 = sensitometry(0.0)
    slopes = gamma * (1 / (1 + np.exp(kt * toe)) - 1 / (1 + np.exp(ks * shoulder))) * np.log10(2)
    scale = np.log(2) / slopes
    denom = np.expm1((d18 - dmin) * scale)

    def common(d):
        q = ref * np.expm1(np.maximum(d - dmin, 0) * scale) / denom
        return q @ REC2020_LUMA.astype(np.float64)
    dense_d = sensitometry(x)
    common_q = common(dense_d)
    dmax = dmin + gamma * (shoulder - toe)
    dw = sensitometry(np.log10(1 / ref))
    white = float(common(dw))
    grids, values = ([], [])
    for c in range(3):
        grid = np.unique(np.r_[np.linspace(dmin[c], dmax[c], 8193), d18[c], dw[c]].astype(np.float32))
        dd, indices = np.unique(dense_d[:, c], return_index=True)
        q = np.interp(grid.astype(np.float64), dd, common_q[indices]).astype(np.float32)
        q[0] = 0.0
        q[-1] = np.float32(common(dmax))
        q[np.argmin(abs(grid - d18[c]))] = np.float32(ref)
        q[np.argmin(abs(grid - dw[c]))] = np.float32(white)
        grids.append(grid)
        values.append(np.maximum.accumulate(q))
    return ScanCalibration(tuple(grids), tuple(values), white)

def build_scan_calibration(cfg: Film35Config) -> ScanCalibration:
    return _cached_scan_calibration((float(cfg.reference_gray), *(tuple((float(v) for v in getattr(cfg, name))) for name in ('dmin', 'gamma_d', 'toe_x', 'shoulder_x', 'toe_k', 'shoulder_k'))))

def calibrated_positive(density, calibration, xp=np):
    """CPU/CUDA share the same scanner tables and arithmetic."""
    channels = [xp.interp(xp.ascontiguousarray(density[..., c]), calibration.density_grids[c], calibration.positive_grids[c]) for c in range(3)]
    return xp.stack(channels, axis=-1).astype(xp.float32)

def grain_formation_envelope(density, cfg, xp=np):
    """Fade density noise smoothly at unexposed film; no colored black speckles."""
    dmin = xp.asarray(cfg.dmin, dtype=xp.float32)
    span = xp.asarray(cfg.gamma_d * (cfg.shoulder_x - cfg.toe_x), dtype=xp.float32)
    t = xp.clip((density - dmin) / (xp.float32(0.06) * span), 0, 1)
    return t * t * (3 - 2 * t)

def balanced_blur(img, sigma, xp=np):
    """Identical kernel support and mirrored borders on both backends."""
    if sigma <= 0.05:
        return img.copy()
    radius = int(3.0 * float(sigma) + 0.5)
    if xp is np:
        import cv2
        return cv2.GaussianBlur(img, (2 * radius + 1, 2 * radius + 1), sigmaX=float(sigma), sigmaY=float(sigma), borderType=cv2.BORDER_REFLECT_101)
    from cupyx.scipy.ndimage import gaussian_filter as cuda_gaussian_filter
    axes = (sigma, sigma, 0.0) if img.ndim == 3 else (sigma, sigma)
    return cuda_gaussian_filter(img, sigma=axes, mode='mirror', truncate=3.0)

def balanced_capture(scene, cfg, xp=np):
    """Film PSF then normalized red-biased scattering, in linear exposure.

    (1-a_c)*E_c + a_c*sum(w_j*G_j(E_c)) preserves every constant field,
    unlike adding a blurred luminance field to the whole image. Spatial scales
    remain artistic 135-format approximations, not measured Gold halation/MTF.
    """
    width = scene.shape[1]
    if cfg.film_psf_strength > 0:
        sigmas = mm_to_px(cfg.film_psf_sigma_mm, width, cfg.gate_width_mm)
        a = float(cfg.film_psf_strength)
        scene = xp.stack([(1 - a) * scene[..., c] + a * balanced_blur(scene[..., c], float(sigmas[c]), xp) for c in range(3)], axis=-1)
    if cfg.halation_strength > 0:
        halo = xp.zeros_like(scene)
        weights = np.asarray(cfg.halation_weights, np.float64)
        weights = weights / weights.sum()
        for sigma, weight in zip(cfg.halation_sigma_mm, weights):
            halo += xp.float32(weight) * balanced_blur(scene, float(mm_to_px(sigma, width, cfg.gate_width_mm)), xp)
        a = -xp.expm1(-xp.asarray(cfg.halation_base_coeff, dtype=xp.float32) * xp.float32(cfg.halation_strength))
        scene = scene * (1 - a) + halo * a
    return scene.astype(xp.float32)

def balanced_adjacency(density, cfg, xp=np):
    if np.max(np.abs(cfg.adjacency_amount)) <= 0:
        return density
    sigma = float(mm_to_px(cfg.adjacency_sigma_mm, density.shape[1], cfg.gate_width_mm))
    detail = density - balanced_blur(density, sigma, xp)
    return density + detail * xp.asarray(cfg.adjacency_amount, dtype=xp.float32)

def balanced_scan_color(positive, cfg, xp=np):
    """Restrained Gold warmth in midtones; keep luminance and deep-black balance."""
    weights = xp.asarray(REC2020_LUMA)
    y = xp.sum(positive * weights, axis=-1, keepdims=True)
    matrix = xp.asarray(cfg.scan_render_matrix)
    warm = xp.einsum('...j,ij->...i', positive, matrix, optimize=True)
    warm_y = xp.sum(warm * weights, axis=-1, keepdims=True)
    warm *= y / xp.maximum(warm_y, xp.float32(1e-12))
    envelope = y / (y + xp.float32(0.02)) / (1 + (y / xp.float32(2.0)) ** 2)
    colored = positive + xp.float32(cfg.warmth) * envelope * (warm - positive)
    return y + xp.float32(cfg.balanced_saturation) * (colored - y)

def tone_curve_parameters(cfg, positive_white):
    """Solve a bounded Hill curve from black, middle-gray and diffuse-white nits.

    L(x) = B + (P-B)*x^p/(x^p+a).
    p = log(odds(W)/odds(G))/log(x_white/x_gray),
    a = x_gray^p/odds(G), odds(L)=(L-B)/(P-L).
    All anchors are display-light targets. No independent channel shoulders.
    """
    b, g, w, p = (cfg.black_nits, cfg.gray_nits, cfg.diffuse_white_nits, cfg.peak_nits)
    if not 0 <= b < g < w < p:
        raise ValueError('Require 0 <= black < gray < diffuse white < peak luminance')
    og, ow = ((g - b) / (p - g), (w - b) / (p - w))
    power = math.log(ow / og) / math.log(positive_white / cfg.reference_gray)
    a = cfg.reference_gray ** power / og
    return (power, a)

def film_display_luminance(y, cfg, positive_white, xp=np):
    power, a = tone_curve_parameters(cfg, positive_white)
    t = xp.power(xp.maximum(y, 0), xp.float32(power))
    return xp.float32(cfg.black_nits) + xp.float32(cfg.peak_nits - cfg.black_nits) * t / (t + xp.float32(a))

def smooth_gamut_compression(rgb, maximum=1.0, xp=np):
    """C1 soft knee along constant-Rec.2020-luminance chroma rays.

    Keeps the hue ray and Y fixed; compresses before reaching the boundary.
    Hue-ray preservation here means linear RGB, not perceptually uniform hue.
    """
    weights = xp.asarray(REC2020_LUMA)
    y = xp.sum(rgb * weights, axis=-1, keepdims=True)
    y = xp.clip(y, 0, maximum)
    d = rgb - y
    ratios = xp.where(d >= 0, d / xp.maximum(maximum - y, xp.float32(1e-12)), -d / xp.maximum(y, xp.float32(1e-12)))
    r = xp.max(ratios, axis=-1, keepdims=True)
    tau, span = (xp.float32(0.8), xp.float32(0.2))
    e = xp.maximum(r - tau, 0)
    compressed = tau + span * e / xp.sqrt(span * span + e * e)
    scale = xp.where(r > tau, compressed / xp.maximum(r, xp.float32(1e-12)), 1)
    return xp.clip(y + scale * d, 0, maximum).astype(xp.float32)

def display_nits_to_hlg(rgb_nits, peak_nits=1000.0, xp=np):
    """BT.2100 inverse OOTF then OETF, reference black assumed zero.

    Scene Y = (display Y / Lw)^(1/gamma), gamma=1.2+0.42*log10(Lw/1000).
    A constant-Y gamut compression after inverse OOTF fits the HLG RGB cube.
    The creative black floor is already in rgb_nits; it is not a display offset.
    """
    gamma = 1.2 + 0.42 * math.log10(float(peak_nits) / 1000.0)
    y = xp.sum(rgb_nits * xp.asarray(REC2020_LUMA), axis=-1, keepdims=True)
    sy = xp.power(xp.maximum(y, 0) / xp.float32(peak_nits), xp.float32(1 / gamma))
    scene = rgb_nits * (sy / xp.maximum(y, xp.float32(1e-12)))
    scene = smooth_gamut_compression(scene, xp=xp)
    lo = xp.sqrt(3 * scene)
    hi = xp.float32(HLG_A) * xp.log(xp.maximum(12 * scene - xp.float32(HLG_B), xp.float32(1e-12))) + xp.float32(HLG_C)
    return xp.where(scene <= xp.float32(1 / 12), lo, hi).astype(xp.float32)

def hlg_to_display_nits(signal, peak_nits=1000.0):
    """Reference-display EOTF used by diagnostics and preview conversion."""
    scene = hlg_inverse_oetf(signal)
    y = np.maximum(np.sum(scene * REC2020_LUMA, axis=-1, keepdims=True), 0)
    gamma = 1.2 + 0.42 * math.log10(float(peak_nits) / 1000.0)
    return (peak_nits * scene * np.power(y, gamma - 1)).astype(np.float32)

def render_balanced_hlg(positive, cfg, positive_white, xp=np):
    positive = positive * xp.float32(2 ** cfg.display_exposure_stops)
    positive = balanced_scan_color(positive, cfg, xp)
    y = xp.maximum(xp.sum(positive * xp.asarray(REC2020_LUMA), axis=-1, keepdims=True), 0)
    luminance = film_display_luminance(y, cfg, positive_white, xp)
    chroma = positive - y
    chroma_gain = (luminance - xp.float32(cfg.black_nits)) / xp.maximum(y, xp.float32(1e-12))
    h = xp.clip((luminance - cfg.diffuse_white_nits) / (cfg.peak_nits - cfg.diffuse_white_nits), 0, 1)
    desat = 1 - xp.float32(cfg.highlight_desat) * (h * h * (3 - 2 * h))
    display = luminance + chroma * chroma_gain * desat
    return display_nits_to_hlg(display, cfg.peak_nits, xp)

def film_process_frame_hlg(dlogm_rgb, cfg, rng, transform):
    if cfg.render_style == 'legacy':
        return film_process_frame_hlg_legacy(dlogm_rgb, cfg, rng, transform)
    scene = approximate_dlogm_to_rec2020(dlogm_rgb, transform)
    scene *= np.float32(2 ** cfg.exposure_stops)
    scene = balanced_capture(scene, cfg)
    density, stops = film_density_from_scene(scene, cfg)
    density = balanced_adjacency(density, cfg)
    if cfg.grain_strength > 0:
        density += generate_correlated_grain(density.shape, stops, cfg, rng) * grain_formation_envelope(density, cfg)
    if cfg.scanner_sigma_px > 0.05:
        density = balanced_blur(density, cfg.scanner_sigma_px)
    calibration = build_scan_calibration(cfg)
    positive = calibrated_positive(density, calibration)
    return render_balanced_hlg(positive, cfg, calibration.positive_white)
