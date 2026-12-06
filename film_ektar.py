"""Packaged pure film math from dji_action6_ektar100_film_v2.py.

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
_M1_709_LMS_F64 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float64)
_M1_709_LMS_F64 /= _M1_709_LMS_F64.sum(axis=1, keepdims=True)
_M1_2020_LMS_F64 = _M1_709_LMS_F64 @ REC2020_TO_REC709.astype(np.float64)
_M1_2020_LMS_F64 /= _M1_2020_LMS_F64.sum(axis=1, keepdims=True)
_M2_LMS_OKLAB_F64 = np.array([[0.2104542553, 0.793617785, -0.0040720468], [1.9779984951, -2.428592205, 0.4505937099], [0.0259040371, 0.7827717662, -0.808675766]], dtype=np.float64)
_M2_LMS_OKLAB_F64[0] /= _M2_LMS_OKLAB_F64[0].sum()
_M2_LMS_OKLAB_F64[1, 2] = -(_M2_LMS_OKLAB_F64[1, 0] + _M2_LMS_OKLAB_F64[1, 1])
_M2_LMS_OKLAB_F64[2, 2] = -(_M2_LMS_OKLAB_F64[2, 0] + _M2_LMS_OKLAB_F64[2, 1])
M1_709_TO_LMS = _M1_709_LMS_F64.astype(np.float32)
M1_LMS_TO_709 = np.linalg.inv(_M1_709_LMS_F64).astype(np.float32)
M1_2020_TO_LMS = _M1_2020_LMS_F64.astype(np.float32)
M1_LMS_TO_2020 = np.linalg.inv(_M1_2020_LMS_F64).astype(np.float32)
M2_LMS_TO_OKLAB = _M2_LMS_OKLAB_F64.astype(np.float32)
M2_OKLAB_TO_LMS = np.linalg.inv(_M2_LMS_OKLAB_F64).astype(np.float32)
HLG_A = np.float32(0.17883277)
HLG_B = np.float32(1.0 - 4.0 * float(HLG_A))
HLG_C = np.float32(0.5 - float(HLG_A) * math.log(4.0 * float(HLG_A)))
HLG_DIFFUSE_SIGNAL = np.float32(0.75)

@dataclass(frozen=True)
class ApproxDLogMTransform:
    """LUT-derived Action 6 D-Log M scene-linear transform (3x3 + 2nd-order RPCC)."""
    curve_grid: np.ndarray
    curve_values: np.ndarray
    matrix_to_rec2020: np.ndarray
    matrix_to_rec709: np.ndarray
    rpcc_to_rec2020: np.ndarray
    rpcc_to_rec709: np.ndarray
    gray_code: float
    headroom_stops: float
    peak_scene_linear: float
    fit_rmse_matrix: float
    fit_rmse_rpcc: float
    low_slope: float
    high_slope: float
    use_rpcc: bool = True

@dataclass
class Film35ConfigV2:
    """KODAK EKTAR 100-inspired 135-format physical & perceptual model (v2)."""
    stock_name: str = 'KODAK EKTAR 100-inspired (v2 calibrated)'
    stock_speed_iso: int = 100
    gate_width_mm: float = 36.0
    exposure_stops: float = 0.0
    reference_gray: float = 0.18
    sdr_input_mode: str = 'scene'
    color_model: str = 'rpcc'
    film_psf_sigma_mm: np.ndarray = field(default_factory=lambda: np.array([0.0048, 0.0042, 0.0039], dtype=np.float32))
    film_psf_strength: float = 0.9
    halation_sigma_mm: tuple[float, float] = (0.042, 0.115)
    halation_weights: tuple[float, float] = (0.72, 0.28)
    halation_narrow_source: np.ndarray = field(default_factory=lambda: np.array([0.6, 0.35, 0.05], dtype=np.float32))
    halation_wide_source: np.ndarray = field(default_factory=lambda: np.array([0.78, 0.2, 0.02], dtype=np.float32))
    halation_base_coeff: np.ndarray = field(default_factory=lambda: np.array([0.095, 0.024, 0.004], dtype=np.float32))
    halation_strength: float = 0.12
    dmin: np.ndarray = field(default_factory=lambda: np.array([0.2, 0.63, 0.83], dtype=np.float32))
    gamma_d: np.ndarray = field(default_factory=lambda: np.array([0.62, 0.65, 0.69], dtype=np.float32))
    toe_x: np.ndarray = field(default_factory=lambda: np.array([-1.13, -1.13, -1.13], dtype=np.float32))
    shoulder_x: np.ndarray = field(default_factory=lambda: np.array([1.89, 1.89, 1.89], dtype=np.float32))
    toe_k: np.ndarray = field(default_factory=lambda: np.array([4.0, 4.0, 4.0], dtype=np.float32))
    shoulder_k: np.ndarray = field(default_factory=lambda: np.array([3.2, 3.2, 3.2], dtype=np.float32))
    adjacency_sigma_mm: float = 0.018
    adjacency_amount: np.ndarray = field(default_factory=lambda: np.array([0.105, 0.095, 0.085], dtype=np.float32))
    grain_sigma_d_mid: np.ndarray = field(default_factory=lambda: np.array([0.0078, 0.0094, 0.0126], dtype=np.float32))
    grain_fine_sigma_mm: np.ndarray = field(default_factory=lambda: np.array([0.0044, 0.0048, 0.0053], dtype=np.float32))
    grain_clump_sigma_mm: np.ndarray = field(default_factory=lambda: np.array([0.0105, 0.0112, 0.0122], dtype=np.float32))
    grain_scale_weights: tuple[float, float] = (0.72, 0.28)
    grain_corr: np.ndarray = field(default_factory=lambda: np.array([[1.0, 0.22, 0.1], [0.22, 1.0, 0.2], [0.1, 0.2, 1.0]], dtype=np.float32))
    grain_strength: float = 0.55
    grain_seed: int = 2008
    interimage_sat: float = 1.22
    interimage_center_stops: float = 0.2
    interimage_width_stops: float = 3.6
    dir_coupling_matrix: np.ndarray = field(default_factory=lambda: np.array([[0.03, -0.02, -0.01], [-0.012, 0.026, -0.014], [-0.018, -0.007, 0.025]], dtype=np.float32))
    scanner_black_point: float = 0.95
    print_contrast: float = 1.24
    highlight_desat_blend: float = 0.65
    scene_white_linear: float = 7.873208
    display_exposure_stops: float = 0.0
    scan_render_matrix: np.ndarray = field(default_factory=lambda: np.array([[1.032, -0.012, -0.02], [-0.01, 1.024, -0.014], [-0.018, -0.006, 1.024]], dtype=np.float32))
    oklch_grade_strength: float = 1.0
    gamut_soft_knee_tau: float = 0.82
    scanner_sigma_px: float = 0.32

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

def rec709_inverse_oetf(encoded: np.ndarray) -> np.ndarray:
    """Inverse BT.709 OETF."""
    encoded = np.asarray(encoded, dtype=np.float32)
    linear = np.where(encoded < 0.081, encoded / 4.5, np.power(np.maximum((encoded + 0.099) / 1.099, 0.0), 1.0 / 0.45))
    return np.maximum(linear, 0.0).astype(np.float32)

def rec709_oetf(x: np.ndarray) -> np.ndarray:
    """BT.709 OETF applied to non-negative linear-light RGB."""
    x = np.maximum(x, 0.0).astype(np.float32)
    return np.where(x < 0.018, 4.5 * x, 1.099 * np.power(x, 0.45) - 0.099).astype(np.float32)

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

def softplus(z: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, k * z) / k

def sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))

def apply_matrix_rgb(img: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return np.einsum('...j,ij->...i', img, matrix, optimize=True).astype(np.float32)

def apply_rpcc_rgb(img: np.ndarray, rpcc_matrix: np.ndarray) -> np.ndarray:
    """Evaluate 2nd-order degree-1 Root-Polynomial Color Correction.

    Basis: [R, G, B, sqrt(R*G), sqrt(G*B), sqrt(R*B)].
    Because every basis term is homogeneous of degree 1 and each row of
    `rpcc_matrix` sums to 1.0, this transform is strictly exposure-invariant
    (f(k * RGB) == k * f(RGB)) and preserves neutral grays identically.
    """
    pos = np.maximum(np.asarray(img, dtype=np.float32), 0.0)
    r = pos[..., 0]
    g = pos[..., 1]
    b = pos[..., 2]
    basis = np.stack((r, g, b, np.sqrt(r * g), np.sqrt(g * b), np.sqrt(r * b)), axis=-1)
    return np.einsum('...j,ij->...i', basis, rpcc_matrix, optimize=True).astype(np.float32)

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

def build_approx_dlogm_transform(lut_path: str | Path, headroom_stops: float=3.0, use_rpcc: bool=True) -> ApproxDLogMTransform:
    """Derive the Action 6 scene-linear curve, 3x3 matrix, and 2nd-order RPCC."""
    payload = load_dji_lut_payload(lut_path)
    size = DJI_LUT_SIZE
    coarse_grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    cube = payload.reshape(size, size, size, 3)
    diagonal = cube[np.arange(size), np.arange(size), np.arange(size)]
    diagonal_linear_709 = rec709_inverse_oetf(diagonal)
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
    peak_scene = float(curve_values[-1])
    provisional = ApproxDLogMTransform(curve_grid=curve_grid, curve_values=curve_values, matrix_to_rec2020=np.eye(3, dtype=np.float32), matrix_to_rec709=np.eye(3, dtype=np.float32), rpcc_to_rec2020=np.hstack((np.eye(3), np.zeros((3, 3)))).astype(np.float32), rpcc_to_rec709=np.hstack((np.eye(3), np.zeros((3, 3)))).astype(np.float32), gray_code=gray_code, headroom_stops=float(headroom_stops), peak_scene_linear=peak_scene, fit_rmse_matrix=math.nan, fit_rmse_rpcc=math.nan, low_slope=low_slope, high_slope=high_slope, use_rpcc=use_rpcc)
    b, g, r = np.meshgrid(coarse_grid, coarse_grid, coarse_grid, indexing='ij')
    encoded = np.stack((r, g, b), axis=-1).reshape(-1, 3).astype(np.float32)
    source = _curve_response_numpy(encoded, provisional)
    target_linear_709 = rec709_inverse_oetf(payload)
    target_rec2020 = apply_matrix_rgb(target_linear_709, REC709_TO_REC2020)
    mask = np.all((encoded >= 0.125) & (encoded <= 0.4375), axis=1)
    mask &= np.all((payload > 0.001) & (payload < 0.999), axis=1)
    source_fit = source[mask].astype(np.float64)
    target_fit_2020 = target_rec2020[mask].astype(np.float64)
    if source_fit.shape[0] < 100:
        raise ValueError('Insufficient unclipped DJI LUT samples for camera color fit')
    predictors_3x3 = source_fit[:, :2] - source_fit[:, 2, None]
    rows_3x3 = []
    for channel in range(3):
        coefficients = np.linalg.lstsq(predictors_3x3, target_fit_2020[:, channel] - source_fit[:, 2], rcond=None)[0]
        rows_3x3.append([coefficients[0], coefficients[1], 1.0 - coefficients.sum()])
    matrix_2020 = np.asarray(rows_3x3, dtype=np.float32)
    matrix_709 = (REC2020_TO_REC709.astype(np.float64) @ np.asarray(rows_3x3)).astype(np.float32)
    matrix_709[:, 2] = 1.0 - (matrix_709[:, 0] + matrix_709[:, 1])
    fitted_3x3 = apply_matrix_rgb(source[mask], matrix_2020)
    fit_rmse_matrix = float(np.sqrt(np.mean((fitted_3x3 - target_rec2020[mask]) ** 2)))
    R, G, B = (source_fit[:, 0], source_fit[:, 1], source_fit[:, 2])
    c_rg = np.sqrt(np.maximum(R * G, 0.0)) - 0.5 * (R + G)
    c_gb = np.sqrt(np.maximum(G * B, 0.0)) - 0.5 * (G + B)
    c_rb = np.sqrt(np.maximum(R * B, 0.0)) - 0.5 * (R + B)
    p_rpcc = np.stack((R - B, G - B, c_rg, c_gb, c_rb), axis=-1)
    ridge = np.diag([0.0, 0.0, 0.01, 0.01, 0.01])
    gram = p_rpcc.T @ p_rpcc + ridge
    rows_rpcc_2020 = []
    for channel in range(3):
        rhs = p_rpcc.T @ (target_fit_2020[:, channel] - B)
        a1, a2, d1, d2, d3 = np.linalg.solve(gram, rhs)
        a3 = 1.0 - a1 - a2
        cR = a1 - 0.5 * d1 - 0.5 * d3
        cG = a2 - 0.5 * d1 - 0.5 * d2
        cB = a3 - 0.5 * d2 - 0.5 * d3
        rows_rpcc_2020.append([cR, cG, cB, d1, d2, d3])
    rpcc_2020_f64 = np.asarray(rows_rpcc_2020, dtype=np.float64)
    rpcc_709_f64 = REC2020_TO_REC709.astype(np.float64) @ rpcc_2020_f64
    rpcc_2020 = rpcc_2020_f64.astype(np.float32)
    rpcc_709 = rpcc_709_f64.astype(np.float32)
    rpcc_2020[:, 2] = 1.0 - (rpcc_2020[:, 0] + rpcc_2020[:, 1] + rpcc_2020[:, 3] + rpcc_2020[:, 4] + rpcc_2020[:, 5])
    rpcc_709[:, 2] = 1.0 - (rpcc_709[:, 0] + rpcc_709[:, 1] + rpcc_709[:, 3] + rpcc_709[:, 4] + rpcc_709[:, 5])
    fitted_rpcc = apply_rpcc_rgb(source[mask], rpcc_2020)
    fit_rmse_rpcc = float(np.sqrt(np.mean((fitted_rpcc - target_rec2020[mask]) ** 2)))
    return ApproxDLogMTransform(curve_grid=curve_grid, curve_values=curve_values, matrix_to_rec2020=matrix_2020, matrix_to_rec709=matrix_709, rpcc_to_rec2020=rpcc_2020, rpcc_to_rec709=rpcc_709, gray_code=gray_code, headroom_stops=float(headroom_stops), peak_scene_linear=peak_scene, fit_rmse_matrix=fit_rmse_matrix, fit_rmse_rpcc=fit_rmse_rpcc, low_slope=low_slope, high_slope=high_slope, use_rpcc=use_rpcc)

def compress_negative_rgb_to_gamut(rgb: np.ndarray, luma_weights: np.ndarray=REC709_LUMA) -> np.ndarray:
    """Compress negative RGB components toward neutral while preserving luminance."""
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

def smooth_compress_rgb_to_bounded_gamut(rgb: np.ndarray, maximum: float, luma_weights: np.ndarray=REC709_LUMA, soft_knee_tau: float=0.82) -> np.ndarray:
    """C1-smooth constant-luminance gamut compression into [0, maximum]^3.

    Computes the normalized gamut radius r along the constant-luminance ray
    from [Y, Y, Y] to `rgb` and applies an algebraic soft knee above `tau`:
        r_comp = tau + (1 - tau) * (r - tau) / sqrt((1 - tau)^2 + (r - tau)^2)
    Because r_comp < 1.0 for all finite r > tau, saturated primaries roll off
    smoothly into the boundary without hard clipping, while preserving in-range
    luminance Y identically.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    upper = np.float32(max(float(maximum), 1e-06))
    y = np.einsum('...j,j->...', rgb, luma_weights, optimize=True).astype(np.float32)
    y_clamped = np.clip(y, 0.0, upper)
    ref = y_clamped[..., None]
    delta = rgb - ref
    pos_lim = np.where(delta > 1e-08, (upper - ref) / np.maximum(delta, 1e-08), 1000000.0)
    neg_lim = np.where(delta < -1e-08, ref / np.maximum(-delta, 1e-08), 1000000.0)
    limit_scale = np.minimum(np.min(pos_lim, axis=-1), np.min(neg_lim, axis=-1))
    r = 1.0 / np.maximum(limit_scale, 1e-06)
    tau = np.float32(np.clip(soft_knee_tau, 0.0, 0.999))
    span = np.float32(max(1.0 - float(tau), 0.0001))
    excess = np.maximum(r - tau, 0.0)
    r_comp = np.where(r <= tau, r, tau + span * excess / np.sqrt(span * span + excess * excess))
    scale = np.where(r > 1e-06, r_comp / np.maximum(r, 1e-06), 1.0).astype(np.float32)
    scale = np.clip(scale, 0.0, 1.0)
    return np.clip(ref + scale[..., None] * delta, 0.0, upper).astype(np.float32)

def compress_rgb_to_unit_gamut(rgb: np.ndarray, luma_weights: np.ndarray=REC709_LUMA, soft_knee_tau: float=0.82) -> np.ndarray:
    return smooth_compress_rgb_to_bounded_gamut(rgb, 1.0, luma_weights, soft_knee_tau=soft_knee_tau)

def dlogm_to_scene_linear(encoded_rgb: np.ndarray, transform: ApproxDLogMTransform, target_space: str='rec709') -> np.ndarray:
    """Convert Action 6 D-Log M RGB into scene-linear Rec.709 or Rec.2020."""
    expanded = _curve_response_numpy(encoded_rgb, transform)
    if target_space == 'rec2020':
        luma = REC2020_LUMA
        if transform.use_rpcc:
            scene = apply_rpcc_rgb(expanded, transform.rpcc_to_rec2020)
        else:
            scene = apply_matrix_rgb(expanded, transform.matrix_to_rec2020)
    else:
        luma = REC709_LUMA
        if transform.use_rpcc:
            scene = apply_rpcc_rgb(expanded, transform.rpcc_to_rec709)
        else:
            scene = apply_matrix_rgb(expanded, transform.matrix_to_rec709)
    return compress_negative_rgb_to_gamut(scene, luma)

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

def apply_film_psf(scene: np.ndarray, cfg: Film35ConfigV2) -> np.ndarray:
    """Approximate 35 mm Ektar 100 capture MTF by a channel-dependent Gaussian PSF."""
    if cfg.film_psf_strength <= 0.0:
        return scene
    _, w, _ = scene.shape
    sigma_px = mm_to_px(cfg.film_psf_sigma_mm, w, cfg.gate_width_mm)
    a = float(np.clip(cfg.film_psf_strength, 0.0, 1.0))
    out = np.empty_like(scene)
    for c in range(3):
        blurred = gaussian_blur_channel(scene[..., c], float(sigma_px[c]))
        out[..., c] = scene[..., c] * (1.0 - a) + blurred * a
    return out

def apply_halation(scene: np.ndarray, cfg: Film35ConfigV2) -> np.ndarray:
    """Two-component cross-channel linear-light halation before sensitometry.

    Narrow component models intra-emulsion/undercoat scatter; wide component
    models long-wavelength light penetrating the emulsion and reflecting from
    the film base back into the red (and partially green) sensitive layers.
    """
    if cfg.halation_strength <= 0.0:
        return scene
    _, w, _ = scene.shape
    sigma_narrow_px = float(mm_to_px(cfg.halation_sigma_mm[0], w, cfg.gate_width_mm))
    sigma_wide_px = float(mm_to_px(cfg.halation_sigma_mm[1], w, cfg.gate_width_mm))
    w_narrow, w_wide = (float(cfg.halation_weights[0]), float(cfg.halation_weights[1]))
    src_narrow = np.einsum('...j,j->...', scene, cfg.halation_narrow_source, optimize=True).astype(np.float32)
    src_wide = np.einsum('...j,j->...', scene, cfg.halation_wide_source, optimize=True).astype(np.float32)
    halo = np.zeros_like(src_narrow)
    if w_narrow != 0.0:
        halo += w_narrow * gaussian_blur_channel(src_narrow, sigma_narrow_px)
    if w_wide != 0.0:
        halo += w_wide * gaussian_blur_channel(src_wide, sigma_wide_px)
    coeff = cfg.halation_base_coeff.reshape(1, 1, 3) * np.float32(cfg.halation_strength)
    return (scene + halo[..., None] * coeff).astype(np.float32)

def film_density_from_scene(scene: np.ndarray, cfg: Film35ConfigV2) -> tuple[np.ndarray, np.ndarray]:
    """Convert scene-linear exposure to per-channel negative Status-M density."""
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

def density_at_reference(cfg: Film35ConfigV2) -> np.ndarray:
    x = np.zeros((1, 1, 3), dtype=np.float32)
    xt = cfg.toe_x.reshape(1, 1, 3)
    xs = cfg.shoulder_x.reshape(1, 1, 3)
    kt = cfg.toe_k.reshape(1, 1, 3)
    ks = cfg.shoulder_k.reshape(1, 1, 3)
    d = cfg.dmin.reshape(1, 1, 3) + cfg.gamma_d.reshape(1, 1, 3) * (softplus(x - xt, kt) - softplus(x - xs, ks))
    return d.reshape(3).astype(np.float32)

def density_asymptotic_bounds(cfg: Film35ConfigV2) -> tuple[np.ndarray, np.ndarray]:
    """Return (D_min_asymptotic, D_max_asymptotic) for normalized density lookups."""
    dmin = cfg.dmin.astype(np.float32)
    dmax = (cfg.dmin + cfg.gamma_d * (cfg.shoulder_x - cfg.toe_x)).astype(np.float32)
    return (dmin, dmax)

def density_slope_per_stop_at_reference(cfg: Film35ConfigV2) -> np.ndarray:
    """dD / d(stop) at 18% gray for each layer."""
    x = 0.0
    dD_dx = cfg.gamma_d * (sigmoid(cfg.toe_k * (x - cfg.toe_x)) - sigmoid(cfg.shoulder_k * (x - cfg.shoulder_x)))
    return (dD_dx * np.float32(math.log10(2.0))).astype(np.float32)

def positive_Calibration_anchors(cfg: Film35ConfigV2) -> tuple[np.ndarray, float, float]:
    """Compute per-channel positive black floor, neutral target floor, and positive white.

    Returns:
        floor_rgb: raw positive values at scene = 0 for R, G, B
        target_floor: neutral scalar floor after scanner black-point calibration
        pos_white: calibrated positive value at cfg.scene_white_linear
    """
    d18 = density_at_reference(cfg)
    slope = np.maximum(density_slope_per_stop_at_reference(cfg), 1e-06)
    dmin_asym, _ = density_asymptotic_bounds(cfg)
    u_floor = np.clip((dmin_asym - d18) / slope, -16.0, 16.0)
    floor_rgb = (cfg.reference_gray * np.exp2(u_floor)).astype(np.float32)
    beta = float(np.clip(cfg.scanner_black_point, 0.0, 1.0))
    target_floor = float((1.0 - beta) * np.mean(floor_rgb))
    sw = np.full((1, 1, 3), max(cfg.scene_white_linear, 0.25), dtype=np.float32)
    d_white, _ = film_density_from_scene(sw, cfg)
    u_white = np.clip((d_white.reshape(3) - d18) / slope, -16.0, 16.0)
    raw_white = cfg.reference_gray * np.exp2(u_white)
    cal_white = target_floor + (raw_white - floor_rgb) * ((cfg.reference_gray - target_floor) / np.maximum(cfg.reference_gray - floor_rgb, 1e-06))
    pos_white = float(np.mean(cal_white))
    return (floor_rgb, target_floor, pos_white)

def solve_filmic_tonescale(x_gray: float, y_gray: float, x_white: float, contrast_p: float) -> tuple[float, float, float]:
    """Closed-form Michaelis-Menten / Siragusano filmic tonescale solver.

    Solves T(x) = s1 * (x / (x + s0))^p such that:
        T(x_gray)  == y_gray
        T(x_white) == 1.0
    """
    p = float(max(contrast_p, 0.5))
    xg = float(max(x_gray, 0.0001))
    yg = float(np.clip(y_gray, 0.0001, 0.95))
    xw = float(max(x_white, xg * 1.25))
    r = yg ** (1.0 / p)
    denom = max(r * xw - xg, 1e-06)
    s0 = xg * xw * (1.0 - r) / denom
    s1 = ((xw + s0) / xw) ** p
    return (float(s0), float(s1), p)

def apply_adjacency(density: np.ndarray, cfg: Film35ConfigV2) -> np.ndarray:
    """Mild development adjacency (Mackie-line edge enhancement) in density domain."""
    if np.max(np.abs(cfg.adjacency_amount)) <= 0.0:
        return density
    _, w, _ = density.shape
    sigma_px = float(mm_to_px(cfg.adjacency_sigma_mm, w, cfg.gate_width_mm))
    blurred = gaussian_blur_rgb_same_sigma(density, sigma_px)
    high = density - blurred
    return (density + high * cfg.adjacency_amount.reshape(1, 1, 3)).astype(np.float32)

def grain_density_factor(density: np.ndarray, cfg: Film35ConfigV2) -> np.ndarray:
    """Density-dependent Ektar granularity modulation factor.

    Evaluated from normalized layer density d_norm in [0, 1] rather than raw
    pre-curve scene stops:
      - low/moderate in unexposed D_min shadows (where fewer dye clouds form),
      - peaks in the lower-mid density region (d_norm ~ 0.32),
      - tapers smoothly toward high density D_max.
    """
    dmin, dmax = density_asymptotic_bounds(cfg)
    span = np.maximum(dmax - dmin, 0.0001).reshape(1, 1, 3)
    d_norm = np.clip((density - dmin.reshape(1, 1, 3)) / span, 0.0, 1.0)
    bell = np.exp(-0.5 * ((d_norm - 0.34) / 0.24) ** 2)
    shelf = 1.0 / (1.0 + np.exp((d_norm - 0.68) / 0.14))
    return (0.48 + 0.38 * shelf + 0.28 * bell).astype(np.float32)

def generate_correlated_grain(density: np.ndarray, cfg: Film35ConfigV2, rng: np.random.Generator) -> np.ndarray:
    """Generate dual-scale spatially filtered, cross-layer-correlated density noise."""
    h, w, ch = density.shape
    assert ch == 3
    z = rng.standard_normal((h, w, 3), dtype=np.float32)
    fine_px = mm_to_px(cfg.grain_fine_sigma_mm, w, cfg.gate_width_mm)
    clump_px = mm_to_px(cfg.grain_clump_sigma_mm, w, cfg.gate_width_mm)
    w_fine, w_clump = (float(cfg.grain_scale_weights[0]), float(cfg.grain_scale_weights[1]))
    for c in range(3):
        raw_c = z[..., c]
        zc = w_fine * gaussian_blur_channel(raw_c, float(fine_px[c]))
        if w_clump > 0.0:
            zc += w_clump * gaussian_blur_channel(raw_c, float(clump_px[c]))
        zc -= np.float32(zc.mean(dtype=np.float64))
        std = float(zc.std(dtype=np.float64))
        if std < 1e-08:
            std = 1.0
        z[..., c] = zc / np.float32(std)
    corr = cfg.grain_corr.astype(np.float64)
    if np.linalg.eigvalsh(corr).min() <= 0:
        raise ValueError('grain_corr must be positive definite')
    L = np.linalg.cholesky(corr).astype(np.float32)
    z = np.einsum('...j,ij->...i', z, L, optimize=True).astype(np.float32)
    factor = grain_density_factor(density, cfg)
    sigma_map = factor * cfg.grain_sigma_d_mid.reshape(1, 1, 3) * np.float32(cfg.grain_strength)
    return (z * sigma_map).astype(np.float32)

def density_to_positive_scene(density: np.ndarray, cfg: Film35ConfigV2, luma_weights: np.ndarray=REC709_LUMA) -> np.ndarray:
    """Convert negative density to calibrated positive scene signal with DIR coupling.

    1) Computes stop-equivalent deviation u_c = (D_c - D18_c) / slope18_c.
    2) Applies exposure-windowed density-domain interimage saturation and
       DIR coupler cross-inhibition on (u_c - u_bar). Because u_c == u_bar on
       any neutral gray, neutrals are 100% invariant at every exposure, and
       because chroma amplification happens in log/density space prior to
       exp2(u'), positive RGB is strictly > 0 (never clips to negative).
    3) Applies scanner black-point calibration and highlight crossover alignment
       so neutral black -> neutral target_floor, 0.18 gray -> exact 0.18, and
       neutral white -> exact neutral positive white.
    """
    d18 = density_at_reference(cfg).reshape(1, 1, 3)
    slope = np.maximum(density_slope_per_stop_at_reference(cfg).reshape(1, 1, 3), 1e-06)
    u = np.clip((density - d18) / slope, -16.0, 16.0)
    ref_gray = np.float32(cfg.reference_gray)
    p0 = ref_gray * np.exp2(u)
    floor_rgb, target_floor, _ = positive_Calibration_anchors(cfg)
    f_rgb = floor_rgb.reshape(1, 1, 3)
    t_floor = np.float32(target_floor)
    scale_black = (ref_gray - t_floor) / np.maximum(ref_gray - f_rgb, 1e-06)
    cal_pos = np.maximum(t_floor + (p0 - f_rgb) * scale_black, np.float32(1e-08))
    if abs(cfg.interimage_sat - 1.0) > 1e-06 or np.max(np.abs(cfg.dir_coupling_matrix)) > 0.0:
        y0 = np.maximum(np.einsum('...j,j->...', cal_pos, luma_weights, optimize=True).astype(np.float32), np.float32(1e-08))
        u_cal = np.log2(cal_pos / ref_gray)
        u_y = np.log2(y0 / ref_gray)[..., None]
        delta_u = np.clip(u_cal - u_y, -6.0, 6.0)
        sigma_u = np.float32(max(cfg.interimage_width_stops, 0.25))
        u0 = np.float32(cfg.interimage_center_stops)
        env = np.exp(-0.5 * ((u_y - u0) / sigma_u) ** 2).astype(np.float32)
        sat_gain = np.float32(1.0) + np.float32(cfg.interimage_sat - 1.0) * env
        dir_term = np.einsum('...j,ij->...i', delta_u, cfg.dir_coupling_matrix, optimize=True).astype(np.float32)
        u_new = np.clip(u_y + sat_gain * delta_u + env * dir_term, -16.0, 16.0)
        p_inter = ref_gray * np.exp2(u_new)
        y_new = np.maximum(np.einsum('...j,j->...', p_inter, luma_weights, optimize=True).astype(np.float32), np.float32(1e-08))
        cal_pos = p_inter * (y0 / y_new)[..., None]
    return np.maximum(cal_pos, 0.0).astype(np.float32)

def apply_oklch_ektar_grade(linear_rgb: np.ndarray, cfg: Film35ConfigV2, color_space: str='rec709') -> np.ndarray:
    """Trig-free OkLab/OkLCh hue-selective Ektar rendering & dye-density richness.

    Uses unit-circle coordinates (u, v) = (a/C, b/C) = (cos h, sin h) and smooth
    von-Mises circular lobes exp(kappa * (u*cos(h0) + v*sin(h0) - 1)) to shape:
      - Crimson reds (h0 = 24 deg): deeper saturation and slight shift toward crimson
      - Skin-tone protection (h0 = 53 deg): damps chroma boost and hue shift on skin
      - Warm gold/amber (h0 = 78 deg): counteracts yellow-green highlight drift
      - Emerald foliage (h0 = 140 deg): separates greens and adds lush dye depth
      - Cyan-blue skies (h0 = 255 deg): classic Kodak sky shift & polarized-like depth
    Applies hue rotation via the norm-preserving rational Cayley transform
    so zero trigonometric calls (atan2/sin/cos) are executed per pixel.
    """
    strength = float(cfg.oklch_grade_strength)
    if strength <= 0.0:
        return linear_rgb
    m1_fwd = M1_2020_TO_LMS if color_space == 'rec2020' else M1_709_TO_LMS
    m1_inv = M1_LMS_TO_2020 if color_space == 'rec2020' else M1_LMS_TO_709
    pos = np.maximum(np.asarray(linear_rgb, dtype=np.float32), 0.0)
    lms_lin = apply_matrix_rgb(pos, m1_fwd)
    lms = np.cbrt(np.maximum(lms_lin, 0.0))
    lab = apply_matrix_rgb(lms, M2_LMS_TO_OKLAB)
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    C2 = a * a + b * b
    C = np.sqrt(C2)
    inv_C = 1.0 / np.maximum(C, np.float32(1e-06))
    u = a * inv_C
    v = b * inv_C
    c0_sq = np.float32(0.018 * 0.018)
    l_norm = np.clip(L, 0.0, 1.0)
    l_window = 4.0 * l_norm * (1.0 - 0.65 * l_norm)
    omega = C2 / (C2 + c0_sq) * np.clip(l_window, 0.0, 1.0) * np.float32(strength)
    w_red = np.exp(6.0 * (u * 0.91354546 + v * 0.40673664 - 1.0))
    w_skin = np.exp(10.0 * (u * 0.60181502 + v * 0.79863551 - 1.0))
    w_amber = np.exp(5.0 * (u * 0.20791169 + v * 0.9781476 - 1.0))
    w_green = np.exp(4.5 * (u * -0.76604444 + v * 0.64278761 - 1.0))
    w_sky = np.exp(5.0 * (u * -0.25881905 + v * -0.96592583 - 1.0))
    skin_guard = 1.0 - 0.7 * w_skin
    delta_c = 0.1 * w_red * skin_guard + 0.05 * w_amber * skin_guard + 0.06 * w_green + 0.11 * w_sky
    c_scale = 1.0 + omega * delta_c
    delta_h = omega * (-0.032 * w_red * skin_guard - 0.024 * w_amber * skin_guard + 0.03 * w_green - 0.042 * w_sky)
    t = 0.5 * delta_h
    t2 = t * t
    inv_denom = 1.0 / (1.0 + t2)
    cos_dh = (1.0 - t2) * inv_denom
    sin_dh = 2.0 * t * inv_denom
    a_rot = a * cos_dh - b * sin_dh
    b_rot = b * cos_dh + a * sin_dh
    a_new = a_rot * c_scale
    b_new = b_rot * c_scale
    hk_density = omega * np.minimum(C, 0.25) * (0.22 * w_sky + 0.12 * w_red * skin_guard + 0.1 * w_green)
    L_new = L * (1.0 - hk_density)
    lab_new = np.stack((L_new, a_new, b_new), axis=-1).astype(np.float32)
    lms_new = np.maximum(apply_matrix_rgb(lab_new, M2_OKLAB_TO_LMS), 0.0)
    lms_cubed = lms_new * lms_new * lms_new
    out_rgb = apply_matrix_rgb(lms_cubed, m1_inv)
    return np.maximum(out_rgb, 0.0).astype(np.float32)

def apply_filmic_print_tonescale(positive_rgb: np.ndarray, cfg: Film35ConfigV2, luma_weights: np.ndarray=REC709_LUMA) -> np.ndarray:
    """Calibrated Michaelis-Menten print tonescale with hybrid highlight desaturation.

    Maps:
        x = 0.0        -> 0.0
        x = 0.18       -> 0.1800 linear (exact 0.4090 Rec.709 code)
        x = pos_white  -> 1.0000 linear (exact 1.0000 Rec.709 code)
    Blends per-channel evaluation (which naturally desaturates highlights toward
    paper white like color print stock) with luminance-ratio scaling (which
    prevents per-channel hue skews such as bright orange -> yellow).
    """
    _, _, pos_white = positive_Calibration_anchors(cfg)
    s0, s1, p = solve_filmic_tonescale(cfg.reference_gray, cfg.reference_gray, pos_white, cfg.print_contrast)
    x = np.maximum(np.asarray(positive_rgb, dtype=np.float32), 0.0)
    s0_f = np.float32(s0)
    s1_f = np.float32(s1)
    p_f = np.float32(p)
    per_ch = s1_f * np.power(x / (x + s0_f), p_f)
    y_in = np.einsum('...j,j->...', x, luma_weights, optimize=True).astype(np.float32)
    y_out = s1_f * np.power(y_in / (y_in + s0_f), p_f)
    ratio = np.divide(y_out, y_in, out=np.zeros_like(y_out), where=y_in > 1e-08)
    luma_scaled = x * ratio[..., None]
    alpha = np.float32(np.clip(cfg.highlight_desat_blend, 0.0, 1.0))
    blended = alpha * per_ch + (np.float32(1.0) - alpha) * luma_scaled
    return np.maximum(blended, 0.0).astype(np.float32)

def film_process_frame_v2(input_rgb: np.ndarray, cfg: Film35ConfigV2, rng: np.random.Generator, dlogm_transform: Optional[ApproxDLogMTransform]=None) -> np.ndarray:
    """Process one frame into an EKTAR 100-inspired Rec.709 SDR frame (v2)."""
    if cfg.sdr_input_mode == 'scene':
        if dlogm_transform is None:
            raise ValueError('scene SDR input mode requires an ApproxDLogMTransform')
        scene = dlogm_to_scene_linear(input_rgb, dlogm_transform, target_space='rec709')
        cfg.scene_white_linear = float(dlogm_transform.peak_scene_linear)
    else:
        scene = rec709_inverse_oetf(input_rgb)
        cfg.scene_white_linear = 0.98415
    scene = scene * np.float32(2.0 ** cfg.exposure_stops)
    scene = apply_film_psf(scene, cfg)
    scene = apply_halation(scene, cfg)
    density, _ = film_density_from_scene(scene, cfg)
    density = apply_adjacency(density, cfg)
    if cfg.grain_strength > 0.0:
        density = density + generate_correlated_grain(density, cfg, rng)
    if cfg.scanner_sigma_px > 0.05:
        density = gaussian_blur_rgb_same_sigma(density, cfg.scanner_sigma_px)
    positive = density_to_positive_scene(density, cfg, REC709_LUMA)
    positive = positive * np.float32(2.0 ** cfg.display_exposure_stops)
    positive = apply_matrix_rgb(positive, cfg.scan_render_matrix)
    positive = compress_negative_rgb_to_gamut(positive, REC709_LUMA)
    display_linear = apply_filmic_print_tonescale(positive, cfg, REC709_LUMA)
    display_linear = apply_oklch_ektar_grade(display_linear, cfg, color_space='rec709')
    display_linear = compress_rgb_to_unit_gamut(display_linear, REC709_LUMA, soft_knee_tau=cfg.gamut_soft_knee_tau)
    return np.clip(rec709_oetf(display_linear), 0.0, 1.0).astype(np.float32)

def hdr_luminance_shoulder_v2(positive_rec2020: np.ndarray, cfg: Film35ConfigV2, luma_weights: np.ndarray=REC2020_LUMA) -> np.ndarray:
    """Calibrated HDR tonescale: preserves 0.18 gray & diffuse region, rolls into HLG peak."""
    rgb = np.maximum(np.asarray(positive_rec2020, dtype=np.float32), 0.0)
    y = np.einsum('...j,j->...', rgb, luma_weights, optimize=True).astype(np.float32)
    span = np.float32(HLG_MAX_RELATIVE_TO_DIFFUSE - 1.0)
    rolled = np.where(y <= 1.0, y, 1.0 + span * (1.0 - np.exp(-(y - 1.0) / span))).astype(np.float32)
    scale = np.divide(rolled, y, out=np.zeros_like(rolled), where=y > 1e-12)
    luma_scaled = rgb * scale[..., None]
    per_ch = np.where(rgb <= 1.0, rgb, 1.0 + span * (1.0 - np.exp(-(rgb - 1.0) / span))).astype(np.float32)
    alpha = np.float32(0.45 * np.clip(cfg.highlight_desat_blend, 0.0, 1.0))
    return (alpha * per_ch + (np.float32(1.0) - alpha) * luma_scaled).astype(np.float32)

def render_rec2020_hlg_v2(positive_rec2020: np.ndarray, cfg: Film35ConfigV2) -> np.ndarray:
    """Map a positive Rec.2020 scan (diffuse white=1) to Rec.2100 HLG signal RGB."""
    shouldered = hdr_luminance_shoulder_v2(positive_rec2020, cfg, REC2020_LUMA)
    shouldered = apply_oklch_ektar_grade(shouldered, cfg, color_space='rec2020')
    bounded = smooth_compress_rgb_to_bounded_gamut(shouldered, float(HLG_MAX_RELATIVE_TO_DIFFUSE), REC2020_LUMA, soft_knee_tau=cfg.gamut_soft_knee_tau)
    hlg_scene = bounded * HLG_DIFFUSE_SCENE
    return np.clip(hlg_oetf(hlg_scene), 0.0, 1.0).astype(np.float32)

def configure_hdr_film_space(cfg: Film35ConfigV2) -> None:
    """Express Rec.709 creative matrices and halation vectors in Rec.2020 RGB."""
    cfg.scan_render_matrix = (REC709_TO_REC2020 @ cfg.scan_render_matrix @ REC2020_TO_REC709).astype(np.float32)
    cfg.scan_render_matrix[:, 2] = 1.0 - (cfg.scan_render_matrix[:, 0] + cfg.scan_render_matrix[:, 1])
    cfg.dir_coupling_matrix = (REC709_TO_REC2020 @ cfg.dir_coupling_matrix @ REC2020_TO_REC709).astype(np.float32)
    cfg.dir_coupling_matrix[:, 2] = -(cfg.dir_coupling_matrix[:, 0] + cfg.dir_coupling_matrix[:, 1])
    cfg.halation_base_coeff = apply_matrix_rgb(cfg.halation_base_coeff.reshape(1, 1, 3), REC709_TO_REC2020).reshape(3)

def film_process_frame_hlg_v2(dlogm_rgb: np.ndarray, cfg: Film35ConfigV2, rng: np.random.Generator, transform: ApproxDLogMTransform) -> np.ndarray:
    """Process Action 6 D-Log M into an EKTAR-inspired Rec.2100 HLG frame (v2)."""
    cfg.scene_white_linear = float(transform.peak_scene_linear)
    scene = dlogm_to_scene_linear(dlogm_rgb, transform, target_space='rec2020')
    scene = scene * np.float32(2.0 ** cfg.exposure_stops)
    scene = apply_film_psf(scene, cfg)
    scene = apply_halation(scene, cfg)
    density, _ = film_density_from_scene(scene, cfg)
    density = apply_adjacency(density, cfg)
    if cfg.grain_strength > 0.0:
        density = density + generate_correlated_grain(density, cfg, rng)
    if cfg.scanner_sigma_px > 0.05:
        density = gaussian_blur_rgb_same_sigma(density, cfg.scanner_sigma_px)
    positive = density_to_positive_scene(density, cfg, REC2020_LUMA)
    positive = positive * np.float32(2.0 ** cfg.display_exposure_stops)
    positive = apply_matrix_rgb(positive, cfg.scan_render_matrix)
    positive = compress_negative_rgb_to_gamut(positive, REC2020_LUMA)
    return render_rec2020_hlg_v2(positive, cfg)
