"""Single-coil 3D LORAKS reconstruction utilities.

This module is a Python translation of the 3D C-matrix paths added to the
MATLAB LORAKS code in this repository. It supports single-coil 3D k-space data
with matching 3D sampling masks:

    k_data.shape == k_mask.shape == (N1, N2, N3)

Only the 3D C-matrix formulation is implemented here. The original 2D
multi-channel S/C/W LORAKS variants remain in the MATLAB files.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple
import warnings

import numpy as np


Array = np.ndarray

__all__ = [
    "p_loraks",
    "ac_loraks",
    "P_LORAKS",
    "AC_LORAKS",
]


def p_loraks(
    k_data: Array,
    k_mask: Array,
    rank: int,
    R: int | Sequence[int] = 3,
    loraks_type: Optional[str] = "C",
    lambda_param: float = 0.0,
    alg: Optional[int] = None,
    tol: float = 1e-3,
    max_iter: Optional[int] = None,
    vcc: bool = False,
) -> Array:
    """Calibrationless single-coil 3D LORAKS reconstruction.

    Parameters
    ----------
    k_data:
        Zero-filled measured 3D k-space data, shape ``(N1, N2, N3)``.
    k_mask:
        Binary sampling mask with the same shape as ``k_data``.
    rank:
        Signal subspace rank for the local 3D C-matrix.
    R:
        Scalar radius for a spherical neighborhood, or ``(R1, R2, R3)`` for an
        ellipsoidal neighborhood.
    loraks_type:
        Only ``"C"`` is supported for this 3D implementation. ``None`` also
        selects ``"C"``.
    lambda_param:
        If zero, enforce exact data consistency. If positive, solve the
        regularized formulation.
    alg:
        ``1`` uses the additive update. ``2`` uses the multiplicative PCG
        update. ``3`` and ``4`` are accepted for MATLAB API compatibility and
        treated as ``2`` because the 3D FFT-accelerated variants are not
        implemented.
    tol:
        Relative outer-iteration convergence tolerance.
    max_iter:
        Maximum number of outer iterations. Defaults to 1000 for ``alg=1`` and
        50 otherwise.
    vcc:
        Virtual conjugate coils are not supported for this single-coil 3D path.

    Returns
    -------
    np.ndarray
        Reconstructed 3D k-space data with the same shape as ``k_data``.
    """

    if alg is None:
        alg = 2
    if max_iter is None:
        max_iter = 1000 if alg == 1 else 50

    k_data, k_mask = _validate_3d_inputs(k_data, k_mask)
    _validate_3d_options(loraks_type, vcc, "LORAKS")

    if alg in (3, 4):
        warnings.warn(
            f"3D LORAKS uses the direct 3D C-matrix solver; alg={alg} "
            "is treated as alg=2.",
            RuntimeWarning,
            stacklevel=2,
        )
        alg = 2
    if alg not in (1, 2):
        raise ValueError("alg must be 1 or 2 for 3D LORAKS")

    radius = _validate_radius_3d(R)
    n1, n2, n3 = k_data.shape
    _validate_radius_against_shape(radius, k_data.shape)

    p_m = lambda x: _loraks_operator_3d_c(x, (n1, n2, n3), radius, adjoint=False)
    ph_m = lambda x: _loraks_operator_3d_c(x, (n1, n2, n3), radius, adjoint=True)

    data = (k_data * k_mask).reshape(-1)
    mm = ph_m(p_m(np.ones(n1 * n2 * n3, dtype=k_data.dtype)))
    mask_vec = k_mask.reshape(-1)

    patch_size = _loraks_offsets_3d(radius).shape[0]
    num_patches = _num_3d_patches((n1, n2, n3), radius)
    if min(patch_size, num_patches) < rank:
        raise ValueError("rank is too large for the 3D C-matrix dimensions")

    lambda_param = float(lambda_param or 0.0)
    z = data.copy()

    if lambda_param > 0:
        ah_a = mask_vec.astype(mm.dtype, copy=False) + lambda_param * mm
        if alg == 1:
            ah_a_inv = _safe_inverse(ah_a)
    else:
        missing = np.flatnonzero(~mask_vec)
        if missing.size == 0:
            return data.reshape(k_data.shape)
        mm_r = mm[missing]

        def embed_missing(x: Array) -> Array:
            out = data.copy()
            out[missing] = x
            return out

    print("3D LORAKS Reconstruction (C matrix)")
    for iteration in range(1, max_iter + 1):
        z_previous = z.copy()
        local_matrix = p_m(z)
        basis = _svd_left(local_matrix, rank)

        if lambda_param > 0:
            if alg == 1:
                projected = ph_m(_project_onto_basis(local_matrix, basis))
                z = ah_a_inv * (data + lambda_param * projected)
            else:

                def matvec(x: Array) -> Array:
                    projected = _project_onto_basis(p_m(x), basis)
                    return ah_a * x - lambda_param * ph_m(projected)

                z, flag, relres, pcg_iter = _pcg(matvec, data, tol=1e-6, max_iter=50)
                _warn_if_pcg_failed("3D LORAKS", flag, relres, pcg_iter)
        else:
            if alg == 1:
                projected = ph_m(_project_onto_basis(local_matrix, basis))
                z_missing = _safe_inverse(mm_r) * projected[missing]
            else:

                def matvec_missing(x: Array) -> Array:
                    full = embed_missing(x)
                    projected = _project_onto_basis(p_m(full), basis)
                    return mm_r * x - ph_m(projected)[missing]

                projected_data = ph_m(_project_onto_basis(p_m(data), basis))
                rhs = -mm_r * data[missing] + projected_data[missing]
                z_missing, flag, relres, pcg_iter = _pcg(
                    matvec_missing,
                    rhs,
                    tol=1e-6,
                    max_iter=50,
                )
                _warn_if_pcg_failed("3D LORAKS", flag, relres, pcg_iter)

            z = embed_missing(z_missing)

        denom = np.linalg.norm(z)
        if denom == 0:
            denom = 1.0
        relative_change = np.linalg.norm(z_previous - z) / denom
        if relative_change < tol:
            print("Convergence tolerance met: change in solution is small")
            break

        print(
            f"iter {iteration}, relative change in solution: "
            f"{relative_change:g}"
        )
        if iteration == max_iter:
            print("Maximum number of iterations reached")

    return z.reshape(k_data.shape)


def ac_loraks(
    k_data: Array,
    k_mask: Array,
    rank: int,
    R: int | Sequence[int] = 3,
    loraks_type: Optional[str] = "C",
    lambda_param: float = 0.0,
    alg: Optional[int] = None,
    tol: float = 1e-3,
    max_iter: int = 50,
    vcc: bool = False,
) -> Array:
    """ACS-calibrated single-coil 3D AC-LORAKS reconstruction.

    The sampling mask must contain at least one fully sampled local 3D
    neighborhood so that the C-matrix subspace can be calibrated.
    """

    if alg is None:
        alg = 2

    k_data, k_mask = _validate_3d_inputs(k_data, k_mask)
    _validate_3d_options(loraks_type, vcc, "AC-LORAKS")

    if alg != 2:
        warnings.warn(
            f"3D AC-LORAKS uses the direct 3D C-matrix solver; alg={alg} "
            "is ignored.",
            RuntimeWarning,
            stacklevel=2,
        )

    radius = _validate_radius_3d(R)
    n1, n2, n3 = k_data.shape
    _validate_radius_against_shape(radius, k_data.shape)

    p_m = lambda x: _loraks_operator_3d_c(x, (n1, n2, n3), radius, adjoint=False)
    ph_m = lambda x: _loraks_operator_3d_c(x, (n1, n2, n3), radius, adjoint=True)

    data_volume = k_data * k_mask
    data = data_volume.reshape(-1)
    mm = ph_m(p_m(np.ones(n1 * n2 * n3, dtype=k_data.dtype)))
    mask_vec = k_mask.reshape(-1)

    calibration_matrix = _search_acs_3d(data_volume, k_mask, p_m)
    if calibration_matrix.size == 0:
        raise ValueError("3D autocalibration region is not detected")
    if calibration_matrix.shape[1] < rank:
        raise ValueError(
            "3D autocalibration region is not big enough for the chosen rank"
        )

    basis = _svd_left(calibration_matrix, rank)
    lambda_param = float(lambda_param or 0.0)

    if lambda_param > 0:
        ah_a = mask_vec.astype(mm.dtype, copy=False) + lambda_param * mm

        def matvec(x: Array) -> Array:
            projected = _project_onto_basis(p_m(x), basis)
            return ah_a * x - lambda_param * ph_m(projected)

        rhs = data
    else:
        missing = np.flatnonzero(~mask_vec)
        if missing.size == 0:
            return data.reshape(k_data.shape)
        mm_r = mm[missing]

        def embed_missing(x: Array) -> Array:
            out = data.copy()
            out[missing] = x
            return out

        def matvec(x: Array) -> Array:
            full = embed_missing(x)
            projected = _project_onto_basis(p_m(full), basis)
            return mm_r * x - ph_m(projected)[missing]

        projected_data = ph_m(_project_onto_basis(p_m(data), basis))
        rhs = -mm_r * data[missing] + projected_data[missing]

    print("3D AC-LORAKS Reconstruction (C matrix)")
    solution, flag, relres, pcg_iter = _pcg(matvec, rhs, tol=tol, max_iter=max_iter)
    _warn_if_pcg_failed("3D AC-LORAKS", flag, relres, pcg_iter)

    if lambda_param == 0:
        solution = embed_missing(solution)

    return solution.reshape(k_data.shape)


def P_LORAKS(
    kData: Array,
    kMask: Array,
    rank: int,
    R: int | Sequence[int] = 3,
    LORAKS_type: Optional[str] = "C",
    lambda_param: float = 0.0,
    alg: Optional[int] = None,
    tol: float = 1e-3,
    max_iter: Optional[int] = None,
    VCC: bool = False,
) -> Array:
    """MATLAB-style alias for :func:`p_loraks`."""

    return p_loraks(
        kData,
        kMask,
        rank,
        R=R,
        loraks_type=LORAKS_type,
        lambda_param=lambda_param,
        alg=alg,
        tol=tol,
        max_iter=max_iter,
        vcc=VCC,
    )


def AC_LORAKS(
    kData: Array,
    kMask: Array,
    rank: int,
    R: int | Sequence[int] = 3,
    LORAKS_type: Optional[str] = "C",
    lambda_param: float = 0.0,
    alg: Optional[int] = None,
    tol: float = 1e-3,
    max_iter: int = 50,
    VCC: bool = False,
) -> Array:
    """MATLAB-style alias for :func:`ac_loraks`."""

    return ac_loraks(
        kData,
        kMask,
        rank,
        R=R,
        loraks_type=LORAKS_type,
        lambda_param=lambda_param,
        alg=alg,
        tol=tol,
        max_iter=max_iter,
        vcc=VCC,
    )


def _validate_3d_inputs(k_data: Array, k_mask: Array) -> Tuple[Array, Array]:
    k_data = np.asarray(k_data)
    k_mask = np.asarray(k_mask).astype(bool, copy=False)

    if k_data.ndim != 3:
        raise ValueError("k_data must be a single-coil 3D k-space array")
    if k_mask.shape != k_data.shape:
        raise ValueError("k_mask must have the same 3D shape as k_data")
    if not np.iscomplexobj(k_data):
        k_data = k_data.astype(np.complex128)

    return k_data, k_mask


def _validate_3d_options(
    loraks_type: Optional[str],
    vcc: bool,
    method_name: str,
) -> None:
    if vcc:
        raise ValueError(f"VCC is not supported for single-coil 3D {method_name}")
    if loraks_type is not None and str(loraks_type).upper() != "C":
        raise ValueError(f"3D {method_name} currently supports only LORAKS_type='C'")


def _validate_radius_3d(R: int | Sequence[int]) -> Tuple[int, int, int]:
    radius = np.asarray(R, dtype=int)
    if radius.ndim == 0:
        radius = np.repeat(radius, 3)
    if radius.size != 3:
        raise ValueError("R must be a scalar or a three-element radius")
    radius_tuple = tuple(int(v) for v in radius.reshape(3))
    if any(v < 1 for v in radius_tuple):
        raise ValueError("3D radius values must be positive integers")
    return radius_tuple


def _validate_radius_against_shape(
    radius: Tuple[int, int, int],
    shape: Tuple[int, int, int],
) -> None:
    if any(n <= 2 * r for n, r in zip(shape, radius)):
        raise ValueError("R is too large for the 3D k-space dimensions")


def _even(value: int) -> int:
    return int(value % 2 == 0)


def _center_ranges(
    shape: Tuple[int, int, int],
    radius: Tuple[int, int, int],
) -> Tuple[range, range, range]:
    return tuple(
        range(r + _even(n), n - r)
        for n, r in zip(shape, radius)
    )  # type: ignore[return-value]


def _num_3d_patches(
    shape: Tuple[int, int, int],
    radius: Tuple[int, int, int],
) -> int:
    ranges = _center_ranges(shape, radius)
    return int(np.prod([len(values) for values in ranges]))


def _loraks_offsets_3d(radius: Tuple[int, int, int]) -> Array:
    grids = np.meshgrid(
        np.arange(-radius[0], radius[0] + 1),
        np.arange(-radius[1], radius[1] + 1),
        np.arange(-radius[2], radius[2] + 1),
        indexing="ij",
    )

    if radius[0] == radius[1] == radius[2]:
        keep = grids[0] ** 2 + grids[1] ** 2 + grids[2] ** 2 <= radius[0] ** 2
    else:
        keep = sum((grid / rad) ** 2 for grid, rad in zip(grids, radius)) <= 1

    return np.stack([grid[keep] for grid in grids], axis=1).astype(int, copy=False)


def _loraks_operator_3d_c(
    x: Array,
    shape: Tuple[int, int, int],
    radius: Tuple[int, int, int],
    adjoint: bool,
) -> Array:
    offsets = _loraks_offsets_3d(radius)
    patch_size = offsets.shape[0]
    i_range, j_range, k_range = _center_ranges(shape, radius)
    n_patches = len(i_range) * len(j_range) * len(k_range)

    if not adjoint:
        volume = np.asarray(x).reshape(shape)
        result = np.zeros((patch_size, n_patches), dtype=volume.dtype)
        column = 0
        for k in k_range:
            for j in j_range:
                for i in i_range:
                    indices = (
                        i + offsets[:, 0],
                        j + offsets[:, 1],
                        k + offsets[:, 2],
                    )
                    result[:, column] = volume[indices]
                    column += 1
        return result

    matrix = np.asarray(x).reshape(patch_size, n_patches)
    result = np.zeros(shape, dtype=matrix.dtype)
    column = 0
    for k in k_range:
        for j in j_range:
            for i in i_range:
                indices = (
                    i + offsets[:, 0],
                    j + offsets[:, 1],
                    k + offsets[:, 2],
                )
                np.add.at(result, indices, matrix[:, column])
                column += 1
    return result.reshape(-1)


def _search_acs_3d(data: Array, mask: Array, p_m: Callable[[Array], Array]) -> Array:
    sampled_neighborhoods = p_m(mask)
    complete_columns = np.sum(sampled_neighborhoods, axis=0) == sampled_neighborhoods.shape[0]
    if not np.any(complete_columns):
        return np.empty((sampled_neighborhoods.shape[0], 0), dtype=data.dtype)
    return p_m(data)[:, complete_columns]


def _svd_left(matrix: Array, rank: int) -> Array:
    if rank < 1:
        raise ValueError("rank must be positive")
    if min(matrix.shape) < rank:
        raise ValueError("rank is too large for the matrix dimensions")
    u, _, _ = np.linalg.svd(matrix, full_matrices=False)
    return u[:, :rank]


def _project_onto_basis(matrix: Array, basis: Array) -> Array:
    return basis @ (basis.conj().T @ matrix)


def _safe_inverse(values: Array) -> Array:
    out = np.zeros_like(values, dtype=np.result_type(values, np.float64))
    nonzero = values != 0
    out[nonzero] = 1.0 / values[nonzero]
    return out


def _pcg(
    matvec: Callable[[Array], Array],
    b: Array,
    tol: float = 1e-6,
    max_iter: int = 50,
    x0: Optional[Array] = None,
) -> Tuple[Array, int, float, int]:
    """Small preconditioner-free conjugate-gradient solver."""

    b = np.asarray(b)
    x = np.zeros_like(b) if x0 is None else np.asarray(x0).copy()
    b_norm = np.linalg.norm(b)
    if b_norm == 0:
        return x, 0, 0.0, 0

    r = b - matvec(x)
    p = r.copy()
    rs_old = np.vdot(r, r)
    relres = float(np.sqrt(max(rs_old.real, 0.0)) / b_norm)
    if relres <= tol:
        return x, 0, relres, 0

    for iteration in range(1, max_iter + 1):
        ap = matvec(p)
        denom = np.vdot(p, ap)
        if denom == 0:
            return x, 4, relres, iteration
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = np.vdot(r, r)
        relres = float(np.sqrt(max(rs_new.real, 0.0)) / b_norm)
        if relres <= tol:
            return x, 0, relres, iteration
        beta = rs_new / rs_old
        p = r + beta * p
        rs_old = rs_new

    return x, 1, relres, max_iter


def _warn_if_pcg_failed(method_name: str, flag: int, relres: float, iteration: int) -> None:
    if flag != 0:
        warnings.warn(
            f"{method_name} PCG stopped with flag={flag}, "
            f"relres={relres:g}, iter={iteration}.",
            RuntimeWarning,
            stacklevel=2,
        )
