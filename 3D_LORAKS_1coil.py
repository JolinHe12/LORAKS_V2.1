"""Classic single-coil 3D LORAKS reconstruction.

This standalone file contains only the calibrationless 3D LORAKS method from
``LORAKS.py``. It supports single-coil 3D k-space data with either a matching
3D sampling mask or a leading singleton coil dimension:

    k_data.shape == k_mask.shape == (N1, N2, N3)
    k_data.shape == (1, N1, N2, N3), k_mask.shape == (N1, N2, N3)

Only the 3D C-matrix formulation is implemented. S/W matrices, VCC, and 3D
FFT-accelerated variants are not included.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple
import warnings

import numpy as np


Array = np.ndarray

__all__ = ["p_loraks", "P_LORAKS"]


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
    density_comp: Optional[Array] = None,
) -> Array:
    """Calibrationless single-coil 3D LORAKS reconstruction.

    Parameters
    ----------
    k_data:
        Zero-filled measured 3D k-space data, shape ``(N1, N2, N3)`` or
        ``(1, N1, N2, N3)`` for a single-coil array with an explicit coil axis.
    k_mask:
        Sampling mask with shape ``(N1, N2, N3)``. Float masks are accepted and
        interpreted as sampled where ``k_mask != 0``.
    rank:
        Signal subspace rank for the local 3D C-matrix.
    R:
        Scalar radius for a spherical neighborhood, or ``(R1, R2, R3)`` for an
        ellipsoidal neighborhood.
    loraks_type:
        Only ``"C"`` is supported. ``None`` also selects ``"C"``.
    lambda_param:
        If zero, enforce exact data consistency. If positive, solve the
        regularized formulation.
    alg:
        ``1`` uses the additive update. ``2`` uses the multiplicative PCG
        update. ``3`` and ``4`` are accepted for MATLAB API compatibility and
        treated as ``2``.
    tol:
        Relative outer-iteration convergence tolerance.
    max_iter:
        Maximum number of outer iterations. Defaults to 1000 for ``alg=1`` and
        50 otherwise.
    vcc:
        Virtual conjugate coils are not supported for this single-coil 3D path.
    density_comp:
        Optional density-compensation weights on the same 3D Cartesian grid as
        ``k_data`` and ``k_mask``. These weights are used only in the
        regularized data-consistency term (``lambda_param > 0``). With exact
        data consistency (``lambda_param == 0``), sampled values are fixed and
        density compensation should be applied before gridding if the source
        data are non-Cartesian.

    Returns
    -------
    np.ndarray
        Reconstructed k-space data with the same shape as the input ``k_data``.
    """

    if alg is None:
        alg = 2
    if max_iter is None:
        max_iter = 1000 if alg == 1 else 50

    k_data, k_mask, output_shape = _validate_3d_inputs(k_data, k_mask)
    density_weights = _validate_density_comp_3d(density_comp, k_mask)
    _validate_3d_options(loraks_type, vcc)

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
    data_weights = density_weights.reshape(-1)
    weighted_data = data_weights * data
    mm = ph_m(p_m(np.ones(n1 * n2 * n3, dtype=k_data.dtype)))
    mask_vec = k_mask.reshape(-1)

    patch_size = _loraks_offsets_3d(radius).shape[0]
    num_patches = _num_3d_patches((n1, n2, n3), radius)
    if min(patch_size, num_patches) < rank:
        raise ValueError("rank is too large for the 3D C-matrix dimensions")

    lambda_param = float(lambda_param or 0.0)
    z = data.copy()

    if lambda_param > 0:
        ah_a = data_weights.astype(mm.dtype, copy=False) + lambda_param * mm
        if alg == 1:
            ah_a_inv = _safe_inverse(ah_a)
    else:
        missing = np.flatnonzero(~mask_vec)
        if missing.size == 0:
            return data.reshape(output_shape)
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
                z = ah_a_inv * (weighted_data + lambda_param * projected)
            else:

                def matvec(x: Array) -> Array:
                    projected = _project_onto_basis(p_m(x), basis)
                    return ah_a * x - lambda_param * ph_m(projected)

                z, flag, relres, pcg_iter = _pcg(
                    matvec,
                    weighted_data,
                    tol=1e-6,
                    max_iter=50,
                )
                _warn_if_pcg_failed(flag, relres, pcg_iter)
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
                _warn_if_pcg_failed(flag, relres, pcg_iter)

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

    return z.reshape(output_shape)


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
    density_comp: Optional[Array] = None,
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
        density_comp=density_comp,
    )


def _validate_3d_inputs(k_data: Array, k_mask: Array) -> Tuple[Array, Array, Tuple[int, ...]]:
    k_data = np.asarray(k_data)
    k_mask = np.asarray(k_mask)

    output_shape = k_data.shape
    if k_data.ndim == 4 and k_data.shape[0] == 1:
        k_data = k_data[0]
    elif k_data.ndim != 3:
        raise ValueError(
            "k_data must have shape (N1, N2, N3) or (1, N1, N2, N3) "
            "for single-coil 3D k-space"
        )

    if k_mask.ndim == 4 and k_mask.shape[0] == 1:
        k_mask = k_mask[0]
    if k_mask.shape != k_data.shape:
        raise ValueError(
            "k_mask must have shape (N1, N2, N3), matching the 3D k-space "
            f"shape after removing any singleton coil axis; got {k_mask.shape} "
            f"for k-space shape {k_data.shape}"
        )

    k_mask = k_mask != 0
    if not np.iscomplexobj(k_data):
        k_data = k_data.astype(np.complex128)

    return k_data, k_mask, output_shape


def _validate_density_comp_3d(density_comp: Optional[Array], k_mask: Array) -> Array:
    if density_comp is None:
        return k_mask.astype(np.float64, copy=False)

    density_comp = np.asarray(density_comp, dtype=np.float64)
    if density_comp.ndim == 4 and density_comp.shape[0] == 1:
        density_comp = density_comp[0]
    if density_comp.shape != k_mask.shape:
        raise ValueError(
            "density_comp must have shape (N1, N2, N3), matching the 3D "
            f"sampling mask; got {density_comp.shape} for mask shape {k_mask.shape}"
        )
    if not np.all(np.isfinite(density_comp)):
        raise ValueError("density_comp must contain only finite values")
    if np.any(density_comp < 0):
        raise ValueError("density_comp must be non-negative")
    if np.any(k_mask) and np.any(density_comp[k_mask] <= 0):
        raise ValueError("density_comp must be positive at sampled k-space locations")

    weights = np.zeros(k_mask.shape, dtype=np.float64)
    weights[k_mask] = density_comp[k_mask]
    return weights


def _validate_3d_options(loraks_type: Optional[str], vcc: bool) -> None:
    if vcc:
        raise ValueError("VCC is not supported for single-coil 3D LORAKS")
    if loraks_type is not None and str(loraks_type).upper() != "C":
        raise ValueError("3D LORAKS currently supports only LORAKS_type='C'")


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


def _warn_if_pcg_failed(flag: int, relres: float, iteration: int) -> None:
    if flag != 0:
        warnings.warn(
            f"3D LORAKS PCG stopped with flag={flag}, "
            f"relres={relres:g}, iter={iteration}.",
            RuntimeWarning,
            stacklevel=2,
        )
