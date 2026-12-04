"""Load and unmix user-provided hyperspectral cubes without ground-truth labels."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat


MAX_CUBE_VALUES = 8_000_000
_MAT_NUMERIC_CLASSES = {
    "double",
    "single",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
}


def _rewind(source):
    if hasattr(source, "seek"):
        source.seek(0)


def list_mat_cube_variables(source):
    """Return numeric 3D variable names in a MATLAB v5/v7.2 file."""
    _rewind(source)
    try:
        variables = whosmat(source)
    except NotImplementedError as error:
        raise ValueError(
            "MATLAB v7.3 files are not supported here; convert the cube to "
            "MATLAB v7 or NumPy .npy format."
        ) from error
    finally:
        _rewind(source)

    return [
        name
        for name, shape, matlab_class in variables
        if len(shape) == 3 and matlab_class in _MAT_NUMERIC_CLASSES
    ]


def load_custom_cube(source, file_name, variable_name=None, band_axis=2, normalize=True):
    """Load a 3D .mat or .npy cube and return float32 data as (height, width, bands)."""
    suffix = Path(file_name).suffix.lower()
    _rewind(source)

    if suffix == ".mat":
        if not variable_name:
            raise ValueError("Select the 3D numeric cube variable from the MAT file.")
        values = loadmat(source, variable_names=[variable_name]).get(variable_name)
        if values is None:
            raise ValueError(f"MAT variable {variable_name!r} was not found.")
    elif suffix == ".npy":
        if variable_name:
            raise ValueError("A variable name is not used for NumPy .npy files.")
        values = np.load(source, allow_pickle=False)
    else:
        raise ValueError("Upload a MATLAB .mat or NumPy .npy hyperspectral cube.")

    values = np.asarray(values)
    if values.ndim != 3 or not np.issubdtype(values.dtype, np.number):
        raise ValueError("The selected variable must be a numeric 3D hyperspectral cube.")
    if np.iscomplexobj(values):
        raise ValueError("Complex-valued cubes are not supported.")
    if values.size > MAX_CUBE_VALUES:
        raise ValueError(
            f"The cube has {values.size:,} values; the app limit is "
            f"{MAX_CUBE_VALUES:,} values to protect available memory."
        )
    if band_axis not in (0, 1, 2):
        raise ValueError("Band axis must be 0, 1, or 2.")

    cube = np.moveaxis(values, band_axis, -1).astype(np.float32, copy=True)
    if min(cube.shape) < 2:
        raise ValueError("The cube must have at least two rows, columns, and bands.")
    if not np.isfinite(cube).all():
        raise ValueError("The cube contains NaN or infinite values.")
    if np.min(cube) < -1e-7:
        raise ValueError(
            "The cube contains negative values. Calibrate or offset it to "
            "non-negative reflectance/radiance before uploading."
        )

    np.maximum(cube, 0, out=cube)
    maximum = float(cube.max())
    if maximum <= 0:
        raise ValueError("The cube must contain at least one positive value.")
    if normalize:
        cube /= maximum
    np.maximum(cube, 1e-6, out=cube)
    return np.ascontiguousarray(cube)


def run_custom_unmixing(
    cube,
    n_endmembers,
    theta=0.02,
    beta=1e-2,
    lam=3.0,
    max_iter=150,
    seed=42,
):
    """Run the project's VCA, FCLS, and EISNMF on one unlabeled HxWxB cube."""
    from src.research_pipeline import eisnmf, fcls, vca

    cube = np.asarray(cube, dtype=np.float32)
    if cube.ndim != 3 or min(cube.shape) < 2:
        raise ValueError("Expected a 3D cube with at least two rows, columns, and bands.")
    if not np.isfinite(cube).all() or np.min(cube) < 0:
        raise ValueError("Expected a finite, non-negative (height, width, bands) cube.")
    if cube.size > MAX_CUBE_VALUES:
        raise ValueError(
            f"The cube has {cube.size:,} values; the processing limit is "
            f"{MAX_CUBE_VALUES:,} values."
        )
    height, width, bands = cube.shape
    if n_endmembers < 2 or n_endmembers > min(bands, height * width):
        raise ValueError(
            "Endmember count must be at least 2 and no greater than the "
            "number of bands or pixels."
        )
    if max_iter < 1:
        raise ValueError("EISNMF iterations must be at least 1.")

    Y = np.stack(
        [cube[:, :, band].reshape(-1, order="F") for band in range(bands)],
        axis=0,
    )
    A0 = vca(Y, n_endmembers, seed=seed)
    S0 = fcls(Y, A0)
    endmembers, abundances, info = eisnmf(
        Y,
        n_endmembers,
        (height, width),
        theta=theta,
        beta=beta,
        lam=lam,
        max_iter=max_iter,
        A0=A0,
        S0=S0,
        seed=seed,
        cem_mode="inverse",
        order="F",
    )

    reconstructed = endmembers @ info["M"] @ abundances
    residual = Y - reconstructed
    abundance_cube = np.stack(
        [
            abundances[index].reshape(height, width, order="F")
            for index in range(n_endmembers)
        ],
        axis=-1,
    )
    reconstructed_cube = np.stack(
        [
            reconstructed[band].reshape(height, width, order="F")
            for band in range(bands)
        ],
        axis=-1,
    )
    pixel_error = np.linalg.norm(residual, axis=0) / (
        np.linalg.norm(Y, axis=0) + 1e-12
    )

    return {
        "vca_endmembers": A0.astype(np.float32),
        "endmembers": endmembers.astype(np.float32),
        "abundance_cube": abundance_cube.astype(np.float32),
        "reconstructed_cube": reconstructed_cube.astype(np.float32),
        "error_map": pixel_error.reshape(height, width, order="F").astype(np.float32),
        "relative_reconstruction_error": float(
            np.linalg.norm(residual) / (np.linalg.norm(Y) + 1e-12)
        ),
        "iterations": int(info["iters"]),
        "runtime_seconds": float(info["time"]),
    }
