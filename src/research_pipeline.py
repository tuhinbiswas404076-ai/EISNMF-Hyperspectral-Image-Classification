"""Original VCA/FCLS/EISNMF and CNN research pipeline, extracted from the notebook."""

import os
import time
import glob
import importlib.util
import zipfile
import shutil
import warnings

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import scipy.io as sio
from scipy.ndimage import convolve
from scipy.optimize import linear_sum_assignment

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, recall_score, cohen_kappa_score)

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

warnings.filterwarnings('ignore')

plt.rcParams['figure.dpi'] = 70

# Dataset settings-
RUNS = [('Jasper', None), ('Samson', None), ('Urban', 4)]

ZIP_PATH = os.environ.get("HYPERSPECTRAL_ZIP_PATH")
DATA_ROOT = os.environ.get("HYPERSPECTRAL_DATA_ROOT")

# EISNMF settings
EIS_CFG = {
    'Jasper': {'theta': 0.02, 'lam': 3.0, 'iters': 300},
    'Samson': {'theta': 0.02, 'lam': 1.0, 'iters': 300},
    'Urban':  {'theta': 0.02, 'lam': 3.0, 'iters': 150}
}

BETA = 1e-2
# CNN settings
PATCH = 9
BLOCK = 10

MAX_TRAIN_PER_CLASS = 700
MAX_VAL_PER_CLASS = 250
MAX_TEST_PER_CLASS = None

EPOCHS = 100
BATCH = 64
SEED = 42

# Initialize endmembers using VCA-
def vca(Y, p, seed=0):
    rng = np.random.default_rng(seed)
    m, n = Y.shape

    # Reduce data dimensions-
    U, _, _ = np.linalg.svd(Y @ Y.T / n)
    Ud = U[:, :p]
    Xp = Ud.T @ Y

    # Project the data-
    u = Xp.mean(axis=1, keepdims=True)
    Yp = Xp / (u.T @ Xp + 1e-12)

    E = np.zeros((p, p))
    E[p - 1, 0] = 1
    idx = np.zeros(p, dtype=int)

    # Select endmember candidates-
    for i in range(p):
        w = rng.random((p, 1))
        f = w - E @ np.linalg.pinv(E) @ w
        f /= np.linalg.norm(f) + 1e-12

        k = np.argmax(np.abs(f.T @ Yp))
        E[:, i] = Yp[:, k]
        idx[i] = k

    # Return estimated endmembers-
    return np.clip(Ud @ Xp[:, idx], 1e-6, None)

# Initialize abundances using FCLS-
def fcls(Y, A, delta=15.0, iters=300, eps=1e-12):
    m, n = Y.shape
    p = A.shape[1]

    # Add sum-to-one constraint-
    At = np.vstack([A, delta * np.ones((1, p))])
    Yt = np.vstack([Y, delta * np.ones((1, n))])

    # Initialize equal abundances-
    S = np.full((p, n), 1.0 / p)

    AtY = At.T @ Yt
    AtA = At.T @ At

    # Update abundances-
    for _ in range(iters):
        S *= AtY / (AtA @ S + eps)

    # Normalize abundances-
    return S / (S.sum(0, keepdims=True) + eps)

# Build the non-smooth matrix-
def nonsmooth_matrix(p, theta):
    return (1 - theta) * np.eye(p) + (theta / p) * np.ones((p, p))

# Calculate the CEM weight-
def cem_weight(Y, A, beta=1e-2):
    m, n = Y.shape

    # Estimate the data covariance matrix-
    R = Y @ Y.T / n

    # Solve the CEM system-
    RinvA = np.linalg.solve(R + beta * np.eye(m), A)

    Wp = RinvA / (
        np.sum(A * RinvA, 0, keepdims=True) + 1e-12
    )

    # Calculate the spectral response-
    W = np.maximum(Wp.T @ Y, 0)

    # Normalize the weights-
    return W / (W.sum(0, keepdims=True) + 1e-12)

# Filter the abundance maps to get spatial weights-
_K = np.array([
    [1 / np.sqrt(2), 1, 1 / np.sqrt(2)],
    [1, 0, 1],
    [1 / np.sqrt(2), 1, 1 / np.sqrt(2)]
])


def spatial_weight(S, H, W_, eps=1e-3, order="F"):
    p = S.shape[0]

    # Convert abundance vectors back to image form-
    cube = np.stack([
        S[i].reshape(H, W_, order=order)
        for i in range(p)
    ])

    # Calculate local spatial information-
    norm = convolve(
        np.ones((H, W_)),
        _K,
        mode="constant"
    )

    out = convolve(
        cube,
        _K[None],
        mode="constant"
    ) / norm[None]

    # convert back to matrix form-
    out = np.stack([
        out[i].reshape(-1, order=order)
        for i in range(p)
    ])

    return 1.0 / (out + eps)

# Choose the CEM weighting used by the model -
def make_cem_weight(Y, A, beta, mode):
    Wc = cem_weight(Y, A, beta)

    if mode == "inverse":
        Wc = 1.0 / (Wc + 0.05)
        Wc /= Wc.mean()

    return Wc

# Main EISNMF algorithm-
def eisnmf(
    Y, p, shape, theta=0.02, beta=1e-2, lam=1.0,delta=15.0, max_iter=500,  tol=1e-6,A0=None, S0=None, seed=0,
    verbose=False, cem_mode="paper", order="F", use_cem=True, use_spa=True, reg="l1", min_iter=30
):
    eps = 1e-12
    H, W_ = shape
    m, n = Y.shape

    t0 = time.time()

    # Initialize endmembers and abundances
    A = vca(Y, p, seed) if A0 is None else A0.copy()
    S = fcls(Y, A, delta) if S0 is None else S0.copy()

    # Create non-smooth matrix
    M = nonsmooth_matrix(p, theta)

    # Apply sum-to-one constraint
    Yt = np.vstack([
        Y,
        delta * np.ones((1, n))
    ])

    hist = []
    hfit = []
    hreg = []
    prev = None

    # Main optimization loop
    for it in range(max_iter):

        # Calculate regularization weights
        if reg == "l12":
            Wd = 0.5 / np.sqrt(S + 1e-6)

        else:
            Wd = np.ones((p, n))

            if use_cem:
                Wd *= make_cem_weight(Y, A, beta, cem_mode)

            if use_spa:
                Wd *= spatial_weight(S, H, W_, 1e-3, order)

        # Update endmembers
        MS = M @ S

        A *= (Y @ MS.T) / (A @ MS @ MS.T + eps)

        # Update abundances
        AM = np.vstack([
            A,
            delta * np.ones((1, p))
        ]) @ M

        S *= (AM.T @ Yt) / (
            AM.T @ AM @ S + lam * Wd + eps
        )

        # Keep abundances non-negative and normalized
        S = np.maximum(S, 0)
        S /= S.sum(0, keepdims=True) + eps

        # Calculate objective values
        fit = 0.5 * np.linalg.norm(Y - A @ M @ S) ** 2
        rg = lam * np.sum(Wd * S)
        obj = fit + rg

        hist.append(obj)
        hfit.append(fit)
        hreg.append(rg)

        # Check convergence
        if (
            prev is not None
            and it >= min_iter
            and abs(prev - obj) / (abs(prev) + eps) < tol
        ):
            break

        prev = obj

        if verbose and it % 100 == 0:
            print(f"iter {it:4d}  objective {obj:.5f}")

    # Return final results
    return A, S, {
        "hist": hist,
        "hist_fit": hfit,
        "hist_reg": hreg,
        "iters": it + 1,
        "time": time.time() - t0,
        "M": M
    }

### Unmixing quality metrics-

# Match estimated endmembers with the ground truth-
def match_endmembers(A_true, A_est):
    a = A_true / np.linalg.norm(A_true, axis=0)
    b = A_est / np.linalg.norm(A_est, axis=0)

    cost = np.arccos(np.clip(a.T @ b, -1, 1))

    r, c = linear_sum_assignment(cost)

    perm = np.empty(len(r), dtype=int)
    perm[r] = c

    return perm

# Calculate spectral angle for each endmember-
def sad_each(A_true, A_est, perm=None):
    if perm is None:
        perm = match_endmembers(A_true, A_est)

    Ae = A_est[:, perm]
    cos = np.sum(A_true * Ae, axis=0) / (np.linalg.norm(A_true, axis=0) * np.linalg.norm(Ae, axis=0))

    return np.arccos(np.clip(cos, -1, 1))

# Average SAD-
def sad(A_true, A_est):
    return float(np.mean(sad_each(A_true, A_est)))

# Calculate abundance RMSE-
def rmse(S_true, S_est, A_true, A_est):
    perm = match_endmembers(A_true, A_est)

    return float(np.sqrt(np.mean((S_true - S_est[perm]) ** 2)))


# Percentage of pixels with the correct dominant material-
def dominant_accuracy(A_gt, S_est, M_gt, A_est):
    perm = match_endmembers(M_gt, A_est)

    return 100.0 * np.mean(np.argmax(A_gt, 0) == np.argmax(S_est[perm], 0))

# Calculate spectral information divergence-
def sid(A_true, A_est):
    perm = match_endmembers(A_true, A_est)
    values = []

    for i in range(A_true.shape[1]):
        a = A_true[:, i] / A_true[:, i].sum()
        b = A_est[:, perm[i]] / A_est[:, perm[i]].sum()

        a = np.clip(a, 1e-12, None)
        b = np.clip(b, 1e-12, None)

        value = (np.sum(a * np.log(a / b)) + np.sum(b * np.log(b / a)))
        values.append(value)
    return float(np.mean(values))

# Calculate relative reconstruction error-
def recon_error(Y, A, M, S):
    return float(np.linalg.norm(Y - A @ M @ S) / np.linalg.norm(Y))

## 3. Dataset-

# find the dataset folder or zip file
def find_datasets(zip_path=None, data_root=None,extract_to="data_unmixing"):

    # An explicitly supplied archive (including a Streamlit upload) takes precedence.
    explicit_zip = zip_path if zip_path and os.path.isfile(zip_path) else None
    folders = [] if explicit_zip else ([data_root] if data_root else [])

    if not explicit_zip:
        folders += [ ".", "data_unmixing-main", "data_unmixing", "/mnt/user-data/uploads"]

    for folder in folders:
        if folder and os.path.isdir(folder):
            if os.path.basename(os.path.normpath(folder)).lower() == "datasets" and os.path.isdir(os.path.join(folder, "Jasper")):
                return os.path.abspath(folder) + os.sep

            found = glob.glob(os.path.join(folder, "**", "Datasets", "Jasper"), recursive=True)

            if found:
                return os.path.dirname(found[0]) + os.sep

    # check zip files
    zips = [explicit_zip] if explicit_zip else []

    zips += glob.glob("data_unmixing*.zip")
    zips += glob.glob( os.path.join(os.path.expanduser("~"), "Downloads", "data_unmixing*.zip"))

    zips += glob.glob("/mnt/user-data/uploads/data_unmixing*.zip")

    for zip_file in zips:
        if zip_file and os.path.isfile(zip_file):
            found = glob.glob(
                os.path.join(extract_to, "**", "Datasets", "Jasper"),
                recursive=True
            )
            if not found:
                os.makedirs(extract_to, exist_ok=True)
                with zipfile.ZipFile(zip_file) as zf:
                    zf.extractall(extract_to)
                found = glob.glob(
                    os.path.join(extract_to, "**", "Datasets", "Jasper"),
                    recursive=True
                )

            if found:
                return os.path.dirname(found[0]) + os.sep

    raise FileNotFoundError(
        "Benchmark dataset files were not found. The selected dataset must "
        "contain the original .mat files under a Datasets/<dataset> folder. "
        "Upload the original benchmark ZIP, choose its extracted data root, "
        "or set HYPERSPECTRAL_DATA_ROOT/HYPERSPECTRAL_ZIP_PATH for a local run."
    )

# Get clean material names from the ground truth-
def _names(cood):
    return [(x[0]).split("-", 1)[-1] .lstrip("# 0123456789") .strip() or str(x[0])
        for x in cood.ravel()
    ]

# Load Jasper, Samson or Urban dataset-
def load_dataset(R, name, nend=None):

    if name == "Jasper":
        data = sio.loadmat(R + "Jasper/jasperRidge2_R198.mat")
        gt = sio.loadmat(R + "Jasper/Jasper_GT.mat")

        Y = data["Y"].astype(float)
        Y /= float(data["maxValue"][0, 0])

        H = int(data["nRow"][0, 0])
        W = int(data["nCol"][0, 0])

    elif name == "Samson":
        data = sio.loadmat(R + "Samson/Samson.mat")
        gt = sio.loadmat(R + "Samson/Samson_GT.mat")

        Y = data["V"].astype(float)
        H = int(data["nRow"][0, 0])
        W = int(data["nCol"][0, 0])

    elif name == "Urban":
        nend = nend or 4

        data = sio.loadmat(R + "Urban/Urban.mat")
        gt = sio.loadmat(R + f"Urban/end{nend}_groundTruth.mat")

        Y = data["A"].astype(float).T
        Y /= 1000.0

        H = W = int(round(np.sqrt(Y.shape[1])))

    else:
        raise ValueError(f"Unknown dataset: {name}")

    return {
        "Y": np.clip(Y, 1e-6, None),
        "H": H,
        "W": W,
        "M_gt": gt["M"],
        "A_gt": gt["A"],
        "names": _names(gt["cood"]),
        "name": name
    }

# Convert pixel data into an image cube-
def Y_to_cube(Y, H, W, order='F'):
    return np.stack([Y[b].reshape(H, W, order=order)
        for b in range(Y.shape[0])
    ], axis=2)

# Generate labels from ground-truth abundances-
def prepare_unmixing(R, name, nend=None):

    D = load_dataset(R, name, nend)

    H, W = D['H'], D['W']

    # Find the dominant material in each pixel-
    labels = np.argmax(D['A_gt'], 0).reshape(
        H, W, order='F'
    ) + 1

    return {
        'Y': D['Y'],
        'H': H,
        'W': W,
        'order': 'F',
        'labels': labels,
        'names': list(D['names']),
        'M_gt': D['M_gt'],
        'A_gt': D['A_gt'],
        'tag': f"{name}{nend or ''}"
    }

# Assign every pixel to train (0), validation (1) or test (2) by block
def block_split(shape, block=10, seed=0, ratios=(0.7, 0.15, 0.15)):
    H, W = shape
    rng = np.random.default_rng(seed)
    nbr, nbc = int(np.ceil(H / block)), int(np.ceil(W / block))
    ids = rng.permutation(nbr * nbc)
    n_tr, n_va = int(round(ratios[0] * len(ids))), int(round(ratios[1] * len(ids)))
    split_of_block = np.empty(nbr * nbc, dtype=int)
    split_of_block[ids[:n_tr]] = 0
    split_of_block[ids[n_tr:n_tr + n_va]] = 1
    split_of_block[ids[n_tr + n_va:]] = 2
    rr, cc = np.indices((H, W))
    return split_of_block[(rr // block) * nbc + (cc // block)]

# Pick (up to cap) labelled pixels of every class in every split; cap=None keeps all
def sample_pixels(labels, split_map, n_classes, caps, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for s, cap in enumerate(caps):
        rows, cols, ys = [], [], []
        for k in range(1, n_classes + 1):
            r, c = np.where((labels == k) & (split_map == s))
            if cap is not None and len(r) > cap:
                idx = rng.choice(len(r), cap, replace=False)
                r, c = r[idx], c[idx]
            rows.append(r); cols.append(c); ys.append(np.full(len(r), k - 1))
        out[s] = (np.concatenate(rows), np.concatenate(cols), np.concatenate(ys))
    return out

# false-colour composite from three bands; ref = image whose percentiles define the stretch
def rgb_composite(Y, H, W, order='F', ref=None):
    ref = Y if ref is None else ref
    B = Y.shape[0]
    chans = []
    for f in (0.75, 0.45, 0.15):
        b = int(B * f)
        lo, hi = np.percentile(ref[b], (2, 98))
        chans.append(np.clip((Y[b].reshape(H, W, order=order) - lo) / (hi - lo + 1e-9), 0, 1))
    return np.stack(chans, axis=2)

# Normalise each channel independently (0 to 1)
def norm_cube(cube):
    mn = cube.min(axis=(0, 1), keepdims=True)
    mx = cube.max(axis=(0, 1), keepdims=True)
    return ((cube - mn) / (mx - mn + 1e-8)).astype(np.float32)

# Cut patches around the chosen pixels
def extract_patches(cube, rows, cols, patch):
    pad = patch // 2
    cp = np.pad(cube, ((pad, pad), (pad, pad), (0, 0)), mode='reflect')

    return np.stack(
        [cp[r:r + patch, c:c + patch, :] for r, c in zip(rows, cols)]
    ).astype(np.float32)

# Augment TRAINING patches only (flips & rotations)
def augment_patches(X, y):
    variants = [
        X,
        np.flip(X, axis=1),                 # vertical flip
        np.flip(X, axis=2),                 # horizontal flip
        np.rot90(X, k=1, axes=(1, 2)),      # 90 deg
        np.rot90(X, k=2, axes=(1, 2)),      # 180 deg
        np.rot90(X, k=3, axes=(1, 2)),      # 270 deg
    ]
    return (
        np.concatenate(variants, axis=0),
        np.concatenate([y] * len(variants), axis=0)
    )


def build_model(patch, bands, num_classes):
    inp = layers.Input(shape=(patch, patch, bands, 1))

    # kernel depth cannot be larger than the number of channels
    k1 = min(7, bands)
    k2 = min(5, bands)

    # --- Feature extraction with 3D convolutions ---
    x = layers.Conv3D(32, (3, 3, k1), padding='same', activation='relu')(inp)
    x = layers.BatchNormalization()(x)

    x = layers.Conv3D(64, (3, 3, k2), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)

    # Flatten the band dimension
    sh = x.shape
    x = layers.Reshape((sh[1], sh[2], sh[3] * sh[4]))(x)

    # --- 2D spatial convolution ---
    x = layers.Conv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)

    # --- Classifier head ---
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)

    return models.Model(inputs=inp, outputs=out)

# Predict a class map for all labelled pixels (in batches)
def predict_map(model, cube, labels, patch, batch=2048):
    rows, cols = np.where(labels > 0)
    pred = np.zeros_like(labels)
    for i in range(0, len(rows), batch):
        r, c = rows[i:i + batch], cols[i:i + batch]
        pred[r, c] = np.argmax(model.predict(extract_patches(cube, r, c, patch)[..., None], verbose=0), axis=1) + 1
    return pred

# PART 1: EISNMF UNMIXING

def unmix_stage(DATASET, NEND=None, data_root=None, zip_path=None, progress_callback=None):
    tf.keras.backend.clear_session()

    if progress_callback:
        progress_callback(0.02, f"Loading {DATASET} dataset")

    R_ = find_datasets(zip_path or ZIP_PATH, data_root or DATA_ROOT)
    print("Datasets folder:", R_)

    D = prepare_unmixing(R_, DATASET, NEND)
    CFG = EIS_CFG[DATASET]

    # Load dataset variables
    Y = D['Y']
    H, W = D['H'], D['W']
    order = D['order']

    labels = D['labels']
    names = D['names']
    M_gt = D['M_gt']
    A_gt = D['A_gt']

    p = len(names)
    n_classes = p
    TAG = D['tag']

    # Create output folders-
    OUT_FIG = os.path.join('figures', TAG)
    OUT_RES = os.path.join('results', TAG)

    os.makedirs(OUT_FIG, exist_ok=True)
    os.makedirs(OUT_RES, exist_ok=True)

    # Check dataset dimensions-
    B, N = Y.shape

    assert N == H * W
    assert M_gt.shape == (B, p)
    assert A_gt.shape == (p, N)

    print(f"\nDataset: {TAG}")
    print(f"Image: {H} x {W}")
    print(f"Bands: {B}")
    print(f"Pixels: {N}")
    print(f"Materials: {p}")
    print("Material names:", names)

    # Initialize endmembers and abundances-
    A0 = vca(Y, p, SEED)
    S0 = fcls(Y, A0)

    if progress_callback:
        progress_callback(0.08, "Running VCA/FCLS initialization and EISNMF")

    # Run EISNMF
    A_e, S_e, info = eisnmf(
        Y, p, (H, W), theta=CFG['theta'], lam=CFG['lam'], beta=BETA, A0=A0, S0=S0, max_iter=CFG['iters'], order=order,
        cem_mode='inverse', seed=SEED
    )

    M_mix = info['M']

    # Reconstruct image
    Y_rec = A_e @ M_mix @ S_e

    print("EISNMF iterations:", info['iters'])
    print("EISNMF time:", info['time'])
    print("Abundance shape:", S_e.shape)
    if progress_callback:
        progress_callback(0.42, "EISNMF completed; preparing classifier inputs")

    # Calculate unmixing metrics
    def unmix_scores(A_est, S_est, M_mat, name):

        perm = match_endmembers(M_gt, A_est)

        scores = {
            'Method': name, 'SAD (rad)': sad(M_gt, A_est), 'SID': sid(M_gt, A_est), 'RMSE': rmse(A_gt, S_est, M_gt, A_est),
            'Dominant-material acc %': dominant_accuracy(A_gt, S_est, M_gt, A_est),
            'Rec. error': recon_error(Y, A_est, M_mat, S_est)
        }
        return scores, perm

    sc0, perm0 = unmix_scores(A0, S0, np.eye(p), 'VCA-FCLS')
    sc1, perm = unmix_scores(A_e, S_e, M_mix, 'EISNMF')

    unmix_df = pd.DataFrame([sc0, sc1]).round(4)
    unmix_df.insert(0, 'Dataset', TAG)

    print(unmix_df)

    unmix_df.to_csv(os.path.join(OUT_RES, 'unmixing_metrics.csv'), index=False)

    # Per-material results-
    per_em = pd.DataFrame({'Material': names, 'SAD (rad)': sad_each(M_gt, A_e, perm),
        'Abundance RMSE': [np.sqrt(np.mean((A_gt[i] - S_e[perm][i])**2))
            for i in range(p)
        ]
    }).round(4)
    print(per_em)

    # Prepare image and colormap-
    img = lambda v: v.reshape(H, W, order=order)
    cmap_cls = plt.get_cmap('tab10', p)

    # 1. Original image and ground truth-
    plt.figure(figsize=(9, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(rgb_composite(Y, H, W, order))
    plt.title('Original image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    im = plt.imshow(labels - 1, cmap=cmap_cls, vmin=0, vmax=p-1)
    plt.title('Ground-truth class map')
    plt.axis('off')

    cb = plt.colorbar(im, fraction=0.046, ticks=range(p))
    cb.ax.set_yticklabels(names)

    plt.tight_layout()
    save_fig('01_original_and_groundtruth.png', OUT_FIG)

    # 2. Endmember signatures-
    plt.figure(figsize=(3.6 * p, 3))

    for i in range(p):

        plt.subplot(1, p, i + 1)

        plt.plot(M_gt[:, i], 'k', label='Ground truth')
        plt.plot(A0[:, perm0[i]], 'b:', label='VCA-FCLS initialization')
        plt.plot(A_e[:, perm[i]], 'r--', label='EISNMF')

        plt.title(names[i])
        plt.xlabel('Band')

        if i == 0:
            plt.ylabel('Reflectance')
        plt.legend(fontsize=7)

    plt.tight_layout()
    save_fig('02_endmembers.png', OUT_FIG)

    # 3. Abundance maps-
    S_al = S_e[perm]
    plt.figure(figsize=(2.8 * p, 5.6))

    for i in range(p):

        plt.subplot(2, p, i + 1)
        plt.imshow(img(A_gt[i]), vmin=0, vmax=1, cmap='viridis')
        plt.title(names[i])
        plt.xticks([])
        plt.yticks([])

        if i == 0:
            plt.ylabel('Ground truth')

        plt.subplot(2, p, p + i + 1)
        plt.imshow(img(S_al[i]), vmin=0, vmax=1, cmap='viridis')
        plt.xticks([])
        plt.yticks([])

        if i == 0:
            plt.ylabel('EISNMF')

    plt.tight_layout()
    save_fig('03_abundance_maps.png', OUT_FIG)

    # 4. Image reconstruction-
    rel_err = (np.linalg.norm(Y - Y_rec, axis=0) / (np.linalg.norm(Y, axis=0) + 1e-12))

    plt.figure(figsize=(17, 4))

    plt.subplot(1, 4, 1)
    plt.imshow(rgb_composite(Y, H, W, order))
    plt.title('Original')
    plt.axis('off')

    plt.subplot(1, 4, 2)
    plt.imshow(rgb_composite(Y_rec, H, W, order, ref=Y))
    plt.title('Reconstructed')
    plt.axis('off')

    plt.subplot(1, 4, 3)
    im = plt.imshow(img(rel_err), cmap='magma')
    plt.title('Reconstruction error')
    plt.axis('off')
    plt.colorbar(im)

    plt.subplot(1, 4, 4)
    plt.plot(Y.mean(1), 'k', label='Original')
    plt.plot(Y_rec.mean(1), 'r--', label='Reconstructed')
    plt.title('Mean spectrum')
    plt.xlabel('Band')
    plt.legend()

    plt.tight_layout()
    save_fig('04_reconstruction.png', OUT_FIG)

    # 5. EISNMF convergence-
    plt.figure(figsize=(13, 3.2))

    titles = ['Objective', 'Data-fit term', 'Regularisation term']
    keys = ['hist', 'hist_fit', 'hist_reg']

    for i in range(3):

        plt.subplot(1, 3, i + 1)
        plt.plot(info[keys[i]])
        plt.title(titles[i])
        plt.xlabel('Iteration')
        plt.grid(alpha=0.3)

    plt.tight_layout()
    save_fig('05_eisnmf_convergence.png', OUT_FIG)

    # Normalize abundance maps for CNN-
    cube_abund = norm_cube(Y_to_cube(S_e, H, W, order))
    assert cube_abund.shape == (H, W, p)

    print("CNN input shape:", cube_abund.shape)

    # Return results for CNN
    return {
        'H': H, 'W': W, 'B': B, 'order': order, 'labels': labels, 'names': names, 'p': p, 'TAG': TAG, 'OUT_FIG': OUT_FIG,
        'OUT_RES': OUT_RES, 'A0': A0, 'M_gt': M_gt, 'A_e': A_e, 'S_e': S_e, 'M_mix': M_mix, 'Y_rec': Y_rec,
        'perm': perm, 'perm0': perm0, 'sc1': sc1, 'cube_abund': cube_abund
    }

# PART 2: DATA SPLITTING AND CNN TRAINING-

def train_stage(ctx, progress_callback=None):

    # Get data from Part 1-
    labels = ctx['labels']
    names = ctx['names']
    p = ctx['p']

    H = ctx['H']
    W = ctx['W']
    cube_abund = ctx['cube_abund']

    # Split image into train, validation and test blocks-
    split_map = block_split((H, W), BLOCK, SEED)

    pix = sample_pixels(
        labels, split_map, p,
        caps=(MAX_TRAIN_PER_CLASS, MAX_VAL_PER_CLASS, MAX_TEST_PER_CLASS), seed=SEED
    )

    # Count samples in each split
    count = pd.DataFrame(
        {
            'Train': np.bincount(pix[0][2], minlength=p),
            'Validation': np.bincount(pix[1][2], minlength=p),
            'Test': np.bincount(pix[2][2], minlength=p)
        }, index=names
    )

    print(count)

    if (count == 0).any().any():
        print("Warning: Some classes have no samples.")

    # Train CNN-
    def run_cnn(cube, pix, n_classes):
        tf.keras.utils.set_random_seed(SEED)

        # Extract patches-
        X = {}
        y = {}

        for i in range(3):
            X[i] = extract_patches(
                cube, pix[i][0], pix[i][1], PATCH
            )
            y[i] = pix[i][2]

        # Augment training data-
        X_train, y_train = augment_patches(X[0], y[0])
        idx = np.random.default_rng(SEED).permutation(len(X_train))

        X_train = X_train[idx][..., None]
        y_train = y_train[idx]

        X_val = X[1][..., None]
        X_test = X[2][..., None]

        Y_train = to_categorical(y_train, n_classes)
        Y_val = to_categorical(y[1], n_classes)

        # Calculate class weights-
        classes = np.unique(y_train)

        weights = compute_class_weight(
            'balanced', classes=classes, y=y_train
        )

        class_weights = dict(zip(classes.tolist(), weights))

        # Build CNN model
        model = build_model(PATCH, cube.shape[2], n_classes)

        model.summary()

        # Compile model
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

        # Graphviz is optional; the Streamlit UI also renders the model topology directly.
        arch_path = os.path.join(ctx['OUT_FIG'], 'cnn_architecture.png')
        if shutil.which('dot') is not None and importlib.util.find_spec('pydot') is not None:
            tf.keras.utils.plot_model(
                model, to_file=arch_path, show_shapes=True, show_layer_names=True, dpi=120
            )
        else:
            print("Graphviz dot or Python pydot was not found. Skipping the optional plot_model diagram.")

        # Training callbacks-
        callbacks = [
            EarlyStopping(monitor='val_accuracy', patience=20, restore_best_weights=True),

            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=1e-6)
        ]
        if progress_callback:
            class TrainingProgress(tf.keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    fraction = (epoch + 1) / EPOCHS
                    progress_callback(
                        0.45 + 0.4 * fraction,
                        f"CNN epoch {epoch + 1}/{EPOCHS}"
                    )

            callbacks.append(TrainingProgress())

        # Train model-
        start = time.time()

        history = model.fit(
            X_train, Y_train, validation_data=(X_val, Y_val), epochs=EPOCHS, batch_size=BATCH, callbacks=callbacks,
            class_weight=class_weights, verbose=2
        )

        train_time = time.time() - start

        # Test model-
        test_start = time.time()
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        test_time = time.time() - test_start

        return {
            'model': model, 'history': history.history,'y_true': y[2], 'y_pred': y_pred, 'n_train': len(X_train), 'n_val': len(X_val),
            'n_train_raw': len(y[0]), 'n_test': len(X_test), 'epochs': len(history.history['loss']),
            'time': train_time, 'test_time': test_time
        }

    # Run CNN-
    res = run_cnn( cube_abund, pix, p)

    if progress_callback:
        progress_callback(0.88, "CNN training and test prediction completed")

    print(f"\nTraining completed in {res['time']:.0f} seconds")

    print(
        f"Train: {res['n_train']} | "
        f"Validation: {res['n_val']} | "
        f"Test: {res['n_test']}"
    )
    return res, split_map, pix

# PART 3: EVALUATION AND SAVING-

def eval_stage(ctx, res, split_map, pix):

    # Get variables-
    labels = ctx['labels']
    names = ctx['names']
    p = ctx['p']

    H, W = ctx['H'], ctx['W']
    B = ctx['B']
    order = ctx['order']
    TAG = ctx['TAG']

    OUT_FIG = ctx['OUT_FIG']
    OUT_RES = ctx['OUT_RES']

    A_e = ctx['A_e']
    S_e = ctx['S_e']
    M_mix = ctx['M_mix']
    Y_rec = ctx['Y_rec']

    perm = ctx['perm']
    sc1 = ctx['sc1']
    cube_abund = ctx['cube_abund']

    img = lambda v: v.reshape(H, W, order=order)

    cmap_cls = plt.get_cmap('tab10', p)

    # 1. Training curves-
    h = res['history']

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(h['loss'], label='Training loss')
    plt.plot(h['val_loss'], label='Validation loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(h['accuracy'], label='Training accuracy')
    plt.plot(h['val_accuracy'], label='Validation accuracy')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    save_fig('06_training_curves.png', OUT_FIG)

    # 2. Calculate classification metrics-
    y_true = res['y_true']
    y_pred = res['y_pred']

    present = np.unique(y_true)

    OA = 100 * accuracy_score(y_true, y_pred)
    AA = 100 * recall_score(y_true, y_pred, labels=present, average='macro', zero_division=0)
    Kappa = cohen_kappa_score(y_true, y_pred)

    print(f"\nOA: {OA:.2f}%")
    print(f"AA: {AA:.2f}%")
    print(f"Kappa: {Kappa:.4f}")

    # 3. Confusion matrix-
    cm = confusion_matrix(y_true, y_pred, labels=range(p))
    per_class_acc = (100 * np.diag(cm) / np.maximum(cm.sum(1), 1))

    pc = pd.DataFrame({
        'Class': names, 'Test pixels': cm.sum(1), 'Accuracy %': per_class_acc
    }).round(2)

    print(pc)

    print(classification_report(
        y_true,
        y_pred,
        labels=present,
        target_names=[names[i] for i in present],
        zero_division=0
    ))

    # 4. Save classification metrics-
    metrics = pd.DataFrame([{
        'Dataset': TAG, 'Input': f'EISNMF abundance maps ({p} channels)','OA %': OA, 'AA %': AA,
        'Kappa': Kappa, 'Epochs': res['epochs'], 'Train time (s)': res['time'],
        'Test time (s)': res['test_time'], 'Train samples': res['n_train_raw'],
        'Training patches after augmentation': res['n_train'],
        'Validation samples': res['n_val'], 'Test samples': res['n_test']
    }]).round(4)

    metrics.to_csv(os.path.join(OUT_RES, 'classification_metrics.csv'),index=False)
    pc.to_csv(os.path.join(OUT_RES, 'per_class_accuracy.csv'),index=False)

    pd.DataFrame(
        cm, index=names, columns=names
    ).to_csv(os.path.join(OUT_RES, 'confusion_matrix.csv'))

    # 5. Plot confusion matrices-
    cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    plt.figure(figsize=(max(10, 3.2*p), max(4.2, 0.9*p+2)))

    matrices = [
        (cm, 'Confusion matrix (counts)', 'd'),
        (cm_norm, 'Confusion matrix (normalised)', '.2f')
    ]

    for k, (mat, title, fmt) in enumerate(matrices):
        plt.subplot(1, 2, k+1)

        im = plt.imshow(mat, cmap='Blues')
        plt.colorbar(im)

        plt.xticks(range(p), names, rotation=45, ha='right')
        plt.yticks(range(p), names)

        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(title)

        threshold = mat.max() / 2 if mat.max() > 0 else 1

        for i in range(p):
            for j in range(p):
                plt.text(j, i, format(mat[i, j], fmt), ha='center', va='center', color='white' if mat[i, j] > threshold else 'black')

    plt.tight_layout()
    save_fig('07_confusion_matrix.png', OUT_FIG)

    # 6. Per-class accuracy plot-
    plt.figure(figsize=(max(5, 1.3*p), 3.5))

    plt.bar(names, per_class_acc)
    plt.ylim(0, 105)
    plt.ylabel('Accuracy %')
    plt.title('Per-class test accuracy')

    for i, v in enumerate(per_class_acc):
        plt.text(i, v+1, f'{v:.1f}', ha='center')

    plt.tight_layout()
    save_fig('08_per_class_accuracy.png', OUT_FIG)

    # 7. Generate prediction map-
    pred_map = predict_map(
        res['model'], cube_abund, labels, PATCH
    )

    test_mask = (split_map == 2) & (labels > 0)
    err_map = np.where(test_mask, (pred_map != labels).astype(int) + 1, 0)

    # 8. Plot classification maps-
    plt.figure(figsize=(19, 4.6))

    plt.subplot(1, 4, 1)
    plt.imshow(labels-1, cmap=cmap_cls, vmin=0, vmax=p-1)
    plt.title('Ground truth')
    plt.axis('off')

    plt.subplot(1, 4, 2)
    im = plt.imshow(pred_map-1, cmap=cmap_cls, vmin=0, vmax=p-1)
    plt.title('Predicted map')
    plt.axis('off')

    cb = plt.colorbar(im, fraction=0.046, ticks=range(p))
    cb.ax.set_yticklabels(names)

    plt.subplot(1, 4, 3)
    plt.imshow(err_map, cmap=ListedColormap(['red', 'yellow', 'green']), vmin=0, vmax=2)
    plt.title(f'Test errors (OA={OA:.2f}%)')
    plt.axis('off')

    plt.subplot(1, 4, 4)
    plt.imshow(split_map, cmap='Set2')
    plt.title('Data split')
    plt.axis('off')

    plt.tight_layout()
    save_fig('09_classification_map.png', OUT_FIG)

    # 9. Compare CNN with EISNMF-
    r_t, c_t, y_t = pix[2]
    S_aligned = S_e[perm]

    abundance_pred = np.stack([
        img(S_aligned[k])[r_t, c_t]
        for k in range(p)
    ])

    argmax_pred = np.argmax(abundance_pred, axis=0)
    base_OA = 100 * accuracy_score(y_t, argmax_pred)

    base_AA = 100 * recall_score(
        y_t,  argmax_pred, labels=np.unique(y_t), average='macro', zero_division=0
    )

    print(f"EISNMF OA: {base_OA:.2f}%")
    print(f"CNN OA: {OA:.2f}%")

    print(f"EISNMF AA: {base_AA:.2f}%")
    print(f"CNN AA: {AA:.2f}%")

    # 10. Save results
    sio.savemat(
        os.path.join(OUT_RES, 'eisnmf_outputs.mat'),
        {
            'A_vca_initial': ctx['A0'], 'A_endmembers': A_e, 'M_ground_truth': ctx['M_gt'],
            'S_abundances': S_e, 'perm_to_gt': perm, 'M_nonsmooth': M_mix, 'abundance_cube': cube_abund,
            'pred_map': pred_map, 'labels': labels
        }
    )

    np.save(
        os.path.join(OUT_RES, 'reconstructed_cube.npy'),
        Y_to_cube(Y_rec, H, W, order).astype(np.float32)
    )

    res['model'].save_weights(os.path.join(OUT_RES, 'cnn_abundance.weights.h5'))

    print("\nResults saved successfully.")
    print("Results folder:", OUT_RES)
    print("Figures folder:", OUT_FIG)

    # 11. Final summary-
    summary = {
        'Dataset': TAG, 'Materials': p, 'Bands': B, 'Image': f'{H}x{W}', 'SAD': sc1['SAD (rad)'], 'SID': sc1['SID'], 'RMSE': sc1['RMSE'],
        'Reconstruction error': sc1['Rec. error'], 'Dominant accuracy': sc1['Dominant-material acc %'], 'OA %': OA, 'AA %': AA, 'Kappa': Kappa,
        'EISNMF reference OA %': base_OA, 'Epochs': res['epochs'], 'Training time': res['time'],
        'Test time (s)': res['test_time'], 'Train samples': res['n_train_raw'],
        'Training patches after augmentation': res['n_train'],
        'Validation samples': res['n_val'], 'Test samples': res['n_test']
    }
    return summary

def run_pipeline(DATASET, NEND=None, data_root=None, zip_path=None, progress_callback=None):
    ctx = unmix_stage(
        DATASET, NEND, data_root=data_root, zip_path=zip_path,
        progress_callback=progress_callback
    )
    if progress_callback:
        progress_callback(0.45, "Training the CNN")
    res, split_map, pix = train_stage(ctx, progress_callback=progress_callback)
    if progress_callback:
        progress_callback(0.9, "Evaluating and saving actual model outputs")
    summary = eval_stage(ctx, res, split_map, pix)
    if progress_callback:
        progress_callback(1.0, "Pipeline complete")
    return summary

def save_fig(name, OUT_FIG):
    """Save one generated research figure and close it to release memory."""
    plt.savefig(os.path.join(OUT_FIG, name), dpi=150, bbox_inches='tight')
    plt.close()
