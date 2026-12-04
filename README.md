# EISNMF Hyperspectral Image Classification

[GitHub repository](https://github.com/tuhinbiswas404076-ai/EISNMF-Hyperspectral-Image-Classification)

[Live Streamlit demo](https://eisnmf-hyperspectral-image-classification-hygdpkrxbpcxwawbmnjy.streamlit.app/)

An end-to-end hyperspectral image analysis framework combining EISNMF-based
spectral unmixing and CNN-based classification, evaluated on multiple benchmark
datasets. This interactive Streamlit front end uses the existing research
notebook's VCA, FCLS, EISNMF, data preparation, and CNN methods retained in
`src/research_pipeline.py`; it can inspect completed experiment outputs without
retraining.

> **Results integrity:** the tables and PNGs currently in `results/` and
> `figures/` are outputs from the completed notebook runs in this workspace.
> The deployed app distinguishes these precomputed outputs from live inference
> and new training; it does not generate placeholder predictions. Full training
> is opt-in and can be resource intensive.

## Research workflow

![EISNMF-CNN pipeline](figures/pipeline.svg)

The workflow is: hyperspectral dataset → preprocessing → VCA endmember
initialization → FCLS abundance initialization → EISNMF unmixing → endmember
and abundance estimation → reconstruction → abundance-cube preparation →
block-based train/validation/test split → patch extraction and training-only
augmentation → CNN training → pixel-wise classification → evaluation and
maps.

## Research motivation and objectives

Hyperspectral pixels mix the spectra of multiple materials. This project first
estimates endmembers and per-pixel abundances, then uses spatial patches from
the abundance cube to classify labelled pixels. It evaluates spectral
unmixing, reconstruction, and CNN performance on Jasper Ridge, Samson, and
Urban data.

The app is intended to:

- Make actual precomputed experiment results and visualizations easy to browse.
- Preserve the notebook's numerical method and dataset-specific settings.
- Allow an explicit local run of the full unmixing and CNN pipeline.
- Expose CSVs, plots, and compatible weights when those files exist.

## Datasets

The configured runs are Jasper Ridge (100×100 pixels, 198 spectral bands, four
classes), Samson (95×95, 156 bands, three classes), and Urban (307×307, 162
bands, four endmembers). Dimensions and class counts are read from the data or
the completed-run CSV rather than hard-coded as app predictions. The
`RUNS`/loader settings in the source define Urban's four-endmember run.

## Analyze your own hyperspectral cube

The **Analyze your own HSI** page accepts numeric 3D MATLAB `.mat` (v5/v7.2)
or NumPy `.npy` cubes. Select the MAT variable and the band axis; the default
layout is height × width × bands. Input values must be finite, real, and
non-negative. The page scales the cube maximum to 1 by default, then runs the
project's VCA, FCLS, and EISNMF methods and displays estimated endmembers,
abundance maps, reconstruction, and relative reconstruction error. Outputs can
be downloaded as `.npz`; uploaded user data is not saved to the repository.

This custom-data mode is **unmixing only**. It does not report class predictions
or accuracy. The saved CNNs and full training workflow are tied to the
benchmark dataset feature/class definitions. Classification on a new scene
requires compatible features and suitable labeled training/evaluation data.
Uploads are limited by Streamlit to 200 MB per file and the processing path
rejects cubes larger than 8 million values to protect app memory.

## Contributions and limitations

This project brings the existing EISNMF abundance-estimation workflow and the
existing spatial CNN classifier into a single reproducible pipeline, while
exposing actual unmixing/classification figures and metrics in an interactive
results browser. It also retains the notebook as the original research
reference. An optional custom-cube workflow reuses the same unmixing
implementation for unlabeled user scenes.

The full pipeline is computationally intensive, especially for Urban, and is
not expected to fit every Streamlit Community Cloud instance. Raw datasets and
the largest uncompressed arrays are not bundled. The repository includes the
actual EISNMF MAT outputs, compatible CNN weights, compressed reconstruction
cubes, CSVs, and plots, so the results browser and held-out inference demo do
not need the source dataset. Legacy runs do not include test inference time or
unaugmented train/validation counts. Future work could add a validated
external data store, reproducible environment lock, and measured deployment
benchmarks.

## Methodology

### Data and initialization

For each dataset, the loader creates a spectral matrix
\(Y \in \mathbb{R}^{B \times N}\), where \(B\) is the number of bands and \(N\)
is the number of pixels. Ground-truth abundance columns are used to derive
dominant-material labels. VCA projects spectra into the signal subspace and
selects extreme pixels along successive directions to initialize endmembers
\(A\). FCLS initializes abundances by minimizing
\(\lVert Y-AS\rVert_F^2\) subject to \(S \ge 0\) and a per-pixel sum-to-one
constraint. The notebook implements this with multiplicative updates on an
augmented system that penalizes violations of the sum constraint.

### EISNMF

The notebook builds the non-smooth mixing matrix

\[
M = (1-\theta)I + \frac{\theta}{p}\mathbf{1}\mathbf{1}^{T}
\]

and reconstructs the spectra as \(Y \approx AMS\). The implemented objective
is

\[
\mathcal{L}(A,S) =
\frac{1}{2}\lVert Y - AMS\rVert_F^2
+ \lambda \sum_{i,j} W_{d,ij} S_{ij},
\]

with nonnegative endmembers and abundances, followed by per-pixel abundance
normalization. The abundance regularization weights use the notebook's CEM
weighting and local spatial weighting (or its existing `l12` option). The
updates, stopping criterion, and dataset-specific parameters are implemented
in `src/research_pipeline.py` and are not replaced by a demonstration model.

The reconstruction is \(\widehat{Y}=AMS\). The application displays generated
RGB composites, abundance maps, reconstruction error, endmember spectra, and
the saved EISNMF convergence terms.

### CNN

The classifier input is a normalized \(9 \times 9 \times p\) patch from the
EISNMF abundance cube, with a final singleton channel dimension. The original
model consists of:

1. Two 3D convolution blocks (32 and 64 filters, each followed by batch
   normalization).
2. A reshape that folds the spectral feature dimension into channels.
3. A 2D convolution block (128 filters) and batch normalization.
4. Global average pooling, Dense(256), Dropout(0.4), Dense(128),
   Dropout(0.3), and a `p`-class softmax layer.

Training uses the original block split, training-only flips/rotations,
balanced class weights, Adam, early stopping, and learning-rate reduction.
Training runs only after the user presses **Run EISNMF + CNN**. The app can
also load a saved weights file if it is available and matches this model. The
**Run saved CNN on held-out test pixels** action performs actual inference
using the checked-in EISNMF abundance cube and compatible weights, reproduces
the deterministic held-out split, and displays its measured metrics and map;
it does not retrain the model.

## Evaluation

Metrics use the notebook's matching and held-out predictions:

- **SAD:** mean spectral angle
  \(\arccos((a^T b)/(\lVert a\rVert_2\lVert b\rVert_2))\), after endmember
  assignment.
- **SID:** mean symmetric spectral information divergence,
  \[
  \sum_i a_i \log\frac{a_i}{b_i} + \sum_i b_i \log\frac{b_i}{a_i},
  \]
  after normalizing each spectrum.
- **Abundance RMSE:** root mean squared difference between aligned reference
  and estimated abundances,
  \[
  \operatorname{RMSE} =
  \sqrt{\frac{1}{pN}\sum_{k=1}^{p}\sum_{n=1}^{N}
  (S^{gt}_{kn}-S^{est}_{kn})^2}.
  \]
- **Reconstruction error:** \(\lVert Y-AMS\rVert_F/\lVert Y\rVert_F\).
- **Overall accuracy (OA):**
  \(\operatorname{OA}=100\sum_k C_{kk}/\sum_{i,j}C_{ij}\).
- **Average accuracy (AA):**
  \(\operatorname{AA}=\frac{100}{K}\sum_k C_{kk}/\sum_j C_{kj}\), over classes
  present in the test split.
- **Per-class accuracy:** \(100C_{kk}/\sum_j C_{kj}\).
- **Cohen's Kappa:** \(\kappa=(p_o-p_e)/(1-p_e)\), where
  \(p_o=\sum_k C_{kk}/N\) and
  \(p_e=\sum_k(\sum_j C_{kj})(\sum_i C_{ik})/N^2\).

### Existing completed-run results

The following values are read from the checked-in CSV outputs. They are not
recomputed or fabricated by the app.

| Dataset | Bands | Image | Classes | OA (%) | AA (%) | Kappa | EISNMF reference OA (%) | EISNMF SAD (rad) | SID | Abundance RMSE | Relative reconstruction error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Jasper Ridge | 198 | 100×100 | 4 | 90.4667 | 85.5419 | 0.8618 | 86.8667 | 0.1557 | 0.2677 | 0.2069 | 0.1588 |
| Samson | 156 | 95×95 | 3 | 94.4138 | 94.0900 | 0.9089 | 87.2414 | 0.0704 | 0.0126 | 0.2052 | 0.2144 |
| Urban (4 endmembers) | 162 | 307×307 | 4 | 79.3193 | 80.2844 | 0.7120 | 72.9123 | 0.1313 | 0.0423 | 0.2548 | 0.3740 |

The original notebook outputs do not record held-out inference time or the
unaugmented train/validation sample counts. The app identifies those fields as
unavailable for these older runs rather than estimating them. New full-pipeline
runs record test inference time and the train, augmented-train, validation, and
test sample counts.

## Visualizations

The Streamlit results explorer uses actual generated notebook figures and
evaluation CSVs. It includes:

- False-colour RGB and ground-truth maps.
- VCA initialization versus ground-truth endmember signatures (computed on
  request when the source dataset is available), and saved EISNMF endmember
  comparisons.
- Abundance maps, reconstruction/error plots, and EISNMF convergence.
- CNN architecture, training/validation curves, confusion matrices, and
  per-class accuracy.
- Classification and test-error maps, baseline-abundance versus CNN OA, and
  dataset-wise OA/AA/Kappa charts.

Add further actual plots under `figures/<dataset>/` as they are generated. Do
not add synthetic metrics or prediction maps as placeholders.

## Research figure gallery

All **37 PNG files** currently available in the project are tracked in this
repository: 11 figures each for Jasper Ridge, Samson, and Urban (33 total),
three cross-dataset comparison plots, and one application screenshot. The
dataset figures cover VCA initialization, RGB/ground truth, EISNMF endmembers
and abundance maps, reconstruction/error, convergence, CNN training curves,
confusion matrices, per-class accuracy, classification/error maps, and CNN
architecture. The research figures are from the saved experiment outputs; the
README embeds each file below, and the Streamlit gallery provides viewing and
download controls.

### Jasper Ridge figures

![Jasper Ridge VCA initialization](figures/Jasper/00_vca_initialization.png)
![Jasper Ridge RGB and ground truth](figures/Jasper/01_original_and_groundtruth.png)
![Jasper Ridge endmember comparison](figures/Jasper/02_endmembers.png)
![Jasper Ridge abundance maps](figures/Jasper/03_abundance_maps.png)
![Jasper Ridge reconstruction and error](figures/Jasper/04_reconstruction.png)
![Jasper Ridge EISNMF convergence](figures/Jasper/05_eisnmf_convergence.png)
![Jasper Ridge training and validation curves](figures/Jasper/06_training_curves.png)
![Jasper Ridge confusion matrices](figures/Jasper/07_confusion_matrix.png)
![Jasper Ridge per-class accuracy](figures/Jasper/08_per_class_accuracy.png)
![Jasper Ridge classification and error maps](figures/Jasper/09_classification_map.png)
![Jasper Ridge CNN architecture](figures/Jasper/10_cnn_architecture.png)

### Samson figures

![Samson VCA initialization](figures/Samson/00_vca_initialization.png)
![Samson RGB and ground truth](figures/Samson/01_original_and_groundtruth.png)
![Samson endmember comparison](figures/Samson/02_endmembers.png)
![Samson abundance maps](figures/Samson/03_abundance_maps.png)
![Samson reconstruction and error](figures/Samson/04_reconstruction.png)
![Samson EISNMF convergence](figures/Samson/05_eisnmf_convergence.png)
![Samson training and validation curves](figures/Samson/06_training_curves.png)
![Samson confusion matrices](figures/Samson/07_confusion_matrix.png)
![Samson per-class accuracy](figures/Samson/08_per_class_accuracy.png)
![Samson classification and error maps](figures/Samson/09_classification_map.png)
![Samson CNN architecture](figures/Samson/10_cnn_architecture.png)

### Urban (4 endmembers) figures

![Urban VCA initialization](figures/Urban4/00_vca_initialization.png)
![Urban RGB and ground truth](figures/Urban4/01_original_and_groundtruth.png)
![Urban endmember comparison](figures/Urban4/02_endmembers.png)
![Urban abundance maps](figures/Urban4/03_abundance_maps.png)
![Urban reconstruction and error](figures/Urban4/04_reconstruction.png)
![Urban EISNMF convergence](figures/Urban4/05_eisnmf_convergence.png)
![Urban training and validation curves](figures/Urban4/06_training_curves.png)
![Urban confusion matrices](figures/Urban4/07_confusion_matrix.png)
![Urban per-class accuracy](figures/Urban4/08_per_class_accuracy.png)
![Urban classification and error maps](figures/Urban4/09_classification_map.png)
![Urban CNN architecture](figures/Urban4/10_cnn_architecture.png)

### Cross-dataset plots

![OA, AA, and Kappa comparison](figures/comparison/dataset_metrics.png)
![VCA-FCLS and EISNMF unmixing metrics](figures/comparison/unmixing_metrics.png)
![Recorded CNN training times](figures/comparison/training_time.png)

The comparison files use the measured CSV outputs. Test-inference runtime was
not recorded by the legacy runs, so a test-time comparison is not shown.

### Supplemental saved map files

Alongside the PNG previews, the repository includes nine original MATLAB
`.fig` files under `figures/source_matlab/` and five ground-truth label-map
`.mat` files under `results/source_maps/` (Jasper Ridge, Samson, and Urban
4/5/6-endmember variants). The `.fig` files can be opened in MATLAB; the `.mat`
files preserve the corresponding label arrays. The large raw hyperspectral
data cubes remain excluded.

The PNG previews are embedded in the figure gallery above. Download the
original map assets here:

- **Jasper Ridge:** [abundance figure](figures/source_matlab/Jasper/end4_Abundance.fig),
  [material figure](figures/source_matlab/Jasper/end4_Materials.fig), and
  [ground-truth labels](results/source_maps/Jasper/Jasper_GT.mat).
- **Samson:** [abundance figure](figures/source_matlab/Samson/end3_Abundances.fig),
  [material figure](figures/source_matlab/Samson/end3_Materials.fig), and
  [ground-truth labels](results/source_maps/Samson/Samson_GT.mat).
- **Urban:** [4-endmember abundance figure](figures/source_matlab/Urban/end4_material_abundance.fig);
  [5-endmember abundance](figures/source_matlab/Urban/end5_Abundances.fig) and
  [endmembers](figures/source_matlab/Urban/end5_Endmembers.fig);
  [6-endmember abundance](figures/source_matlab/Urban/end6_Abundances.fig) and
  [endmembers](figures/source_matlab/Urban/end6_Endmembers.fig); plus the
  [4-endmember](results/source_maps/Urban/end4_groundTruth.mat),
  [5-endmember](results/source_maps/Urban/end5_groundTruth.mat), and
  [6-endmember](results/source_maps/Urban/end6_groundTruth.mat) ground-truth
  label arrays.

### Application screenshot

The following is a screenshot of the locally running Streamlit application
showing the completed experiment records:

![Streamlit app with completed experiment records](figures/app-results.png)

## Project layout

```text
.
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── Blind_HYperspectral_Unmixing_Classification.ipynb
├── src/
│   ├── __init__.py
│   ├── research_pipeline.py
│   └── visualization.py
├── .streamlit/
│   └── config.toml
├── data_unmixing/             # local only; excluded from Git
├── figures/                   # PNG plots and saved MATLAB .fig maps
├── results/                   # CSVs, EISNMF outputs, weights, cubes, GT map arrays
└── models/                    # model-weight documentation
```

## Installation and local use

Use Python 3.12 for a stable TensorFlow and Streamlit environment. Newer Python
versions may work with newer TensorFlow releases, but this project does not
certify every runtime combination.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

The completed-result explorer works from the included CSV/PNG outputs. To run
training, provide either:

- An extracted dataset root containing the dataset `Datasets` directory; or
- The original `data_unmixing-main.zip` archive.

You can set paths before launching:

```powershell
$env:HYPERSPECTRAL_DATA_ROOT = "D:\datasets\data_unmixing-main"
# Or use the archive instead:
$env:HYPERSPECTRAL_ZIP_PATH = "D:\datasets\data_unmixing-main.zip"
streamlit run app.py
```

On the **Run pipeline** page, upload the ZIP directly with the file picker; no
ZIP path is needed. A ZIP upload takes precedence over the optional extracted
directory field. For local runs, environment paths remain supported. The
dataset folder is not included in this repository because it is large and has
its own license. Obtain it from the original dataset source and follow its
terms.

The app's default result mode uses the saved experiment outputs. Choose **Run
EISNMF + CNN** to start a new computation; the app displays stage/epoch progress
and writes updated figures, CSVs, MAT/NumPy outputs, and weights below
`figures/` and `results/`.

## GitHub upload

The project repository is
[tuhinbiswas404076-ai/EISNMF-Hyperspectral-Image-Classification](https://github.com/tuhinbiswas404076-ai/EISNMF-Hyperspectral-Image-Classification).
For changes after cloning it, run these commands from the project directory:

```powershell
git status
git add -A
git status
git commit -m "Describe your update"
git push origin main
```

The `.gitignore` excludes raw datasets, archives, caches, secrets, and the
largest uncompressed arrays. It keeps the three small compatible CNN weights,
the EISNMF outputs required for live held-out inference, compressed reconstructed
cubes, actual CSV results, and generated figures. Check `git status` before
every commit; never commit credentials or private data.

## Streamlit Community Cloud

The app is deployed at the [live demo URL](https://eisnmf-hyperspectral-image-classification-hygdpkrxbpcxwawbmnjy.streamlit.app/)
from the `main` branch, with `app.py` as the entry point and Python 3.12.
No Streamlit secrets are required by the current application.

The Cloud build installed the declared dependencies and started the app. The
home page, Jasper results, unmixing and evaluation views, results gallery, and
download listings were opened successfully. The compatible saved CNN weights
also loaded and displayed the model summary. A Cloud held-out inference attempt
did not return a result during verification; local saved-model inference was
verified against the stored confusion matrices. Full training was not run on
Cloud.

The precomputed results, compressed outputs, and saved weights enable the
results browser and held-out inference without the original datasets. Community
Cloud cannot access a path on your PC, but the **Run pipeline** page accepts a
direct ZIP upload. Full training may still exceed Cloud memory or storage
limits; use a suitably provisioned machine for large runs rather than
committing the raw dataset.

### Troubleshooting

- **TensorFlow installation fails:** use Python 3.12, recreate the virtual
  environment, and install `requirements.txt` with that interpreter.
- **No results appear:** confirm the small CSV and PNG outputs are present in
  the repository and have been pushed.
- **Dataset not found:** upload the dataset ZIP on the **Run pipeline** page,
  or set `HYPERSPECTRAL_DATA_ROOT` / `HYPERSPECTRAL_ZIP_PATH` for local runs.
- **Graphviz message:** Graphviz is optional. The model still trains if the
  `dot` executable is missing; install Graphviz and add its `bin` folder to
  `PATH` only if you want `plot_model`'s PNG.
- **Memory limits:** do not launch the full Urban run on a small cloud instance.
  Use the saved results explorer or run training on a machine with sufficient
  RAM.
- **Saved model inference unavailable:** confirm the matching `.mat` EISNMF
  outputs and `cnn_abundance.weights.h5` file for the selected dataset are
  present. The live inference button evaluates only the deterministic held-out
  split and does not retrain the CNN.

## Local test checklist

- [x] Run `python -m unittest discover -s tests -v`.
- [ ] Install requirements in a clean Python 3.12 environment.
- [x] Run `streamlit run app.py` and verify the project and results pages.
- [ ] Compare the displayed CSV values with the completed-run table above.
- [x] Verify figures, confusion matrices, and downloads in the local app tests.
- [ ] Confirm missing data produces a clear message without starting training.
- [ ] If resources permit, run one dataset and verify its saved CSVs, maps,
      weights, and measured test-time/sample-count fields.
- [x] Deploy from GitHub and verify the Cloud app and results browser.
- [ ] Verify saved-model inference completes on Streamlit Community Cloud.
