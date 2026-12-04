"""Streamlit viewer for genuine EISNMF-CNN results and optional full training."""

import hashlib
import io
import os
import tempfile
import zipfile
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.visualization import (
    confusion_matrix_figure,
    dataset_comparison_figure,
    model_architecture_figure,
    per_class_accuracy_figure,
    pipeline_figure,
    test_prediction_map_figure,
    unmixing_metrics_figure,
    unmixing_dataset_comparison_figure,
    vca_initialization_figure,
    training_time_comparison_figure,
)


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DATASET_TAGS = {
    "Jasper Ridge": ("Jasper", None),
    "Samson": ("Samson", None),
    "Urban (4 endmembers)": ("Urban", 4),
}
PLOT_FILES = {
    "00_vca_initialization.png": "VCA initialization versus ground-truth endmembers",
    "01_original_and_groundtruth.png": "False-colour hyperspectral image and ground-truth map",
    "02_endmembers.png": "Ground-truth and EISNMF endmember signatures",
    "03_abundance_maps.png": "Ground-truth and estimated abundance maps",
    "04_reconstruction.png": "Original/reconstructed image and reconstruction error",
    "05_eisnmf_convergence.png": "EISNMF objective and component convergence",
    "06_training_curves.png": "CNN training and validation curves",
    "07_confusion_matrix.png": "Confusion matrices (counts and normalized)",
    "08_per_class_accuracy.png": "Per-class test accuracy",
    "09_classification_map.png": "Ground-truth, prediction, test-error, and split maps",
    "10_cnn_architecture.png": "CNN architecture used for this dataset",
}

st.set_page_config(
    page_title="EISNMF Hyperspectral Classification",
    page_icon="🌈",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _read_csv(path, modified_ns):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def _read_eisnmf_outputs(path, modified_ns):
    from scipy.io import loadmat

    outputs = loadmat(path)
    return (
        outputs["abundance_cube"].astype(np.float32),
        outputs["labels"].astype(np.int32),
    )


@st.cache_resource(show_spinner="Loading saved CNN weights...")
def _load_saved_model(weights_path, modified_ns, patch, abundance_channels, num_classes):
    from src.research_pipeline import build_model

    model = build_model(patch, abundance_channels, num_classes)
    model.load_weights(weights_path)
    return model


def _run_saved_test_inference(tag, n_classes, progress_callback):
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, recall_score

    from src.research_pipeline import (
        BATCH,
        BLOCK,
        MAX_TEST_PER_CLASS,
        MAX_TRAIN_PER_CLASS,
        MAX_VAL_PER_CLASS,
        PATCH,
        SEED,
        block_split,
        extract_patches,
        sample_pixels,
    )

    weights_path = RESULTS / tag / "cnn_abundance.weights.h5"
    outputs_path = RESULTS / tag / "eisnmf_outputs.mat"
    cube, labels = _read_eisnmf_outputs(
        str(outputs_path),
        outputs_path.stat().st_mtime_ns,
    )
    if cube.shape[:2] != labels.shape or cube.shape[2] != n_classes:
        raise ValueError(f"Saved abundance cube and labels are incompatible for {tag}.")

    split_map = block_split(labels.shape, BLOCK, SEED)
    pixels = sample_pixels(
        labels,
        split_map,
        n_classes,
        caps=(MAX_TRAIN_PER_CLASS, MAX_VAL_PER_CLASS, MAX_TEST_PER_CLASS),
        seed=SEED,
    )
    rows, columns, y_true = pixels[2]
    if not len(y_true):
        raise ValueError(f"No held-out test pixels are available for {tag}.")

    model = _load_saved_model(
        str(weights_path),
        weights_path.stat().st_mtime_ns,
        PATCH,
        n_classes,
        n_classes,
    )
    predictions = np.empty(len(y_true), dtype=np.int32)
    batch_size = min(512, max(1, BATCH * 8))
    for start in range(0, len(y_true), batch_size):
        end = min(start + batch_size, len(y_true))
        patches = extract_patches(cube, rows[start:end], columns[start:end], PATCH)
        probabilities = model(patches[..., None], training=False).numpy()
        predictions[start:end] = np.argmax(probabilities, axis=1)
        progress_callback(end / len(y_true), f"Inferred {end:,} of {len(y_true):,} held-out pixels")

    prediction_map = np.zeros_like(labels, dtype=np.int16)
    prediction_map[rows, columns] = predictions + 1
    matrix = confusion_matrix(y_true, predictions, labels=np.arange(n_classes))
    metrics = {
        "OA": 100 * accuracy_score(y_true, predictions),
        "AA": 100 * recall_score(
            y_true,
            predictions,
            labels=np.unique(y_true),
            average="macro",
            zero_division=0,
        ),
        "Kappa": cohen_kappa_score(y_true, predictions),
        "Test pixels": len(y_true),
    }
    return prediction_map, matrix, metrics


def _csv(path):
    if not path.is_file():
        return None
    return _read_csv(str(path), path.stat().st_mtime_ns)


def _show_plot(figure):
    st.pyplot(figure)
    plt.close(figure)


def _show_saved_figure(tag, filename, caption):
    path = FIGURES / tag / filename
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"{filename} is not available for {tag}; rerun that dataset to generate it.")


def _add_download(path, label, key, mime):
    if not path.is_file():
        st.caption(f"Not available: {path.name}")
        return
    size = path.stat().st_size
    if size > 30 * 1024 * 1024:
        st.caption(f"{path.name} is {size / (1024 * 1024):.1f} MB; it is omitted from the web download UI.")
        return
    st.download_button(
        label=label,
        data=path.read_bytes(),
        file_name=path.name,
        mime=mime,
        key=key,
    )


def _render_home(comparison):
    st.title("EISNMF Hyperspectral Image Unmixing and Classification")
    st.markdown(
        "Explore completed experiments or explicitly launch the original "
        "VCA → FCLS → EISNMF → CNN research pipeline."
    )
    st.info(
        "**Precomputed results** are the checked-in notebook outputs. "
        "**Live inference** runs the saved CNN on the deterministic held-out "
        "pixels using the saved abundance cube. **Analyze your own HSI** runs "
        "unmixing on a user-uploaded cube. **Benchmark training** runs only "
        "after submission on the Run pipeline page."
    )
    st.subheader("Objectives and contributions")
    st.markdown(
        "- Estimate material endmembers and abundance maps with the original EISNMF method.\n"
        "- Classify spatial patches of EISNMF abundance maps with the original 3D/2D CNN.\n"
        "- Compare real held-out metrics and inspect the saved figures for three benchmark datasets."
    )
    st.caption(
        "Stack: Python, NumPy, SciPy, scikit-learn, TensorFlow/Keras, Matplotlib, and Streamlit."
    )
    st.subheader("Research workflow")
    figure = pipeline_figure()
    _show_plot(figure)

    st.markdown(
        """
        **Research stages**
        1. Load and normalize the Jasper Ridge, Samson, or Urban hyperspectral data.
        2. Initialize endmembers with VCA and abundances with FCLS.
        3. Estimate endmembers and abundance maps with the notebook's EISNMF
           multiplicative updates and CEM/spatial weighting.
        4. Prepare normalized abundance cubes, spatial blocks, and patches.
        5. Train the original 3D/2D CNN only when requested.
        6. Evaluate against held-out test pixels and inspect the saved outputs.
        """
    )
    if comparison is not None and not comparison.empty:
        st.subheader("Completed experiment records")
        st.dataframe(comparison, hide_index=True, width="stretch")
    else:
        st.info("No completed results CSV was found. Run a dataset from the pipeline page.")
    st.caption(
        "Metrics and figures shown here are loaded from completed runs; the app does "
        "not synthesize demo predictions."
    )


def _render_results(comparison, tag):
    if comparison is None or comparison.empty:
        st.info("No completed comparison table is available yet.")
        return

    rows = comparison[comparison["Dataset"].astype(str) == tag]
    if rows.empty:
        st.info(f"No completed comparison row is available for {tag}.")
        return
    row = rows.iloc[-1]

    st.title(f"{tag} results")
    meta = st.columns(4)
    meta[0].metric("Spatial dimensions", str(row.get("Image", "not recorded")))
    meta[1].metric("Spectral bands", str(row.get("Bands", "not recorded")))
    meta[2].metric("Classes", str(row.get("Materials", "not recorded")))
    meta[3].metric("OA", f"{row['OA %']:.2f}%")
    score = st.columns(3)
    score[0].metric("Average accuracy", f"{row['AA %']:.2f}%")
    score[1].metric("Cohen's Kappa", f"{row['Kappa']:.4f}")
    score[2].metric("EISNMF reference OA", f"{row['EISNMF reference OA %']:.2f}%")

    tabs = st.tabs(
        [
            "Dataset overview",
            "Spectral unmixing",
            "CNN classification",
            "Evaluation dashboard",
            "Results gallery",
            "Download center",
        ]
    )
    with tabs[0]:
        _show_saved_figure(tag, "01_original_and_groundtruth.png", PLOT_FILES["01_original_and_groundtruth.png"])
        if len(comparison) > 1:
            st.subheader("Dataset comparison")
            _show_plot(dataset_comparison_figure(comparison))
            time_figure = training_time_comparison_figure(comparison)
            _show_plot(time_figure)
    with tabs[1]:
        metric_path = RESULTS / tag / "unmixing_metrics.csv"
        metrics = _csv(metric_path)
        if metrics is not None:
            st.subheader("Measured unmixing metrics")
            st.dataframe(metrics, hide_index=True, width="stretch")
            _show_plot(unmixing_metrics_figure(metrics))
        else:
            st.info("Unmixing metric CSV is not available.")
        _show_saved_figure(
            tag,
            "00_vca_initialization.png",
            PLOT_FILES["00_vca_initialization.png"],
        )
        if st.button(
            "Compute VCA initialization comparison from the dataset",
            key=f"vca-{tag}",
        ):
            from src.research_pipeline import find_datasets, load_dataset, match_endmembers, vca

            dataset_name, endmembers = next(
                item for item in DATASET_TAGS.values()
                if f"{item[0]}{item[1] or ''}" == tag
            )
            try:
                root = find_datasets(
                    zip_path=os.environ.get("HYPERSPECTRAL_ZIP_PATH"),
                    data_root=os.environ.get("HYPERSPECTRAL_DATA_ROOT"),
                )
            except FileNotFoundError as error:
                st.error(str(error))
            else:
                dataset = load_dataset(root, dataset_name, endmembers)
                initial = vca(dataset["Y"], len(dataset["names"]), seed=42)
                permutation = match_endmembers(dataset["M_gt"], initial)
                _show_plot(
                    vca_initialization_figure(
                        dataset["M_gt"],
                        initial,
                        dataset["names"],
                        permutation,
                    )
                )
        for filename in (
            "02_endmembers.png",
            "03_abundance_maps.png",
            "04_reconstruction.png",
            "05_eisnmf_convergence.png",
        ):
            _show_saved_figure(tag, filename, PLOT_FILES[filename])
    with tabs[2]:
        st.subheader("CNN architecture")
        _show_plot(
            model_architecture_figure(
                patch=9,
                abundance_channels=int(row["Materials"]),
                num_classes=int(row["Materials"]),
            )
        )
        _show_saved_figure(tag, "06_training_curves.png", PLOT_FILES["06_training_curves.png"])
        metrics_path = RESULTS / tag / "classification_metrics.csv"
        training_metrics = _csv(metrics_path)
        weights_path = RESULTS / tag / "cnn_abundance.weights.h5"
        outputs_path = RESULTS / tag / "eisnmf_outputs.mat"
        if training_metrics is not None:
            st.dataframe(training_metrics, hide_index=True, width="stretch")
            if "Test time (s)" not in training_metrics.columns:
                st.caption("Held-out inference time was not recorded in this earlier notebook run.")
            if "n_train" not in training_metrics.columns:
                st.caption("Training and validation sample counts were not saved in this earlier notebook run.")
        if weights_path.is_file():
            if st.button("Load compatible saved CNN weights", key=f"load-{tag}"):
                model = _load_saved_model(
                    str(weights_path),
                    weights_path.stat().st_mtime_ns,
                    9,
                    int(row["Materials"]),
                    int(row["Materials"]),
                )
                summary_lines = []
                model.summary(print_fn=summary_lines.append)
                st.code("\n".join(summary_lines), language="text")
            if outputs_path.is_file():
                inference_key = (
                    f"saved_test_inference_{tag}_"
                    f"{weights_path.stat().st_mtime_ns}_"
                    f"{outputs_path.stat().st_mtime_ns}"
                )
                inference = None
                if st.button(
                    "Run saved CNN on held-out test pixels",
                    key=f"infer-{tag}",
                ):
                    if inference_key in st.session_state:
                        inference = st.session_state[inference_key]
                        st.info("Showing cached inference for this browser session.")
                    else:
                        progress = st.progress(0.0)
                        status = st.empty()

                        def update_inference_progress(value, message):
                            progress.progress(min(max(float(value), 0.0), 1.0))
                            status.info(message)

                        try:
                            prediction_map, matrix, measured = _run_saved_test_inference(
                                tag,
                                int(row["Materials"]),
                                update_inference_progress,
                            )
                        except (FileNotFoundError, KeyError, OSError, ValueError) as error:
                            st.error(f"Saved-model inference could not run: {error}")
                        else:
                            inference = (prediction_map, matrix, measured)
                            st.session_state[inference_key] = inference
                            st.success("Live inference completed using the saved CNN and abundance cube.")
                if inference is None:
                    inference = st.session_state.get(inference_key)
                if inference is not None:
                    prediction_map, matrix, measured = inference
                    metrics = st.columns(4)
                    metrics[0].metric("Inference OA", f"{measured['OA']:.2f}%")
                    metrics[1].metric("Inference AA", f"{measured['AA']:.2f}%")
                    metrics[2].metric("Inference Kappa", f"{measured['Kappa']:.4f}")
                    metrics[3].metric("Held-out pixels", f"{measured['Test pixels']:,}")
                    per_class = _csv(RESULTS / tag / "per_class_accuracy.csv")
                    class_names = (
                        list(per_class["Class"])
                        if per_class is not None
                        else [f"Class {index + 1}" for index in range(len(matrix))]
                    )
                    matrix_frame = pd.DataFrame(
                        matrix,
                        index=class_names,
                        columns=class_names,
                    )
                    _show_plot(confusion_matrix_figure(matrix_frame))
                    _show_plot(test_prediction_map_figure(prediction_map, class_names))
                    st.caption(
                        "Predictions were recomputed for the deterministic held-out test split; "
                        "the model was not retrained."
                    )
            else:
                st.info("Saved abundance cube/labels are unavailable for live test inference.")
        else:
            st.info("Saved model weights are not present in this deployment.")
    with tabs[3]:
        matrix_path = RESULTS / tag / "confusion_matrix.csv"
        per_class_path = RESULTS / tag / "per_class_accuracy.csv"
        matrix = _csv(matrix_path)
        per_class = _csv(per_class_path)
        if matrix is not None:
            matrix = matrix.set_index(matrix.columns[0])
            left, right = st.columns(2)
            with left:
                _show_plot(confusion_matrix_figure(matrix, normalized=False))
            with right:
                _show_plot(confusion_matrix_figure(matrix, normalized=True))
            st.metric("Held-out test pixels", f"{int(matrix.to_numpy().sum()):,}")
        else:
            st.info("Confusion matrix CSV is not available.")
        if per_class is not None:
            st.dataframe(per_class, hide_index=True, width="stretch")
            _show_plot(per_class_accuracy_figure(per_class))
        _show_saved_figure(tag, "09_classification_map.png", PLOT_FILES["09_classification_map.png"])
        if "EISNMF reference OA %" in row and "OA %" in row:
            baseline = pd.DataFrame(
                {
                    "Method": ["EISNMF abundance argmax", "CNN"],
                    "OA (%)": [row["EISNMF reference OA %"], row["OA %"]],
                }
            )
            st.subheader("Baseline abundance classification versus CNN")
            st.bar_chart(baseline, x="Method", y="OA (%)")
        for comparison_plot, caption in (
            ("dataset_metrics.png", "OA, AA, and Kappa comparison"),
            ("unmixing_metrics.png", "VCA-FCLS and EISNMF metric comparison"),
            ("training_time.png", "Recorded CNN training times"),
        ):
            comparison_path = FIGURES / "comparison" / comparison_plot
            if comparison_path.is_file():
                st.image(str(comparison_path), caption=caption, width="stretch")
        unmixing_tables = [
            _csv(RESULTS / dataset_tag / "unmixing_metrics.csv")
            for dataset_tag in ("Jasper", "Samson", "Urban4")
        ]
        available_unmixing = [table for table in unmixing_tables if table is not None]
        if available_unmixing:
            st.subheader("Cross-dataset unmixing metrics")
            _show_plot(
                unmixing_dataset_comparison_figure(
                    pd.concat(available_unmixing, ignore_index=True)
                )
            )
    with tabs[4]:
        available_plots = [
            filename
            for filename in PLOT_FILES
            if (FIGURES / tag / filename).is_file()
        ]
        if available_plots:
            selected_plot = st.selectbox(
                "Choose an actual saved plot",
                available_plots,
                format_func=lambda filename: PLOT_FILES[filename],
                key=f"gallery-{tag}",
            )
            selected_path = FIGURES / tag / selected_plot
            st.image(
                str(selected_path),
                caption=PLOT_FILES[selected_plot],
                width="stretch",
            )
            _add_download(
                selected_path,
                "Download selected plot",
                f"gallery-{tag}-{selected_plot}",
                "image/png",
            )
        else:
            st.info("No saved research figures are available for this dataset.")
        comparison_gallery = (
            ("dataset_metrics.png", "OA, AA, and Kappa comparison"),
            ("unmixing_metrics.png", "VCA-FCLS and EISNMF metric comparison"),
            ("training_time.png", "Recorded CNN training times"),
        )
        st.subheader("Cross-dataset gallery")
        for filename, caption in comparison_gallery:
            path = FIGURES / "comparison" / filename
            if path.is_file():
                st.image(str(path), caption=caption, width="stretch")
                _add_download(
                    path,
                    f"Download {filename}",
                    f"gallery-comparison-{filename}",
                    "image/png",
                )
    with tabs[5]:
        st.subheader("Download available outputs")
        for filename in (
            "classification_metrics.csv",
            "unmixing_metrics.csv",
            "per_class_accuracy.csv",
            "confusion_matrix.csv",
        ):
            _add_download(
                RESULTS / tag / filename,
                f"Download {filename}",
                f"{tag}-{filename}",
                "text/csv",
            )
        _add_download(
            RESULTS / "all_datasets_comparison.csv",
            "Download all-dataset comparison CSV",
            "all-datasets-comparison",
            "text/csv",
        )
        for filename in PLOT_FILES:
            path = FIGURES / tag / filename
            _add_download(path, f"Download {filename}", f"{tag}-{filename}", "image/png")
        for filename in (
            "dataset_metrics.png",
            "unmixing_metrics.png",
            "training_time.png",
        ):
            _add_download(
                FIGURES / "comparison" / filename,
                f"Download {filename}",
                f"comparison-{filename}",
                "image/png",
            )
        for filename, mime in (
            ("eisnmf_outputs.mat", "application/octet-stream"),
            ("cnn_abundance.weights.h5", "application/octet-stream"),
            ("reconstructed_cube.npz", "application/x-npz"),
        ):
            _add_download(
                RESULTS / tag / filename,
                f"Download {filename}",
                f"{tag}-{filename}",
                mime,
            )


def _render_run_pipeline():
    st.title("Run the research pipeline")
    st.warning(
        "A full run performs EISNMF and CNN training and may take a long time or "
        "exceed Streamlit Cloud memory limits. It will not start until you click Run."
    )
    with st.form("run-pipeline"):
        dataset_label = st.selectbox("Dataset", list(DATASET_TAGS))
        data_root = st.text_input(
            "Dataset directory (optional)",
            value=os.environ.get("HYPERSPECTRAL_DATA_ROOT", ""),
            help="Point this at the extracted data root or its Datasets folder.",
        )
        uploaded_zip = st.file_uploader(
            "Upload dataset ZIP (optional)",
            type=["zip"],
            help="A selected ZIP is used instead of the dataset directory.",
        )
        submitted = st.form_submit_button("Run EISNMF + CNN")

    if not submitted:
        st.caption(
            "Upload the dataset ZIP here, or set HYPERSPECTRAL_DATA_ROOT or "
            "HYPERSPECTRAL_ZIP_PATH in your environment."
        )
        return

    try:
        from src.research_pipeline import find_datasets, run_pipeline
    except ImportError as error:
        st.error(f"Training dependencies could not be imported: {error}")
        return

    dataset_name, endmembers = DATASET_TAGS[dataset_label]
    progress = st.progress(0.0)
    status = st.empty()

    def update_progress(value, message):
        progress.progress(min(max(float(value), 0.0), 1.0))
        status.info(message)

    upload_context = (
        tempfile.TemporaryDirectory(prefix="eisnmf-dataset-")
        if uploaded_zip is not None
        else nullcontext()
    )
    with upload_context as temporary_directory:
        zip_path = os.environ.get("HYPERSPECTRAL_ZIP_PATH")
        extraction_directory = "data_unmixing"
        resolved_data_root = data_root.strip() or None

        if uploaded_zip is not None:
            archive_path = Path(temporary_directory) / "dataset.zip"
            with archive_path.open("wb") as archive:
                archive.write(uploaded_zip.getbuffer())
            zip_path = str(archive_path)
            extraction_directory = str(Path(temporary_directory) / "extracted")
            resolved_data_root = None

        try:
            resolved_root = find_datasets(
                zip_path=zip_path,
                data_root=resolved_data_root,
                extract_to=extraction_directory,
            )
        except FileNotFoundError as error:
            st.error(str(error))
            return
        except zipfile.BadZipFile:
            st.error("The selected file is not a valid ZIP archive.")
            return

        summary = run_pipeline(
            dataset_name,
            endmembers,
            data_root=resolved_root,
            progress_callback=update_progress,
        )
    comparison_path = RESULTS / "all_datasets_comparison.csv"
    comparison = _csv(comparison_path)
    if comparison is None:
        comparison = pd.DataFrame([summary])
    else:
        comparison = comparison[comparison["Dataset"].astype(str) != summary["Dataset"]]
        comparison = pd.concat([comparison, pd.DataFrame([summary])], ignore_index=True)
    comparison.to_csv(comparison_path, index=False)
    st.cache_data.clear()
    st.success(f"Finished {summary['Dataset']}. The saved metrics are actual pipeline outputs.")
    st.json(summary)


def _custom_output_archive(result):
    output = io.BytesIO()
    np.savez_compressed(
        output,
        vca_endmembers=result["vca_endmembers"],
        endmembers=result["endmembers"],
        abundance_cube=result["abundance_cube"],
        reconstructed_cube=result["reconstructed_cube"],
        error_map=result["error_map"],
        relative_reconstruction_error=result["relative_reconstruction_error"],
    )
    return output.getvalue()


def _render_custom_hsi():
    from src.custom_hsi import list_mat_cube_variables, load_custom_cube, run_custom_unmixing

    st.title("Analyze your own hyperspectral cube")
    st.info(
        "Upload a numeric 3D .mat or .npy hyperspectral cube to run VCA, FCLS, "
        "and the original EISNMF updates. This custom-data mode is unmixing-only: "
        "it does not claim CNN classes or accuracy without compatible training labels."
    )
    uploaded_cube = st.file_uploader(
        "Hyperspectral cube (.mat or .npy)",
        type=["mat", "npy"],
        key="custom-hsi-upload",
        help=(
            "The cube must be real, finite, non-negative data. The file limit is "
            "200 MB and the processing limit is 8 million values."
        ),
    )
    if uploaded_cube is None:
        st.caption(
            "Use a hyperspectral cube, not a regular RGB image. Supported array "
            "layout defaults to height × width × bands; select the band axis below."
        )
        return

    variable_name = None
    if Path(uploaded_cube.name).suffix.lower() == ".mat":
        try:
            variables = list_mat_cube_variables(uploaded_cube)
        except (OSError, ValueError, NotImplementedError) as error:
            st.error(f"Could not inspect this MAT file: {error}")
            return
        if not variables:
            st.error("No numeric 3D cube variables were found in this MAT file.")
            return
        variable_name = st.selectbox("Cube variable in MAT file", variables)

    band_axis = st.selectbox(
        "Band axis in uploaded array",
        options=[2, 0, 1],
        format_func=lambda axis: {
            2: "Last axis (height × width × bands)",
            0: "First axis (bands × height × width)",
            1: "Middle axis (height × bands × width)",
        }[axis],
    )
    n_endmembers = st.number_input(
        "Number of endmembers",
        min_value=2,
        max_value=10,
        value=4,
        step=1,
        help="Choose the number of material signatures to estimate.",
    )
    normalize = st.checkbox(
        "Scale the cube maximum to 1",
        value=True,
        help="Disable this only if the cube is already calibrated to the scale you want.",
    )
    lam = st.number_input(
        "EISNMF regularization lambda",
        min_value=0.1,
        max_value=20.0,
        value=3.0,
        step=0.1,
    )
    max_iter = st.slider("Maximum EISNMF iterations", 30, 300, 150, 10)

    file_hash = hashlib.sha256(uploaded_cube.getbuffer()).hexdigest()
    result_key = (
        file_hash,
        variable_name,
        band_axis,
        int(n_endmembers),
        normalize,
        float(lam),
        int(max_iter),
    )
    if st.button("Run VCA + FCLS + EISNMF", type="primary"):
        try:
            cube = load_custom_cube(
                uploaded_cube,
                uploaded_cube.name,
                variable_name=variable_name,
                band_axis=band_axis,
                normalize=normalize,
            )
            with st.spinner("Running the original EISNMF unmixing method..."):
                result = run_custom_unmixing(
                    cube,
                    int(n_endmembers),
                    lam=float(lam),
                    max_iter=int(max_iter),
                )
            band_indices = [
                max(0, min(cube.shape[2] - 1, round((cube.shape[2] - 1) * fraction)))
                for fraction in (0.75, 0.45, 0.15)
            ]
            rgb_channels = []
            for index in band_indices:
                band = cube[:, :, index]
                low, high = np.percentile(band, (2, 98))
                rgb_channels.append(np.clip((band - low) / (high - low + 1e-8), 0, 1))
            st.session_state["custom_hsi_result"] = (
                result_key,
                result,
                np.stack(rgb_channels, axis=-1),
                _custom_output_archive(result),
            )
        except (OSError, ValueError, NotImplementedError, np.linalg.LinAlgError) as error:
            st.error(f"Custom-cube unmixing could not run: {error}")
            return

    saved_result = st.session_state.get("custom_hsi_result")
    if saved_result is None or saved_result[0] != result_key:
        return
    _, result, input_rgb, output_archive = saved_result
    band_indices = [
        max(
            0,
            min(
                result["reconstructed_cube"].shape[2] - 1,
                round((result["reconstructed_cube"].shape[2] - 1) * fraction),
            ),
        )
        for fraction in (0.75, 0.45, 0.15)
    ]

    metrics = st.columns(3)
    metrics[0].metric(
        "Relative reconstruction error",
        f"{result['relative_reconstruction_error']:.5f}",
    )
    metrics[1].metric("EISNMF iterations", result["iterations"])
    metrics[2].metric("Unmixing runtime", f"{result['runtime_seconds']:.1f} s")
    st.caption(
        "Reconstruction error measures spectral fit; it is not classification accuracy. "
        "No ground-truth labels were supplied or used."
    )

    input_column, reconstruction_column = st.columns(2)
    input_column.image(input_rgb, caption="False-colour input preview", width="stretch")
    reconstruction_column.image(
        result["reconstructed_cube"][:, :, [band_indices[0], band_indices[1], band_indices[2]]],
        caption="False-colour EISNMF reconstruction",
        width="stretch",
    )

    abundance_tabs = st.tabs(
        [f"Endmember {index + 1}" for index in range(result["abundance_cube"].shape[2])]
    )
    for index, tab in enumerate(abundance_tabs):
        tab.image(
            result["abundance_cube"][:, :, index],
            caption=f"Estimated abundance for endmember {index + 1}",
            width="stretch",
        )

    endmember_figure, endmember_axis = plt.subplots(figsize=(10, 4))
    for index in range(result["endmembers"].shape[1]):
        endmember_axis.plot(
            result["vca_endmembers"][:, index],
            linestyle=":",
            alpha=0.65,
            label=f"VCA {index + 1}",
        )
        endmember_axis.plot(
            result["endmembers"][:, index],
            label=f"EISNMF {index + 1}",
        )
    endmember_axis.set_xlabel("Band index")
    endmember_axis.set_ylabel("Scaled signal")
    endmember_axis.set_title("VCA initialization and EISNMF endmembers")
    endmember_axis.legend(ncol=2, fontsize="small")
    _show_plot(endmember_figure)

    error_figure, error_axis = plt.subplots(figsize=(6, 4))
    error_image = error_axis.imshow(result["error_map"], cmap="magma")
    error_axis.set_title("Per-pixel relative reconstruction error")
    error_axis.axis("off")
    error_figure.colorbar(error_image, ax=error_axis, fraction=0.046)
    _show_plot(error_figure)

    st.download_button(
        "Download unmixing outputs (.npz)",
        data=output_archive,
        file_name="custom_eisnmf_outputs.npz",
        mime="application/x-npz",
    )


def main():
    st.sidebar.title("EISNMF-CNN")
    comparison = _csv(RESULTS / "all_datasets_comparison.csv")
    page = st.sidebar.radio(
        "Navigate",
        ["Home", "Dataset Explorer", "Analyze your own HSI", "Run pipeline"],
    )

    available_tags = []
    if comparison is not None and "Dataset" in comparison.columns:
        available_tags = comparison["Dataset"].astype(str).tolist()
    labels = {
        "Jasper": "Jasper Ridge",
        "Samson": "Samson",
        "Urban4": "Urban (4 endmembers)",
    }
    if page == "Home":
        _render_home(comparison)
    elif page == "Dataset Explorer":
        if not available_tags:
            st.info("No completed dataset results are available.")
            return
        selected_label = st.sidebar.selectbox(
            "Completed dataset",
            [labels.get(tag, tag) for tag in available_tags],
        )
        tag = next(tag for tag in available_tags if labels.get(tag, tag) == selected_label)
        _render_results(comparison, tag)
    elif page == "Analyze your own HSI":
        _render_custom_hsi()
    else:
        _render_run_pipeline()


if __name__ == "__main__":
    main()
