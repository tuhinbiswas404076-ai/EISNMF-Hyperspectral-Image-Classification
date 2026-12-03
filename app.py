"""Streamlit viewer for genuine EISNMF-CNN results and optional full training."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.visualization import (
    confusion_matrix_figure,
    dataset_comparison_figure,
    model_architecture_figure,
    per_class_accuracy_figure,
    pipeline_figure,
    unmixing_metrics_figure,
    vca_initialization_figure,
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
    "01_original_and_groundtruth.png": "False-colour hyperspectral image and ground-truth map",
    "02_endmembers.png": "Ground-truth and EISNMF endmember signatures",
    "03_abundance_maps.png": "Ground-truth and estimated abundance maps",
    "04_reconstruction.png": "Original/reconstructed image and reconstruction error",
    "05_eisnmf_convergence.png": "EISNMF objective and component convergence",
    "06_training_curves.png": "CNN training and validation curves",
    "07_confusion_matrix.png": "Confusion matrices (counts and normalized)",
    "08_per_class_accuracy.png": "Per-class test accuracy",
    "09_classification_map.png": "Ground-truth, prediction, test-error, and split maps",
}

st.set_page_config(
    page_title="EISNMF Hyperspectral Classification",
    page_icon="🌈",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _read_csv(path, modified_ns):
    return pd.read_csv(path)


@st.cache_resource(show_spinner="Loading saved CNN weights...")
def _load_saved_model(weights_path, modified_ns, patch, abundance_channels, num_classes):
    from src.research_pipeline import build_model

    model = build_model(patch, abundance_channels, num_classes)
    model.load_weights(weights_path)
    return model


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

    tabs = st.tabs(["Overview", "Unmixing", "CNN", "Evaluation", "Downloads"])
    with tabs[0]:
        _show_saved_figure(tag, "01_original_and_groundtruth.png", PLOT_FILES["01_original_and_groundtruth.png"])
        if len(comparison) > 1:
            st.subheader("Dataset comparison")
            _show_plot(dataset_comparison_figure(comparison))
    with tabs[1]:
        metric_path = RESULTS / tag / "unmixing_metrics.csv"
        metrics = _csv(metric_path)
        if metrics is not None:
            st.subheader("Measured unmixing metrics")
            st.dataframe(metrics, hide_index=True, width="stretch")
            _show_plot(unmixing_metrics_figure(metrics))
        else:
            st.info("Unmixing metric CSV is not available.")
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
    with tabs[4]:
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
        for filename in PLOT_FILES:
            path = FIGURES / tag / filename
            _add_download(path, f"Download {filename}", f"{tag}-{filename}", "image/png")
        for filename, mime in (
            ("eisnmf_outputs.mat", "application/octet-stream"),
            ("cnn_abundance.weights.h5", "application/octet-stream"),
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
        zip_path = st.text_input(
            "Dataset ZIP path (optional)",
            value=os.environ.get("HYPERSPECTRAL_ZIP_PATH", ""),
        )
        submitted = st.form_submit_button("Run EISNMF + CNN")

    if not submitted:
        st.caption(
            "Alternatively set HYPERSPECTRAL_DATA_ROOT or HYPERSPECTRAL_ZIP_PATH "
            "in your environment before starting the app."
        )
        return

    try:
        from src.research_pipeline import find_datasets, run_pipeline
    except ImportError as error:
        st.error(f"Training dependencies could not be imported: {error}")
        return

    try:
        resolved_root = find_datasets(
            zip_path=zip_path.strip() or None,
            data_root=data_root.strip() or None,
        )
    except FileNotFoundError as error:
        st.error(str(error))
        return

    dataset_name, endmembers = DATASET_TAGS[dataset_label]
    progress = st.progress(0.0)
    status = st.empty()

    def update_progress(value, message):
        progress.progress(min(max(float(value), 0.0), 1.0))
        status.info(message)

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


def main():
    st.sidebar.title("EISNMF-CNN")
    comparison = _csv(RESULTS / "all_datasets_comparison.csv")
    page = st.sidebar.radio(
        "Navigate",
        ["Project overview", "Results explorer", "Run pipeline"],
    )

    available_tags = []
    if comparison is not None and "Dataset" in comparison.columns:
        available_tags = comparison["Dataset"].astype(str).tolist()
    labels = {
        "Jasper": "Jasper Ridge",
        "Samson": "Samson",
        "Urban4": "Urban (4 endmembers)",
    }
    if page == "Project overview":
        _render_home(comparison)
    elif page == "Results explorer":
        if not available_tags:
            st.info("No completed dataset results are available.")
            return
        selected_label = st.sidebar.selectbox(
            "Completed dataset",
            [labels.get(tag, tag) for tag in available_tags],
        )
        tag = next(tag for tag in available_tags if labels.get(tag, tag) == selected_label)
        _render_results(comparison, tag)
    else:
        _render_run_pipeline()


if __name__ == "__main__":
    main()
