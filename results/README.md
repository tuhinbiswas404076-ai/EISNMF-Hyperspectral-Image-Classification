# Research results

The CSV summaries are measured outputs from completed notebook runs. Each
dataset directory also contains its saved EISNMF arrays in `eisnmf_outputs.mat`,
compatible CNN weights, and a compressed reconstructed cube (`.npz`). These
files support held-out inference and downloads in the Streamlit application
without requiring the source datasets.

The `source_maps/` subfolders contain five saved ground-truth label maps:
Jasper Ridge, Samson, and Urban's 4-, 5-, and 6-endmember variants. They are
small label arrays, not hyperspectral spectral cubes.

Raw hyperspectral datasets and the largest uncompressed NumPy cubes remain
excluded. A full-pipeline run can regenerate the results from source datasets.
