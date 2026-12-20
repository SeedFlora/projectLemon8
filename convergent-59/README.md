# Lemon8 service classification

Research data for *Comparing Multilingual Encoders With a TF-IDF Baseline: Pseudo-Label and Human-Checked Evaluation on Indonesian Lemon8 Reviews*.

The original workbook is in the [repository root](../). This directory contains the text-free revision data. Review identifiers refer to store entries. The refresh text is excluded, and edits or deletions may prevent re-collection.

- [Split manifest](data/split_manifest.csv) covers 17,690 unique texts and records hashes, splits, filtering and category assignments.
- [Refresh occurrences](data/refresh_occurrences.csv) maps 4,849 store entries to the manifest.
- [Human labels](data/human_labels.csv) and [model predictions](data/test_predictions.csv) share a row ID for each of the 324 test cases.
- [Codebook](codebook/codebook.md) describes the labels and annotation rules.
- [Configurations and run manifests](configs/) identify the encoders and model revisions. [Results](results/) contains the aggregate analyses.

From this directory, run `python code/release_check/recompute_from_release.py` with NumPy and pandas to verify the reported metrics. The check uses the saved predictions and does not retrain the encoders.
