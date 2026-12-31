# FederatedBatch

FederatedBatch corrects batch effects in single-cell RNA-seq data by learning
a shared cell embedding across sites. Each site trains a CONCORD encoder and
keeps its expression matrix local. FederatedBatch combines model updates with
FedAvg and uses aggregated statistics for cross-client contrastive learning.

## Installation

The [Conda environment](environment/federatedbatch.yml) uses Python 3.10 and PyTorch 2.1.2.

```bash
git clone https://github.com/peiheng-jia/FederatedBatch.git
cd FederatedBatch
conda env create -f environment/federatedbatch.yml
conda activate federatedbatch
python -m pip install -e .
```

## Quick start

The [CPU example](examples/minimal.py) simulates two clients using synthetic data.
Run it from the repository root.

```bash
python examples/minimal.py
```

Read the cell embeddings from `obsm["X_federatedbatch"]` in
`results/runs/minimal/embedding.h5ad`. Choose a new `--output` directory for each run.

For your own AnnData file, provide unnormalized counts in `X` or `layers["counts"]`
and batch labels in `obs["batch"]`. Use unique cell and gene names, at least two
genes, and at least two batches with eight or more cells each.

```bash
python examples/minimal.py --input counts.h5ad --output results/runs/custom
```

## Data preparation

For the manuscript experiments, download and verify the Pancreas, Immune,
and Lung datasets from [scIB](https://doi.org/10.6084/m9.figshare.12420968)
(3.4 GB total).

```bash
python scripts/prepare/download_data.py --dataset all
python scripts/prepare/prepare_data.py --verify-only --dataset all
```

The experiment scripts handle normalization and gene selection. See the
[data guide](data/README.md) for manual downloads, checksums, and preprocessing.

## Reproducing manuscript results

Follow the [reproduction guide](docs/reproduction.md) to rerun experiments
or redraw figures from saved results. The authors drew Figures 1A and 4A separately.

| Manuscript | Analysis | Data for supplementary tables |
| --- | --- | --- |
| [Figure 1](figures/final/figure1/) | Pancreas benchmark | [S2 · Paired tests](results/final_summaries/figure1/paired_statistics.csv) |
| [Figure 2](figures/final/figure2/) | Cross-client interaction ablation | [S3 · Paired tests](results/final_summaries/figure2/paired_statistics_final.csv) |
| [Figure 3](figures/final/figure3/) | Pancreas, Immune, and Lung benchmarks | [S1 · Summary metrics](results/final_summaries/figure3/summary_statistics.csv) and [S4 · Paired tests](results/final_summaries/figure3/paired_statistics.csv) |
| [Figure 4](figures/final/figure4/) | Leave-one-batch-out evaluation | [S5 · Paired tests](results/final_summaries/figure4/FIGURE4_PAIRED_TESTS.csv) |
| [Figure 5](figures/final/figure5/) | [Privacy and secure computation](analysis/figure5/README.md) | [S6 · Pancreas](analysis/figure5/expected/Table_S6.csv) and [S7 · Lung](analysis/figure5/expected/Table_S7.csv) |

Differential privacy applies to one cell’s contribution to a single cross-client
A/B release with other inputs fixed. The guarantee does not extend to model
updates, the full training run, or all cells from a donor. We evaluate donor-level
reconstruction empirically and test secure computation in a local three-party ABY3 setup.

## Citation

Please cite [FederatedBatch](CITATION.cff) and CONCORD.
Cite FedscGen if you use its baseline.

[Zenodo archive for v0.3.0](https://doi.org/10.5281/zenodo.23694614)

## License

FederatedBatch is available under the [MIT License](LICENSE).
See [third-party notices](THIRD_PARTY_LICENSES.md) for CONCORD and FedscGen.
