# Reproducing Figure 5 and Supplementary Tables S6–S7

[Figure 5](../../figures/final/figure5/Figure5.pdf) shows the Pancreas
attack evaluations, privacy accounting, secure computation time and Lung
donor analysis.

## Verify the bundled results

From the repository root, run the following command with Python 3.12.
It uses only the standard library, writes to a temporary directory and exits
with a nonzero status on a failed check.

```bash
python analysis/figure5/verify.py --repo .
```

The verifier checks file digests, recalculates the numerical labels in A–C
from the original CSVs, reconstructs the inputs for D and S6, and regenerates
the three D–F SVGs and both formatted tables. It checks the paired Lung
summaries against S7. Without `--repo` it skips the parent CSV checks.

| Output | Source and interpretation |
|---|---|
| A | Membership AUROC and accuracy from seven runs per interface. The attack definitions differ by interface. |
| B | MLP reconstruction scores from 210 seed–cell pairs representing 186 distinct Pancreas cells. |
| C | Analytic Gaussian accounting at δ = 10⁻⁵ for one cross-client A/B release with other inputs fixed. |
| D | Three paired wall times for one local A/B interaction. The fold change averages the three paired ratios. |
| E | Reconstruction Pearson r minus the paired other-donor baseline, for cells and donor means. |
| F | Centered cosine similarities of donor mean profiles. Each line joins one donor across noise conditions. |
| [S6](expected/Table_S6.csv) | Pancreas results weighted by training seed or by distinct cell. |
| [S7](expected/Table_S7.csv) | Lung results with equal donor weights, summarized over seven seeds. |

## Redraw and assemble

Run these commands from the repository root. Output goes to `analysis/figure5/build/`.

```bash
python analysis/figure5/plot.py D
python analysis/figure5/plot.py E
python analysis/figure5/plot.py F
python analysis/figure5/tables.py
```

The [expected](expected/) directory contains the six individual SVGs and
two formatted CSVs. A–C are the original vector panels. To replot these data in
the training environment, run `python scripts/render/make_figure5.py`.
The [reproduction guide](../../docs/reproduction.md) describes the experiments. D–F are drawn from the
[reference summaries](reference/). For 600 dpi PNG output, install
`resvg-py==0.5.0` and `Pillow==13.0.0` and add `--png` to a plot command.

For the optional PDF assembly, install ReportLab in the separate analysis
environment and use locally installed Arial regular and bold fonts.
Use `--fonts DIR` to locate the font files if necessary.

```bash
python -m pip install reportlab==4.4.9
python analysis/figure5/assemble.py
```

This step typesets the six reference SVGs into `analysis/figure5/build/Figure5.pdf`.
To assemble updated panels, put all six SVG files with their original names
in one directory and use `--panels DIR`. The layout is specific to these SVGs.
Font versions can affect PDF rendering.

## Recompute the post-training analyses

Use Python 3.12 in an environment separate from the Python 3.10 training
environment. The reference evaluation used CPython 3.12.14, NumPy 2.3.5 and
h5py 3.16.0. All commands below start at the project root.

```bash
python -m pip install -r analysis/figure5/requirements.txt
python analysis/figure5/pancreas.py --repo . --out analysis/figure5/build/run
```

The last command reads `reconstruction_per_cell.csv`, `runtime_benchmark.csv`
and `correctness.csv` in `results/plot_inputs/figure5/`. It recomputes the S6
and D inputs from completed experiments without refitting the Pancreas
decoders or repeating the ABY3 benchmark.

For Lung, obtain the [scIB dataset](../../data/README.md) and the seven native
Figure 3 outputs. The Git repository omits the H5AD and trained representations.
If these outputs are missing, follow the [Figure 3 instructions](../../docs/reproduction.md#figure-3-pancreas-immune-and-lung)
in the **training** environment. Only the preflight and native stages are
needed for this evaluation. The reader expects the following files under
`results/reproduction/figure3/training/native/seed_{seed}/lung/`.

- `features.txt`, `provenance.json`, `partition.json` and `remote_cell_schedule.csv`
- `federatedbatch/final_embedding.npy`, `federatedbatch/clipping_diagnostics.csv` and `federatedbatch/noise_diagnostics.csv`

Return to the **analysis** environment. Use the same output directory for both studies.

```bash
python analysis/figure5/lung.py --repo . --out analysis/figure5/build/run
python analysis/figure5/verify.py --data analysis/figure5/build/run
```

The default input is `data/Lung_atlas_public.h5ad`. Use `--lung PATH` for
another location. Three noise draws run concurrently on CPU. Set
`--workers-per-draw 1` to reduce parallelism. If the original transfer archive
is already available locally, either analysis accepts `--archive PATH` in
place of `--repo .`. This mode checks the archive hash and requires explicit
`--lung PATH` for Lung. The archive is not distributed or required for the
repository workflow.

The additional `--data` check compares all 297 rows in nine CSVs, quality
checks and formatted tables. Numeric comparisons use relative and absolute
tolerances of 10⁻⁹. Retraining the encoder in another environment can change
results. To render those results separately, pass `--data analysis/figure5/build/run`
to the plotting or table command and choose a new directory with `--out`.

## Scope

The [methods](METHODS.md) describe the fixed encoders, donor-held-out
decoder evaluation and noise draws. E–F use a post-training simulation.
The donors were held out from decoder fitting only. These scores provide
empirical evidence about a specific evaluator. The reported privacy budget
applies to one cell contribution in one A/B release with other inputs fixed.
It excludes model updates, the full training process and donor-level privacy.

The new summary files contain no donor or cell identifiers, expression
matrices, model weights or individual predictions. Display ranks refer to
the ordering of plotted scores. The parent project retains the original
benchmark inputs for Figures 1–5.
