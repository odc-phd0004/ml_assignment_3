# ML Assignment 3 – MLPs, CNNs, Autoencoders, SVMs and Clustering on CIFAR10

Set `ROLL_NO` in `common.py` first. The 45k/5k stratified split is seeded with the digits of the
roll number and saved to `outputs/split/split_seed<seed>.npz`; every script reuses it.

## Setup
```
conda env create -f environment.yml
conda activate ml_a3
```
CIFAR10 is downloaded to `./data` on the first run.

## Reproduce
Run in this order (Q2 and Q3 reuse the Q1 CNN/MLP, Q4 reuses the Q3 autoencoder):
```
mkdir -p logs
python q1.py | tee logs/q1.log
python q2.py | tee logs/q2.log
python q3.py | tee logs/q3.log
python q4.py | tee logs/q4.log
```
`--quick` runs 2 epochs on small slices and writes to `outputs_quick/` (only for checking the code).
Use `python -u q1.py | tee logs/q1.log` so the log is not buffered.

## Files
| file | content |
|---|---|
| `common.py` | roll-number seed, global train/val/test data, MLP, CNN, autoencoder, training and evaluation helpers |
| `q1.py` | Q1(a) MLP vs regularized MLP vs CNN, Q1(b) noisy-label memorization |
| `q2.py` | Q2 clean / pixel-permuted / patch-shuffled, confidence + error analysis |
| `q3.py` | Q3(a) bottleneck sweep, Q3(b) denoising AE, Q3(c) linear probes |
| `q4.py` | Q4(a) SVM C x kernel sweep, Q4(b) hard pairs, Q4(c) clustering |

## Reused components
| component | introduced in | reused in |
|---|---|---|
| models `mlp`, `cnn` (checkpoints `outputs/ckpt/mlp.pt`, `cnn.pt`) | Q1(a) | Q2(a) clean condition, Q3(b) fixed classifier |
| training protocol (`fit_with_lr_grid`) | Q1(a) | Q2 (all conditions) |
| clean autoencoders `ae32/ae128/ae512` | Q3(a) | Q3(b) baseline, Q3(c), Q4 representation |
| denoising autoencoder | Q3(b) | Q3(c) |

## Outputs
Everything is written under `outputs/`: `q*/` hold the result JSON/CSV files and figures,
`ckpt/` holds the trained models, `q2/pixel_permutation.npy` is the permutation used in Q2(b),
`q4/svm_subset_idx.npy` is the fixed 10k SVM training subset (indices into the 45k train split).

## Report
CVPR two-column template in `report/`. After the four scripts have finished:
```
python report/fill_report.py          # reads outputs/, writes report/gen/
cd report && latexmk -pdf main.tex
```
Fill in name, roll number, repository link and commit hash at the top of `report/main.tex`.
Every number, table, figure and result-dependent sentence comes from `outputs/`:
`fill_report.py` writes the tables and numbers, and `verdicts.py` turns them into the
conclusion sentences using the decision rules stated in the report. Re-running the scripts
and then `fill_report.py` keeps the whole report in sync with the code.
