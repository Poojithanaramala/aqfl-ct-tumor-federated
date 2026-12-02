# Agentic Quantum Federated Learning for CT Tumor Detection on Non-IID Hospital Data

Code for the paper of the same name (N. Poojitha, S. Ramamoorthy, SRM IST). One script, `run_experiments.py`, produces every number and figure in the paper.

**What it does:** six simulated non-IID hospitals (label skew + image-appearance shift) jointly train a hybrid model (ResNet18 with last block trained -> small head -> 4-qubit variational circuit simulated with PennyLane -> linear output). It compares plain FedAvg with accuracy-weighted FedAvg (FedProx mu = 0.01), against local-only, centralised and fine-tuned ResNet18 baselines, and runs a rule-based monitoring agent (drift threshold 0.75, revert tolerance 0.05) on three new hospitals H7-H9.

## Results (3 seeds, mean +- std, 400-image balanced test set)
| Model | Accuracy (%) |
|---|---|
| Fine-tuned ResNet18 (centralised) | 98.9 +- 0.8 |
| Hybrid, centralised | 97.0 +- 1.6 |
| Hybrid, plain FedAvg | 90.1 +- 4.8 |
| Hybrid, accuracy-weighted FedAvg | 90.6 +- 4.9 (AUC 0.965) |
| Mean of six local-only hybrids | 62.3 +- 4.5 |

Frozen backbone (earlier run, no FedProx): weighted FedAvg 84.1 +- 6.1. The quantum layer is not shown to help (no classical-head control reported). Splits are image-level, not patient-level; the brain data are MRI. Research simulation only, not clinical evidence.

## Data (Kaggle, free)
1. CT Kidney (classes Normal, Tumor): https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone
2. Brain Tumor MRI (no tumor vs glioma/meningioma/pituitary): https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

## Run (Kaggle notebook, GPU T4)
```
pip install pennylane
python run_experiments.py --smoke --out_dir out_smoke          # ~2 min check on synthetic images
python run_experiments.py --kidney_root <kidney folder> --brain_root <brain folder> \
    --seeds 0,1,2 --unfreeze_layer4 --mu 0.01 --out_dir out_l4_3   # ~7-8 min per seed
```
Outputs: `results.json`, `results_macros.tex`, `fig_accuracy.pdf`, `fig_rounds.pdf`, `fig_roc.pdf`. Options: `--head classical` (control), `--bottleneck`, `--rounds`, `--local_epochs`. GPU kernels are not fully deterministic, so reruns can differ by a few tenths of a point.

## Paper
`paper/` holds the LaTeX source (IEEEtran). Numbers come from `results_macros.tex`; upload `paper/` to Overleaf with `IEEEtran.cls` (included in Overleaf by default) and compile `main.tex`.
