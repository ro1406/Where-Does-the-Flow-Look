# Where Does the Flow Look?

SEA-RAFT (ECCV 2024) for cardiac motion estimation (ED→ES) on the ACDC dataset, compared with classical and
learned 3D registration baselines, followed by an explainability (XAI) study of which image evidence moves the heart wall.

This README reproduces the whole study: setup → data → training → analysis → XAI figures.

**All commands are run from the repository root, with the virtual environment activated, and are identical on
Windows (PowerShell or cmd) and Linux (bash)** unless two versions are shown. Replace `<ACDC>` with your dataset folder.

## Contents

1. [Requirements](#1-requirements)
2. [Setup](#2-setup)
3. [Data](#3-data)
4. [Check the installation](#4-check-the-installation)
5. [Pilot: single 90/10/50 split](#5-pilot-single-905010-split)
6. [Main experiments: 5-fold cross-validation](#6-main-experiments-5-fold-cross-validation)
7. [XAI study](#7-xai-study)
8. [Training a single model](#8-training-a-single-model)
9. [Optional: SEA-RAFT improvement study](#9-optional-sea-raft-improvement-study)
10. [Running long jobs, resuming, troubleshooting](#10-running-long-jobs-resuming-troubleshooting)
11. [Repository layout](#11-repository-layout)

## 1. Requirements

- Python 3.10–3.12 and git
- An NVIDIA GPU. We used a Quadro RTX 5000 (16 GB, Windows) for everything except FlowReg cross-validation,
  which ran on a Quadro RTX 4000 (8 GB, Linux). CPU is enough for the unit tests and for redrawing figures, not for training.
- About 20 GB of free disk space, plus the dataset
- The [ACDC dataset](https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html), full release **including the testing ground truth**

Approximate run times of the full runs on our GPUs:

| Step | GPU | Time |
|---|---|---|
| Data preparation | none | ~10 min |
| Pilot (section 5.1) | RTX 5000 | ~1 h |
| Single-split baselines (section 5.2) | RTX 5000 | ~13 h |
| CV `main` queue (section 6) | RTX 5000 | ~32 h |
| CV `flowreg` queue (section 6) | RTX 4000 | ~25 h |
| XAI (section 7) | RTX 5000 | ~2 h |

## 2. Setup

```bash
git clone https://github.com/ro1406/Where-Does-the-Flow-Look.git
cd Where-Does-the-Flow-Look
```

Create and activate a virtual environment.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
# if activation is blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install PyTorch **first**, from the CUDA index, then everything else:

```bash
python -m pip install --upgrade pip
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line must print `True` on a GPU machine. `cu118` is what we used on Windows (Linux used PyTorch 2.5.1 with
`cu121`). If your GPU or driver needs a different build, pick one from [pytorch.org](https://pytorch.org/get-started/locally/).
For a CPU-only install use `--index-url https://download.pytorch.org/whl/cpu`.

Download the two pretrained SEA-RAFT checkpoints (~150 MB, from Hugging Face) into `weights/`:

```bash
python download_weights.py
```

The model source code (SEA-RAFT, CorrMLP, FSDiffReg, FlowReg) is already vendored in `third_party/`, with the commit of
each recorded in its `VENDORED_COMMIT.txt`.

## 3. Data

Download and unzip ACDC anywhere. `<ACDC>` is the folder that **directly contains `training/` and `testing/`**
(`ACDC/database` in the official zip):

```
<ACDC>/training/patient001/{Info.cfg, patient001_frame01.nii.gz, patient001_frame01_gt.nii.gz, ..., patient001_4d.nii.gz}
<ACDC>/testing/patient101/...
```

Quote the path if it contains spaces, for example `"D:\data\ACDC\database"` or `~/data/ACDC/database`.

Build the preprocessed cache once (1.5 × 1.5 × 3.15 mm, 128 × 128 × 32, 1–99 percentile intensity normalisation):

```bash
python prepare_data.py --data-root <ACDC> --out searaft_cache
python run_cv.py --queue prepare --cache searaft_cache --data-root <ACDC> --out searaft_out/cv_prepare --ntfy-topic=
```

The first command creates the volumes, the 90/10/50 split and the cine sequences for train/val patients. The second
adds the cine sequences of the remaining patients (needed for cross-validation). Neither needs a GPU.

> **`--ntfy-topic=`** (with nothing after `=`) disables push notifications. To get progress notifications on your phone
> through [ntfy.sh](https://ntfy.sh), use `--ntfy-topic=your-own-topic`. If the flag is omitted, messages go to the
> authors' default topic, so keep it in every `pilot.py`, `run_cv.py` and `xai.py` command.

## 4. Check the installation

Unit tests (CPU, a few minutes):

```bash
python -m pytest tests -q -p no:cacheprovider
```

Every long run below has a **smoke test**: the same code path on a few patients and a few steps. It finds problems
early and prints measured timings and an ETA for the full run. Run the smoke test before each full run.

## 5. Pilot: single 90/10/50 split

Run this before section 6 if you want the single-split results (Table 1b of the analysis). The 5-fold CV in section 6
does not depend on it.

### 5.1 Identity, Farnebäck, VoxelMorph, SEA-RAFT zero-shot and fine-tuned

```bash
# smoke test
python pilot.py --data-root <ACDC> --cache searaft_cache --out searaft_out/smoke --smoke --batch-size 4 --eval-batch-size 8 --ntfy-topic=

# full run
python pilot.py --data-root <ACDC> --cache searaft_cache --out searaft_out/full --batch-size 4 --eval-batch-size 8 --ntfy-topic=
```

> **Expected `STOP` message.** The pilot has a pre-registered control (C3) that requires our VoxelMorph test Dice to lie
> in [70, 80]. Our run scored 80.55, so it ended with `STOP: C3 protocol anchor failed` and exit code 2. Results,
> checkpoints and `summary.md` are still written to `searaft_out/full/`, and the following steps work with them.

### 5.2 CorrMLP, FSDiffReg, FlowReg

Needs the finished `searaft_out/full` from 5.1. `--corrmlp-steps-per-epoch 90` is the budget we used (9,000 steps,
the FlowReg paper's budget; the script default of 1000 is about 11× longer).

```bash
# smoke test
python pilot.py --cache searaft_cache --out searaft_out/baselines_smoke --smoke --stages new --pilot-out searaft_out/full --corrmlp-steps-per-epoch 90 --ntfy-topic=

# full run
python pilot.py --cache searaft_cache --out searaft_out/baselines_timing --stages new --pilot-out searaft_out/full --corrmlp-steps-per-epoch 90 --ntfy-topic=
```

To run one method only, replace `--stages new` with `--stages corrmlp`, `fsdiffreg` or `flowreg`.

## 6. Main experiments: 5-fold cross-validation

All 150 patients, 5 folds stratified by disease group (110 train / 10 val / 30 test per fold). Two files in the
repository fix the experimental setup and should not be edited:

- `folds.json`: the folds we used. A run refuses to start if the cache produces different folds.
- `lambda_grids.json`: the loss weights swept for variants A (`0.01, 0.1, 1`) and B (`0.1, 1, 10`).

| Queue | Trains and evaluates, per fold |
|---|---|
| `main` | CorrMLP, identity, Farnebäck, SEA-RAFT zero-shot, SEA-RAFT fine-tuned (`searaft_ft`), variant A (soft incompressibility, 3 λ), variant B (anti-folding, 3 λ), λ selection (A\*, B\*), VoxelMorph; then the analysis |
| `flowreg` | FlowReg (evaluated with 1, 2 and 10 sampler steps) |

### 6.1 Main queue

```bash
# smoke test (add --single-split-dir searaft_out/baselines_timing if you ran section 5.2)
python run_cv.py --queue main --smoke --cache searaft_cache --out searaft_out/cv_smoke_main --ntfy-topic=

# full run (omit --single-split-dir if you skipped section 5)
python run_cv.py --queue main --cache searaft_cache --out searaft_out/cv_main --single-split-dir searaft_out/baselines_timing --ntfy-topic=
```

### 6.2 FlowReg queue

```bash
# smoke test
python run_cv.py --queue flowreg --smoke --cache searaft_cache --out searaft_out/cv_smoke_flowreg --ntfy-topic=

# full run
python run_cv.py --queue flowreg --cache searaft_cache --out searaft_out/cv_flowreg --ntfy-topic=
```

This can run on a second machine: copy `searaft_cache/` (including `cine_extra/`) into the repository there, run the
queue, then copy `searaft_out/cv_flowreg/` back. Keep `fold*/models/flowreg_best.pt`, which the XAI study needs.

### 6.3 Combined analysis (CPU)

Once both queues have finished:

```bash
python run_cv.py --queue analysis --cache searaft_cache --out searaft_out/cv_main --runs searaft_out/cv_main searaft_out/cv_flowreg --single-split-dir searaft_out/baselines_timing --ntfy-topic=
```

(Omit `--single-split-dir` if you skipped section 5.)

Results are in `searaft_out/cv_main/analysis/`:

| File | Content |
|---|---|
| `summary.md` | all results in one report |
| `table1_main.csv`, `table1b_single_split.csv` | Dice, HD95, folding per method |
| `table2_ablation.csv`, `table3_by_group.csv`, `table3_by_position.csv` | ablation and breakdowns |
| `stats_primary.csv` | paired Wilcoxon tests with Holm correction |
| `ef_summary.csv`, `strain_*.csv` | ejection fraction and strain |
| `fig_*.png` | Pareto, volume curves, Bland–Altman, strain and qualitative figures |

## 7. XAI study

Needs section 6 on your machine: `searaft_out/cv_main` and `searaft_out/cv_flowreg` **with their
`fold*/models/` checkpoints** (trained models and results are not stored in this repository), plus `searaft_cache/`.
Nothing is retrained. Each test patient is explained with the checkpoint of the fold in which they were held out.

```bash
# smoke test: 1 patient, every method and figure
python xai.py --smoke --cache searaft_cache --cv-main searaft_out/cv_main --cv-flowreg searaft_out/cv_flowreg --out searaft_out --fidelity-tol-flowreg 0.005 --ntfy-topic=

# full run: 6 patients
python xai.py --cache searaft_cache --cv-main searaft_out/cv_main --cv-flowreg searaft_out/cv_flowreg --out searaft_out --fidelity-tol-flowreg 0.005 --ntfy-topic=
```

The full run computes Integrated Gradients (SEA-RAFT only), occlusion maps, slice influence (CorrMLP, FlowReg),
SEA-RAFT correlation lookups, iteration trajectories and predicted uncertainty, Jacobian maps, and a model
randomisation sanity check. It then draws the figures.

Outputs are in `searaft_out/xai/` (smoke test: `searaft_out/xai_smoke/`): `summary.md`, CSV tables, raw maps in
`maps/`, and figures (PNG 300 dpi and PDF) in `figures/`.

Redraw the figures from the saved arrays, without a GPU (edit the style in `render_xai_figures.py` first if wanted):

```bash
python render_xai_figures.py --xai searaft_out/xai
```

Before explaining anything, the run recomputes each flow and stops if its Dice differs from the stored result
(fidelity check, tolerance 0.002; 0.005 for FlowReg as set above). Without FlowReg checkpoints, add `--skip-flowreg`.

## 8. Training a single model

The queues above are the way to reproduce the reported numbers. To train one model on the single 90/10/50 split in the
cache (checkpoints and training curves go to `--out`):

| Model | Command |
|---|---|
| SEA-RAFT fine-tune | `python finetune_searaft.py --cache searaft_cache --out searaft_out/single/searaft_ft --scale 3 --batch-size 4` |
| SEA-RAFT variant A | `python finetune_physics.py --cache searaft_cache --out searaft_out/single/searaft_A --variant A --lam 0.1` |
| SEA-RAFT variant B | `python finetune_physics.py --cache searaft_cache --out searaft_out/single/searaft_B --variant B --lam 10` |
| VoxelMorph | `python train_voxelmorph.py --cache searaft_cache --out searaft_out/single/voxelmorph --lam 0.04` |
| CorrMLP | `python train_corrmlp.py --cache searaft_cache --out searaft_out/single/corrmlp --steps-per-epoch 90` |
| FSDiffReg | `python train_fsdiffreg.py --cache searaft_cache --out searaft_out/single/fsdiffreg` |
| FlowReg | `python train_flowreg.py --cache searaft_cache --out searaft_out/single/flowreg` |

Use `--help` on any script for all options.

## 9. Optional: SEA-RAFT improvement study

Single-split study of more inference iterations, 2.5D input, variant B and test-time optimisation. Needs section 5
(5.1 and 5.2). We ran it on an RTX 2060 (6 GB); it lowers the batch size by itself if the GPU runs out of memory.

```bash
python run_cv.py --queue improve --smoke --cache searaft_cache --out searaft_out/improve_smoke --ntfy-topic=
python run_cv.py --queue improve --cache searaft_cache --out searaft_out/improve --ntfy-topic=
```

Output: `improve_summary.md` and `searaft_recipe_suggested.json`. The reported cross-validation uses the **default**
recipe (grayscale input, default iterations, no test-time optimisation), so nothing needs to be copied over.

### Live demo notebook

[demo.ipynb](demo.ipynb) trains SEA-RAFT variant B for a few minutes, runs inference on selected patients, visualises the
predictions and explains them (Integrated Gradients, occlusion, correlation lookup, iteration trajectory, uncertainty).
It needs sections 2 and 3 only.

Before running the notebook, run `python download_weights.py` once (already done if you followed section 2). The notebook
does **not** download anything itself, and the pretrained weights are not stored in this repository.

```bash
python download_weights.py
pip install ipykernel
```

Open the notebook in VS Code (or Jupyter), select the environment from section 2 as the kernel, and run all cells. Settings
such as the patients and the number of training steps are in the first code cell. Fully trained results use a variant-B
checkpoint from `searaft_out/cv_main` or `searaft_out/improve` if present; otherwise the briefly trained model is used.
Figures are saved to `searaft_out/demo/`.

## 10. Running long jobs, resuming, troubleshooting

**Resuming.** Re-run the same command: finished stages or jobs are skipped. In the CV queues and the section 5.2
baselines, interrupted training resumes from the last checkpoint; an interrupted pilot (5.1) stage restarts from its
beginning. Use a new `--out` folder for a clean run.

**Logs.** Each output folder has a `run_log.txt`:

```powershell
Get-Content searaft_out\cv_main\run_log.txt -Wait -Tail 30     # Windows
```
```bash
tail -f searaft_out/cv_main/run_log.txt                         # Linux
```

**Long runs.** On Windows, keep the terminal open and disable sleep (`powercfg /change standby-timeout-ac 0`).
Closing an SSH session to Windows kills the job. On Linux, detach it, for example:

```bash
mkdir -p searaft_out
nohup python run_cv.py --queue main --cache searaft_cache --out searaft_out/cv_main --ntfy-topic= > searaft_out/cv_main_stdout.log 2>&1 &
```

**CUDA out of memory.** For `pilot.py`, halve `--batch-size` / `--eval-batch-size` and re-run. The CV queues and the
XAI run reduce batch sizes automatically.

**Reproducibility.** Seeds and data splits are fixed, but GPU training is not bit-exact across hardware, so expect small
differences from the reported numbers.

## 11. Repository layout

| Path | Purpose |
|---|---|
| `prepare_data.py`, `download_weights.py` | data cache and pretrained weights |
| `pilot.py` | single-split pipeline (sections 5.1, 5.2) |
| `run_cv.py` | cross-validation, analysis and improvement queues |
| `xai.py`, `render_xai_figures.py` | XAI study and its figures |
| `train_*.py`, `finetune_*.py` | per-method training |
| `evaluate.py` | scoring (Dice, HD95, folding, runtime) |
| `demo.ipynb` | live demo: short training, inference, visualisation, XAI |
| `make_synthetic.py` | synthetic ACDC-like data for tests |
| `sa/` | library: warping, metrics, data, model adapters, job queue, statistics, XAI |
| `tests/` | unit tests |
| `folds.json`, `lambda_grids.json` | frozen cross-validation setup |
| `third_party/` | vendored model repositories, with their licences |
| `weights/`, `searaft_cache/`, `searaft_out/` | created locally, not tracked by git |

Conventions: volumes are `(Z, H, W)`. Every method returns a flow `(3, Z, H, W)` = `(dx, dy, dz)` in voxels, predicted
with image1 = ED and image2 = ES, so `warped_ES(x) = ES(x + u(x))`. 2D methods set `dz = 0`.
