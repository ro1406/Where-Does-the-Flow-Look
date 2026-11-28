# searaft_acdc: SEA-RAFT pilot for cardiac motion on ACDC

Pilot: does SEA-RAFT (ECCV 2024) applied slice by slice reach the FlowReg ACDC ES→ED benchmark
level (our own VoxelMorph rerun −1 Dice)? See `RUN_ON_REMOTE.md` for how to run it.

| File | Purpose |
|---|---|
| `pilot.py` | Orchestrator: prepare → unit_tests → identity → farneback → searaft_zs → voxelmorph → searaft_ft → evaluate_test → report. Resumable, `--smoke`, ETA, ntfy, controls C1-C4, pre-registered decision |
| `prepare_data.py` | ACDC → 1.5×1.5×3.15 mm, 128×128×32 (center crop/pad), 1-99 pct intensity, splits 90/10/50 stratified by group, 4D cine for train+val only |
| `make_synthetic.py` | Synthetic ACDC-like dataset (same file layout) for local smoke tests |
| `download_weights.py` | SEA-RAFT checkpoints from Hugging Face (`MemorySlices/<name>`) → `weights/` |
| `evaluate.py` | Scoring engine (Dice, HD95, folding, position/group breakdowns, runtime) |
| `train_voxelmorph.py` | Unsupervised 3D VoxelMorph (protocol anchor) |
| `finetune_searaft.py` | Unsupervised SEA-RAFT fine-tune (photometric + smoothness; incompressibility implemented, off) |
| `sa/` | Library: `warp.py` (single warp used by every method, Jacobians), `metrics.py`, `data.py`, `searaft.py`, `voxelmorph.py`, `losses.py`, `methods.py`, `report.py` |
| `tests/` | pytest unit tests (warping direction, masks, Jacobians, resampling, SEA-RAFT shift recovery) |
| `third_party/SEA-RAFT/` | Vendored, unmodified, commit in `VENDORED_COMMIT.txt` |

Conventions: volumes `(Z,H,W)`. Every method returns a flow `(3,Z,H,W)` = `(dx,dy,dz)` in voxels,
predicted with image1 = ED and image2 = ES, so `warped_ES(x) = ES(x + u(x))`. 2D methods set `dz = 0`.

## Baselines timing run (CorrMLP, FSDiffReg, FlowReg) - added later

| File | Purpose |
|---|---|
| `pilot.py --stages new` | new stages `corrmlp, fsdiffreg, flowreg, w3_proxy, baselines_report` (+ optional `export_old_flows`); the five pilot methods are only read from `--pilot-out` |
| `train_corrmlp.py`, `train_fsdiffreg.py`, `train_flowreg.py` | one adapter + training script per method (official model, loss, hyper-parameters; our cache/splits/augmentation) |
| `sa/baselines.py`, `sa/trainloop.py`, `sa/vendor.py` | adapters/predictors, shared resumable training harness, loaders for the vendored repos |
| `sa/w3.py` | W3 intensity-only myocardium proxy check (CPU) |
| `sa/report_new.py` | summary.md, timing table, 5-fold CV cost projection |
| `third_party/CorrMLP`, `FSDiffReg`, `FlowReg` | vendored official repos (commit + licence notes in `VENDORED_COMMIT.txt`) |
| `RUN_ON_REMOTE_BASELINES.md` | exact commands for the remote machines |

## Final experiments (5-fold CV) and the SEA-RAFT improvement pilot

| File | Role |
|---|---|
| `run_cv.py` | entry point: `--queue improve` (laptop pilot), `prepare`, `main`, `flowreg`, `analysis` |
| `sa/jobq.py` | unattended job queue (atomic jobs in `state.json`, failures never stop the queue, retry at the end, OOM hook, ETA from measured times, machine-labelled ntfy) |
| `sa/folds.py`, `folds.json` | 5 stratified folds over all 150 patients (110/10/30), `CVCache` (+ `cine_extra`), leakage guards |
| `sa/phys_losses.py`, `finetune_physics.py` | variants A (soft incompressibility on the myocardium mask) and B (anti-folding), resumable fine-tune, lambda calibration |
| `sa/searaft_ext.py` | 2.5D input, inference-iteration override, test-time optimisation |
| `sa/recipe.py`, `searaft_recipe.json` | configurable SEA-RAFT recipe read by every SEA-RAFT job at its start |
| `sa/curves.py`, `sa/strain.py`, `sa/stats.py`, `sa/analysis_cv.py` | volume curves, strain, statistics, the analysis stage |
| `sa/improve.py`, `sa/report_improve.py` | the `improve` queue and `improve_summary.md` |
| `RUN_ON_LAPTOP_IMPROVE.md`, `RUN_ON_REMOTE_CV.md` | exact commands |
