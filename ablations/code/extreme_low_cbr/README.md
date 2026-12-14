# CelebA variable-rate MASCN (H200, GPUs 1--7, live validation)

## Goal
A **new experiment**, not a continuation or an exact replication of the earlier fixed-rate paper implementation. The source-derived MASCN encoder/decoder and WGAN-GP training objective are retained; the fixed bottleneck is replaced by a nested, rate/SNR-conditioned channel. Prior runs and checkpoints are not touched. The precise previous PADC/PDCA sampling implementation and the actual seven-arm validation results were not supplied; the defaults below are hypotheses, not an empirically established ranking.

## Start here
Upload and unzip this package in the existing project. Use the existing CUDA-compatible PyTorch/torchvision environment (do not reinstall CUDA or PyTorch). `pip install -r CelebA_VariableRate_H200/requirements.txt` installs only small dependencies. Point `--data` at the existing official CelebA directory containing `list_attr_celeba.txt` and `img_align_celeba.zip` or the extracted aligned JPEG directory. Full profile requires all 202,599 original images. No download needed. The previous run folders are not modified.

```bash
unzip CelebA_VariableRate_H200.zip
python -m pip install -r CelebA_VariableRate_H200/requirements.txt
find . -name list_attr_celeba.txt
# Launch with a short STOP milestone while preserving the FULL planned schedule:
nohup python -u CelebA_VariableRate_H200/launch_variable.py \
  --data /actual/path/CelebA \
  --out runs/celeba_h200_variable_lowrate_v1 \
  --gpus 1,2,3,4,5,6,7 --batch 64 --steps 400000 \
  --precision fp32 --stage all --until-step 25000 \
  > variable_7gpu.log 2>&1 &
```
`--until-step 25000` means stop at 25,000 D / 5,000 G updates for each MASCN, not reduce the planned training horizon. It also stops each GPU7 baseline subtask at the indicated update count. The same LR, sampling, and task curriculum schedule applies when resumed. Initial two independent 15-epoch classifiers are trained on GPUs 1/2; the other GPUs start after they finish. The launcher maps physical indices to GPU UUIDs and refuses occupied requested GPUs by default. It never kills old jobs. GPU 0 is excluded. For a fresh run, choose an empty output path.

Resume after inspecting results (do not launch concurrently with the old process):
```bash
nohup python -u CelebA_VariableRate_H200/launch_variable.py \
  --out runs/celeba_h200_variable_lowrate_v1 --gpus 1,2,3,4,5,6,7 \
  --stage all --until-step 100000 > variable_resume100k.log 2>&1 &
# Then, optionally, 200000, 250000, 300000. For complete training + final evaluation:
nohup python -u CelebA_VariableRate_H200/launch_variable.py \
  --out runs/celeba_h200_variable_lowrate_v1 --gpus 1,2,3,4,5,6,7 \
  --stage all > variable_resume_full.log 2>&1 &
```
Omitting `--until-step` finishes the 400k planned training, then evaluates the independent final test set. Omit `--data` when resuming; the immutable original config is loaded. Changing architecture, loss arms, planned schedule, rate sampler, or batch size requires a new run directory. `--stage train` supports GPU subsets and stops after training/validation; `--stage evaluate` evaluates finished tasks; `--stage report` produces final plots, refusing incomplete evaluations unless `--partial` is supplied. `--stage all` requires all seven GPUs. `--profile pilot` exists only for reduced-width code checks and is not scientific evidence (use small budgets, adjust task-start/task-ramp); full profile has full data and requires >=250k planned D updates and >=15 classifier epochs.

## Experimental design

| GPU | Model | Seed |
|---|---|---|
| 1,2,3 | `03_no_task` (domain classification remains; pragmatic weight zero) | paired 1,2,3 |
| 4,5,6 | `06_frozen_curriculum` (domain classification remains; independent frozen teacher) | paired 1,2,3 |
| 7 | Newly trained MDAN + adaptive reconstruction codec; same codec without DA | 1 |

The two selected arms are provisional; `--arm-a` and `--arm-b` accept the seven original loss-strategy names. Defaults: `03_no_task` and `06_frozen_curriculum`. For the frozen curriculum, teacher weight is zero until D step 100k, ramps linearly to .05 by 200k, then stays .05. Teacher weights are frozen but the generated-image gradient is NOT detached. The independent evaluator uses a different training seed and never enters generator optimization. Both classifiers use only the training split and choose best validation balanced accuracy. The 3 seeds are paired across arms: same initialization, data order/augmentation, target shuffle, channel conditions/noise at each step. No inference-based selection of the best seed. `--gpu7 original` replaces the new separation baseline with a single original joint-loss control (new variable-rate architecture, NOT original fixed-rate architecture). All methods share per-image InstanceNorm for training and evaluation, a deliberate change from the upstream running-stat implementation. This prevents a train/eval statistics mismatch; it is not proof that normalization caused previous failures.

**Budget:** default 400,000 D updates and 80,000 G updates per MASCN (D:G=5:1), batch 64, about 129 passes through the 198,599-image train split. Validation/test 2,000 each, fixed disjoint seeded split. Data cache is 9.27 GiB uint8 for all images, optionally cached on each GPU if enough VRAM; conversion to float happens per batch. Learning rate 1e-4 for first half of planned updates, decays linearly to 1e-5 at the end (deliberate extended schedule, not paper's exact 20-epoch schedule). `fp32` uses TF32 acceleration on compatible GPUs, `bf16` is optional and a separate run (gradient penalty and channel math in FP32). Baseline MDAN trains for 400k D/80k G; the codec for 400k optimizer updates. GPU7 runs them sequentially, so overall completion need not match the six adaptive workers. The new shared pooled-data codec has the same adaptive architecture and channel budget as MASCN, MSE training, zero target condition; it is not the paper's missing original domain-specific DeepJSCC-V weights. Other prior paper baselines are not retrained in this new experiment. No guarantee of accuracy or convergence.

## Actual rate and SNR
Input 128x128 RGB, source scalar count 49,152. Encoder output 48x32x32 real tensor. Space-to-depth rearranges to 192 planes of size 16x16; the active prefix is k planes. Inactive planes are not transmitted and get no channel noise; decoder gets zero-padded receiver representation. Real coordinates = 256k, complex channel uses = 128k; CBR = k/384 (one complex symbol per two real coordinates). This is dimension accounting, not a digital bitstream, and excludes rate/SNR/target metadata. No claims about latency savings merely from masked dense computation.

```
k = 1, 2, 4, 8, 16, 24, 36, 48, 64, 96, 132, 172
CBR = 0.002604, 0.005208, 0.010417, 0.020833, 0.041667, 0.0625,
      0.09375, 0.125, 0.166667, 0.25, 0.34375, 0.447917
```
Original nominal `CR=0.1` in face MASCN used `int(48*.1)=4` channels, actual complex CBR 0.041667. New min CBR 0.002604 uses 16x fewer complex coordinates than that setting. The unit is the actual complex channel-use ratio, not the old nominal `CR`; a nominal-equivalent table (k/192) is also exported. All AF blocks receive both SNR and log-rate conditions. Transmit power normalized over active coordinates only; per-image i.i.d. noise only on active prefix. Default `--noise-convention repo` keeps original real-coordinate variance `2*10^(-SNR/10)` (real-coordinate SNR nominal minus 3 dB); `physical` uses variance `10^(-SNR/10)` and requires a new run. Do not compare the two as identical SNRs.

Each training batch uses independently permuted randomized stratified draws for rate and SNR (not a fixed CR per model). Default `low_focus`: 60% probability on k<=24 (CBR<=.0625), 40% on the rest, equal probability within each tier; `--sampling uniform` makes all discrete rates equally probable. SNR uniform over integer 0..27 dB by default. Optional `--snr-policy curriculum` starts minimum SNR at 18 and lowers it to zero by 25% of the planned updates. To isolate task-loss effects do not switch SNR policies across the two arms. All conditions are recorded in `rate_sampling_counts.csv`, `snr_sampling_counts.csv`. This is a new PADC-inspired sampling scheme, not a claim to reproduce its exact code.

## Monitoring while running
Every worker has its own log, progress JSON, and plots. No need to wait for final training. Early checks at 0, 100, 250, 500, 1,000 D steps; first **full CBR x SNR sweep at 5,000 D**; anchor checks each 10,000; full sweeps at every 25,000, 100k/200k/250k/300k/400k, and a requested pause. Anchor checks use 4 representative rates at 3/18 dB; full checks use all 12 rates and 3/10/18 dB. Both use the same fixed balanced validation subset (up to 16/group, 112 total), one channel draw; full sweep includes pretrained LPIPS if enabled. This is a diagnostic subset, not a substitute for the final test accuracy. `--live-per-group`, `--live-interval`, `--sweep-interval` configurable on creation. All image previews use the same 2 validation images, with original / black hair / blond hair / gender / age / identity. Figures save automatically during training; monitor before and after checkpoint so an interruption can resume from that step.

```bash
tail -f variable_7gpu.log
# Example GPU worker log:
tail -f runs/celeba_h200_variable_lowrate_v1/logs/gpu1_train.log
# CPU-only progress with D/G counts, measured train it/s, and rough ETA:
python CelebA_VariableRate_H200/launch_variable.py --out runs/celeba_h200_variable_lowrate_v1 --stage status
# CPU-only intermediate common-step report. Safe during training:
python CelebA_VariableRate_H200/launch_variable.py --out runs/celeba_h200_variable_lowrate_v1 --stage live-report
```

Per-task files in `models/<job>/mascn/` (GPU7: `mdan/`, `codec/`):
- `progress.json`: phase, D/optimizer and G steps, epoch-equivalent, observed train steps/s, training/validation/checkpoint durations, estimated remaining train hours and approximate overhead-adjusted hours. Per task, not whole-machine ETA; final full-test evaluation, startup and GPU7 sequential work are excluded. Speed and timing may change with task curriculum/GPU load.
- `validation.csv`, `validation_samples.json`, `train_loss.csv`, `rate_sampling_counts.csv`, `snr_sampling_counts.csv`
- `live_figures/learning_latest.png`, `rate_accuracy_latest.png`, `rate_quality_latest.png`; step-stamped full-sweep plots. Quick checks update learning curve and preview; full-sweep rate plots retain most recent full checkpoint.
- `previews/stepNNNNNNN_uNNN_snr3.png`
- `latest.pt` (optimizer/model/history/step), `milestone_*.pt`, `final.pt` only after planned full completion, `COMPLETE.json`. New experiment directories only.

Root `live_figures/` from `--stage live-report`: learning curves, `Fig6_accuracy_pct_log.png`, changed-only/preservation, CR-PSNR/SSIM/LPIPS at common completed validation step, `common_step_summary.csv`, `common_step_manifest.json` identifies included/missing seeds. If no full sweep completed, only early training plots are available. Final test curves are separate.

## Final evaluation
Full 2,000-image held-out test plus balanced seven-group subset from same test IDs. 12 rates x 3 SNR x 3 independent AWGN draws; all four requested attributes and identity. Scores averaged per seed before mean and SD across training seeds. No pooled independent n from noise repeats. Report changed-only accuracy and other-attribute preservation, plus PSNR/SSIM/LPIPS only for paired identity reconstruction. `paper_figures/`: paper-style 4x3 accuracy curves, both linear and log CBR, changed-only/preservation, quality curves and fixed held-out image grids for every evaluated anchor/SNR, all seed and primary seed1 examples, CSVs and manifest. Final result ZIP excludes weights and raw data. Incomplete runs do not fabricate curves. The user must inspect generated faces, accuracy, and RD curves before deciding whether to extend or change model design.

## Validation boundary
CPU tests use tiny artificial images, two rate units and reduced-width models. They test active coordinate count/power/noise/gradients, classifier separation, paired seeds, full pipeline, resume, validation and plotting, final inference, and strict report completeness. Real CelebA, H200 VRAM/speed, official LPIPS weights, and real convergence are not verified in the preparation environment. Full GPU run requires sufficient disk and available H200s.
