# MA-DeepSC / PADC-style Direct Constellation Joint Fine-tuning (H200)

## What this experiment is

This is a new, separate finite-alphabet JSCC experiment starting from the existing CelebA Reconstruction-first MASCN (280,000 generator updates, seed 1). It removes the old 4-bit-per-real scalar quantizer and bits-to-QPSK expansion. Each active complex latent maps to one finite-alphabet point and consumes exactly one complex channel use. There is no LDPC, FEC, CRC, ARQ, header, pilot or framing in the data path. The reference is the user's `PADC-Sionna-main.zip`, especially `src/padc_final_neural.py`: `normalized_points`, `split_points`, `bit_labels`, `llr_symbol_mean`, `PaperLink.symbols/receive/forward`, `expanded_demapper_from64`, `optimizer_for`, `calibration_grid`, `interp_scale`, `train_arm`. The PADC code is not run on CelebA directly; its finite-alphabet link formulas and fine-tuning strategy are adapted to the existing MASCN interface. The source PADC uses 120 epochs on CIFAR10; this package uses a separate update budget for CelebA transfer and must NOT be called PADC FT120. The original JSAC loss-reproduction claims do not apply to this new variant.

## Six physical GPUs

| GPU | Job | Modulation / receiver | Trainable during joint fit |
|---|---|---|---|
| 2 | analog_joint | Continuous complex symbols | Native encoder/decoder/conditioning |
| 3 | q16_neural | 16 points, 4 LLRs | Native backbone, points, neural RX |
| 4 | q64_neural | 64 points, 6 LLRs | Same |
| 5 | q128_neural | 128 points, 7 LLRs | Same |
| 6 | q256_neural | 256 points, 8 LLRs | Same |
| 7 | q64_app | 64 points, exact symbol APP mean under uniform prior | Native backbone, points |

All start from the exact same Reconstruction-first checkpoint; no discriminator/task classifier retraining. GPU2 supplies matched-update analog control and also evaluates the original frozen analog model. GPU4 additionally evaluates its selected model with an analytical APP receiver substituted at inference (cross_app). GPU7 starts from the SAME 64-point constellation as GPU4, then trains its own points/backbone. The APP receiver uses exact symbol posterior mean under a uniform prior, not a neural bit LLR product approximation. Jointly trained GPU4 vs GPU7 is a system comparison; cross_app shares the learned weights but changes the receiver and tests zero-shot receiver substitution. Neither comparison isolates all possible effects of learned priors/calibration. No new independent training seed is included.

## Source paths / provenance

Run from `~/sclee/JSAC` in the already-working `.venv-sionna` (Sionna 2.2.0). Do not modify or delete these old files:

- `CelebA_ReconstructionFirst_H200/` with rf_train.py, rf_data.py, rf_eval.py, rf_models.py
- `runs/celeba_h200_reconstruction_first_v1/` with config.json, 01_rec_seed1/final.pt, classifiers/evaluator/best.pt and original cache
- `MADeepSC_Sionna_H200/` with phy_channels.py and its original dependencies
- `runs/celeba_sionna_transfer_v1/` with config.json, digital_phy/m4/final.pt, digital_phy/m6/final.pt and COMPLETE.json files

The prior Uncoded/SoftCliff outputs are not inputs. Exact native/PHY checkpoint and cache READY hashes are pinned to the previously supplied completed digital experiment manifest. Module source/config hashes are captured on first run and checked on resume; source hashes of unavailable local modules were not independently recovered here. The package expects the existing `rf_train.load_model`, `rf_train.setup`, `rf_eval.evaluate`, `rf_data.Cache`, `phy_channels.Adapted`, `pack`, `unpack`, and `setup_sionna` interfaces used in earlier successful runs. The server preflight checks these rather than silently replacing a model. `--source-code`, `--source-run`, `--phy-code`, `--phy-run` allow relocated exact sources on a NEW output directory. Never overwrite source directories. CPU-only test here uses mocks; actual integration and GPU behavior must pass real server preflight.

## Finite-alphabet link and gradients

The old native latent I/Q normalization and packing is retained. The existing analog complex symbol convention has energy 2; divide by sqrt(2) before the new unit-power Sionna channel and multiply by sqrt(2) before native decoding. Each active complex value z is mapped to the nearest centered, uniformly unit-energy constellation point p_j. The forward signal is hard nearest neighbor. The training surrogate is `hard - soft.detach() + soft`, with soft = sum_j softmax(-|z-p_j|^2/tau)*p_j. This is the PADC soft straight-through method, not an exact derivative of argmin. Sionna AWGN acts on the calibrated complex symbol. Neural receiver uses the tutorial-inspired 3->128->128->log2(M) architecture (I, Q, log10(no)), initialized from the user's previously trained m4 or m6 PHY. Q128 and Q256 use recursive splitting of the m6 points, preserve parent label bits, copy the first six output rows and zero the new child rows. Their receivers first warm up for 3000 random-symbol BCE updates over uniform Es/N0 [-6,27] (fixed points, no images). Q16 and Q64 use existing weights without extra warmup. During joint fit no transport detach/no_grad blocks the image gradients; only the hard nearest index and bit labels are nondifferentiable. Chunked checkpoint recomputation bounds pairwise distance/posterior memory. No error-free oracle bit information at receiver.

Neural soft reconstruction uses product-of-bit-marginals, efficiently written as softmax(LLR @ labels.T) @ points. This is the same approximation as the PADC code, not an exact symbol posterior. APP uses softmax(-distance/no) @ points. The receiver knows the selected rate/SNR and the public training-derived scale lookup, not image-specific hidden scaling. For each rate and six SNR anchors, calibrate on a fixed TRAIN-only 32-image sample with identity and permuted-attribute inputs; linear interpolate between SNR anchors. Update grid at milestones; save it alongside checkpoints and CSVs. Both the transmitted signal and receiver noise variance account for the scale. The calibration targets unit average TX energy but actual test-image or target-dependent energy may differ, especially as the constellation/encoder change. Report `tx_energy` per condition and inspect it before attributing improvements to algorithms. No per-image scale or oracle power side information is sent. Analog uses its original per-image normalization; rate/SNR are assumed known as in prior experiments.

## Learning and evaluation

- Default 40,000 joint optimizer updates PER GPU, batch 16 (640,000 identity training presentations per arm, plus edit pass every fourth update). This is a proposed transfer budget, NOT a convergence guarantee or epoch count. Use `--steps 80000` on the initial launch if desired; immutable thereafter. Default GPU data cache enabled; `--no-gpu-cache` on new run if memory constrained. `--chunk 4096` is max flattened complex symbols per quantization/RX chunk, `--batch 8` and/or `--chunk 2048` are possible initial lower-memory settings. Six jobs need enough host RAM and local disk for six data caches and checkpoints. No wall-clock estimate before actual throughput.
- PADC learning rates: native encoder 7e-6, decoder and other native conditioning parameters 1.5e-5, constellation 3e-5, neural demapper 1e-5; Adam, gradient clip 1.0. Tau decays geometrically 0.45 to 0.09. Power regularizer weight .05; bit BCE .001 on SAME noisy draw for neural arms. Image loss uses the existing Reconstruction-first loss_rec (MSE/L1/LPIPS); every fourth update accumulates clean original-model edit distillation (L1+LPIPS, weight 1.0) on a separate edit draw before the single optimizer update. No classification/task loss or GAN retraining. All six arms share the same sampled train image IDs/rates/SNR per step; stochastic module or channel implementations can differ, so do not claim perfectly paired training draws without verification.
- Uniform within SNR strata: 35% [-6,0], 30% [0,3], 35% [3,27]. 50% from units 1/2/4/8/16 and 50% from 24/36/48/64/96/132/172; uniform within each subset. One rate and SNR per batch. Twelve rates are the previously trained native rates. Actual CBR = active complex symbols / 49152 = u/384. Minimum 0.002604, maximum 0.447917. Q16/64/128/256 carry different alphabet sizes but exactly the same number of channel uses, not equal bits per symbol. Fixed M per job; no modulation switching.
- Validation at step 0 (after any expanded-head warmup), 250,500,1000,2000,5000,10000,20000,30000,40000, then every additional 10000 and at final target. 3 rates u=1,16,132 x 7 SNRs [-6,-3,0,3,10,18,27], balanced 8 images/group (up to 56), identity + four edit tasks. Recalibrate train-only. Selection on validation only: maximize mean PSNR + 10*SSIM - 10*LPIPS while high-SNR mean PSNR is no more than 0.5 dB below own step0 and macro changed-only accuracy no more than 5 percentage points below step0. These are heuristic guardrails, not guarantees. Step0 eligible. No early stopping; fixed total budget, retain latest and selected. Report common validation milestone to avoid comparing models at different training progress. Final selected vs latest evaluations use separate result directories. If selected step0, no joint gain has been selected; report that honestly.
- Test: same old test split and seed, 12 rates x 8 SNRs (-6,-3,0,3,6,10,18,27), 96 cells per series. Optional --dense adds 0:0.25:3 dB at 3 anchor rates (129 total). 256 images/one channel draw pilot, optional 2000 images/3 draws. Four requested edit targets and no-edit Identity (no GT attrs). Metrics use existing evaluator, identity PSNR/SSIM/LPIPS, edit target/changed-only/preservation, neural hard-sign BER/BCE, normalized TX energy. BER not the primary goal; APP uses symbol posterior and is not assigned a fabricated BER. Per-cell CSVs and checkpoint manifests prevent mixing tests. Equal data-symbol budgets, not a full air-interface budget. Independent test IDs are not used for parameter selection. One training seed and aggregate CSVs do not support significance or across-seed claims.

## Run (server)

Upload this ZIP to the JSAC root. Check free physical GPUs 2--7, no previous jobs on them. Launcher maps GPU UUIDs, rejects occupied GPUs and never kills existing processes.

```bash
cd ~/sclee/JSAC
unzip MADeepSC_PADC_Direct_H200.zip
source .venv-sionna/bin/activate
nvidia-smi
# Recommended pilot: stop each fit at 5000 of the configured 40000 joint updates.
nohup python -u MADeepSC_PADC_Direct_H200/launch.py \
  --out runs/celeba_padc_direct_v1 --gpus 2,3,4,5,6,7 \
  --stage fit --steps 40000 --batch 16 --until-step 5000 \
  > padc_direct_pilot.log 2>&1 &
```

Automatic real preflight runs on GPU2 (all six paths) before parallel training. If it fails, check `runs/celeba_padc_direct_v1/logs/gpu2_preflight_preflight.log`. Preflight verifies real source load, original noiseless analog parity, native power convention, exact hard point membership, symbol count and nonzero gradients from IMAGE loss alone in every intended trainable parameter group. It also checks two real evaluator cells. No fake-Sionna fallback. To run preflight alone first, use `--stage preflight` and same config options (omit --until-step). If changing code or immutable settings after preflight, use a new --out. The preflight can load the original cache several times; GPU RAM is freed between arms.

```bash
watch -n 5 'python MADeepSC_PADC_Direct_H200/launch.py --out runs/celeba_padc_direct_v1 --stage status'
tail -f padc_direct_pilot.log
```

Live report can be generated while training:

```bash
python MADeepSC_PADC_Direct_H200/launch.py \
  --out runs/celeba_padc_direct_v1 --stage live-report
```

After pilot has exited, resume to 40000 and automatically run 256-image test:

```bash
nohup python -u MADeepSC_PADC_Direct_H200/launch.py \
  --out runs/celeba_padc_direct_v1 --gpus 2,3,4,5,6,7 \
  --stage all --test-n 256 --test-repeats 1 \
  > padc_direct_full.log 2>&1 &
```

Alternatively start the full training+pilot test immediately with `--stage all --steps 40000 --batch 16 --test-n 256 --test-repeats 1` on a new output. Resume same config after interruption; checkpoint every 250 updates and before/after validation, warmup every 250 updates. Exact bitwise reproducibility across CUDA kernels not promised. To compare at equal final training budget rather than selected checkpoints, use `--checkpoint latest` on final evaluation (separate results). To see the no-joint-update initialization use `--checkpoint initial`. Final dense full evaluation (after all six fits complete):

```bash
nohup python -u MADeepSC_PADC_Direct_H200/launch.py \
  --out runs/celeba_padc_direct_v1 --stage evaluate \
  --test-n 0 --test-repeats 3 --dense \
  > padc_direct_test_full.log 2>&1 &
```

Report: `--stage report --test-n 256 --test-repeats 1` (add --dense / --checkpoint matching test invocation if applicable). No GPU needed for report. Check `report_status.json` for completed jobs. Outputs include validation history, CBR-PSNR/SSIM/LPIPS, SNR curves, edit accuracy, power, constellation plots, generated image montages, `all_metrics.csv`, `summary.csv`, `cliff_summary.csv`, compact ZIPs `review_live.zip`, `review_test_n0256_r1_selected.zip`, `review_test_n2000_r3_selected_dense.zip`. Checkpoint weights and bulk raw previews excluded. Send these ZIPs, not the full run directory. Use `ls -lh ~/sclee/JSAC/runs/celeba_padc_direct_v1/*.zip`.

## Verification boundary

Local CPU tests checked PADC-style nearest mapping and straight-through gradients, nested parent labels, normalized constellation, equivalence of product-of-bit-marginals and explicit log-probability formula, analytical APP, native scaling on a MOCK backbone, nonzero image-loss gradient through all six mock arms, pause/resume, mock evaluation, result selection and compact report ZIP. The local smoke only draws PSNR and constellation/learning plots to keep CPU runtime bounded; real report draws all metrics. See LOCAL_TEST_LOG.txt. Actual Sionna and real MASCN source module execution could not be tested locally (previous server source package ZIPs were not available here). Therefore the server preflight is required. These tests are engineering checks, not actual CelebA results or a claim of improved performance.
