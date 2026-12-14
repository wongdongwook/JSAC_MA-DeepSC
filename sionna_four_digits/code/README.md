# Four Digits: paper-range variable MASCN and finite-alphabet extension (v2)

This package supersedes `MADeepSC_FourDigits_H200` for the algorithm-level Four Digits reproduction. It does not touch any CelebA experiment. It is a **reconstructed implementation** of the published training procedure, not a claim that unpublished original weights or exact paper curves have been recovered. The public notebooks used CR-specific bottleneck sizes, which differ from Algorithm 1. The v1 fixed-CR run is not a v2 model source.

## Paper protocol

Source: D. Won et al., *Multidomain Adaptive Semantic Communications*, IEEE JSAC, July 2025, pp. 2506-2517. Algorithm 1, p. 2511, lines 6-7: independently sample SNR U(0,27) and CR U(0.1,1) each iteration. Section VI-B, p. 2513: 20 epochs, Adam beta=(0.5,0.999), batch 128, 1e-4 initial LR, first 10 epochs constant and next 10 decayed; D:G=5:1; lambda_cls=1, lambda_rec=10, lambda_prg=1; CR 0.1..0.9 and SNR 3/10/18 test; qualitative CR 0.2/0.7, SNR 3.

- One MASCN generator/discriminator pair is trained, `mascn_variable`, no per-CR training. The maximum latent has 96x8x8 real components = 3072 complex symbols, for an RGB 32x32 image with n=3072 real source values. In each iteration draw a continuous scalar CR and SNR, shared by the batch, and k=round(3072*r). Use exactly 2k real values, normalize active features, add AWGN only to active features, and zero-pad the rest at the receiver. Prefix masking is our reproducible implementation of prioritized rate adaptation, not a claim about undisclosed original code. `rate_sampling.csv` logs every training iteration, including requested/actual rate and SNR. Real-coordinate normalized power 1 with noise variance 10^(-SNR/10) corresponds to the physical complex Es/N0 used in the extension. Exact original paper noise conventions and weights are not available.
- Retain original public backbone and WGAN-GP implementation, original domain/label/rec losses, original cycle procedure. `final_gen.pt` is the final paper checkpoint. Distinct evaluation jobs reuse that same checkpoint at each requested CR; they are not independent training jobs.
- Four domain classifiers, MDAN, six bidirectional CycleGANs and four domain-specific DeepJSCC-V codec networks are retained. The four JSCC-V codecs have 96 output channels and exactly the same k/3072 rate and physical Es/N0 as MASCN, and are retrained with continuous CR/SNR range. These are reconstructed public-backbone baselines, not original paper weights. Native-target DeepJSCC-V Retrained reference is evaluated separately from same-input translations. PSNR/SSIM/LPIPS are identity-only full-reference metrics.
- Paper baseline evaluation: balanced test set, all available up to the smallest domain (expected 1860/domain), 3 noise draws. Nine requested CRs and three SNRs (27 cells). Rounding to nearest channel symbol is explicit in CSV. Frozen-prefix OOD evaluation is a separate diagnostic outside train support, 6 extreme rates x 7 SNRs, fixed 256 test images/domain (or `--dense-n`); not paper-trained low-rate performance.

## Extension protocol

From the one completed paper MASCN, train common Variable Base for 40k reconstruction/edit updates, then eight independent 80k branches: Analog Joint, Q4/Q8/Q16/Q64/Q128/Q256 Neural, Q64 APP. Frozen common Analog and Q64 Neural-trained/APP RX are extra controls. Separate from paper protocol: 22 exact symbol counts, union of 12 original low-CBR choices and ten paper-range anchor rates up to 1.0. First five lowest rates get 50% total sampling probability, remaining seventeen share 50%. SNR mixture: 35% U[-6,0], 30% U[0,3], 35% U[3,27]. Keep original v1 extension reconstruction/distillation/late task loss, no FEC. Joint loss and training regime differ from CelebA experiments; cross-dataset comparisons must report differences. `rate_sampling.csv` describes paper training; extension sampling is separately logged in train_loss.csv.

Full extension grid: 22 rates x 8 SNRs = 176 conditions per series and checkpoint. Dense grid: 0..3 dB in 0.25 dB steps at k=8,128,1056; 256 images/domain. Selected and latest weights are both evaluated; exact duplicate states can reuse cells. Preserve 0k/selected/latest constellation coordinates, usage counts, entropy, BER, identity metrics, domain-specific accuracy, confusion matrices, actual powers, representative panels, and same-GPU latency. Validation includes very low, medium, and high rates. Full evaluation is substantial; it is not an ETA derived from training updates/s. Individual cell arrays remain on server, review ZIPs omit raw tensors and weights. One seed. No real RF overhead, no LDPC, no claims of independent significance. Appendix / negative results remain visible.

## Stop/archive old run safely

From `~/sclee/JSAC`, upload and extract this ZIP. Stop old watch with Ctrl+C (only the monitor).

```bash
cd ~/sclee/JSAC
unzip -n MADeepSC_FourDigits_Variable_H200.zip
.venv-sionna/bin/python MADeepSC_FourDigits_Variable_H200/stop_archive_v1.py
.venv-sionna/bin/python MADeepSC_FourDigits_Variable_H200/stop_archive_v1.py --apply
nvidia-smi
```

The stop script matches current-user old-package launch/worker Python commands with the exact run path. It sends SIGTERM to the launcher, then only any remaining matching workers, verifies no matching process remains and acquires the old run lock before moving `runs/fourdigits_h200_v1` to `archive/fourdigits_h200_v1`. It moves the old launcher log into the archive. It will refuse an ambiguous archive or a locked run. Never use broad `pkill python` or GPU-wide kill. No permanent deletion. Raw datasets and CelebA remain intact. Do not re-run the old launcher.

## Run v2

```bash
cd ~/sclee/JSAC
source .venv-sionna/bin/activate
nohup .venv-sionna/bin/python -u \
  MADeepSC_FourDigits_Variable_H200/launch.py \
  --workspace "$PWD" --out runs/fourdigits_variable_v2 \
  --reuse-from archive/fourdigits_h200_v1 \
  --gpus 0,1,2,3,4,5,6,7 --stage all \
  > fourdigits_variable_v2.log 2>&1 &
```

Existing dataset should be found automatically. If ambiguous, add `--data /absolute/path/to/8_pt_files`. The optional `--reuse-from` reuses old preprocessed cache only after raw data SHA-256 match, and copies original classifier checkpoints (strict original signature validation). MDAN/CycleGAN may continue from old states only if all training config/signature fields match except the irrelevant channel noise-mode field. Incompatible baselines are retrained or an explicit mismatch is raised. No old fixed-rate MASCN or 48-channel JSCC state is imported. If the old archive is unavailable, omit `--reuse-from` from the **first** launch and train afresh. Config is immutable after launch. 47 dependency-scheduled jobs on up to eight free H200 GPUs; GPU assignments are dynamic. Unrelated GPU jobs are never killed. Full dataset and Sionna 2.2.x environment preflight required; `gdown` already installed for prior download, only `--download-data` if raw data missing. No uploads.

```bash
watch -n 5 '.venv-sionna/bin/python MADeepSC_FourDigits_Variable_H200/launch.py --out runs/fourdigits_variable_v2 --stage status'
tail -f fourdigits_variable_v2.log
```

If interrupted, rerun identical all-stage command. `--stage live-report` generates training figures during learning. `--stage report` regenerates completed-cell reports. `--stage status` prints a preparation message before config exists. `ALL COMPLETE: True` after all jobs and report. `review_metrics.zip`, `review_figures.zip`, `review_private_images.zip`, `weights_release/`, `checkpoint_manifest.csv` are saved in the new output. The rate log is under `paper_mascn/checkpoints/variable_cr/rate_sampling.csv`. Original old directory is safely outside runs/. Do not remove archive before confirming reused states and new run completion.

## Verification

Local tests use synthetic 32x32 data, mocked Sionna AWGN and LPIPS, a reduced JSCC width for CPU testing and a smaller calibration sample. The paper trainer, all five baseline evaluation paths at two distinct rates using the same generator, exact symbol accounting, all eight link gradient paths, common base, Q4 branch and selected/latest Q4 evaluation were exercised. The original long CPU test reached the completed common base but timed out during Q4 calibration; Q4 was then tested separately with smaller calibration data (see EXTENSION_TEST_LOG.txt). Real H200, data, latency, actual publication-quality reproduction and full-size training are not verified locally. The mandatory server preflight checks real Sionna noise power, native/analog parity and gradient flow. Reconstructed methods and any deviations must be labeled in public results. No new CelebA run is scheduled by this package.
