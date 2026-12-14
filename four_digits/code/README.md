# MA-DeepSC Four Digits: paper reconstruction + trained variable-CBR + Sionna finite-alphabet study

**Independent extension package for H200 GPUs 0–7.** Never writes to the previous CelebA runs. No GitHub/Hugging Face upload. Actual experiments run on your server; no results are fabricated locally.

## 1. Source and evidence boundary

- Original paper: Won et al., *Multidomain Adaptive Semantic Communications*, IEEE JSAC 43(7), 2506–2517, 2025, DOI 10.1109/JSAC.2025.3559127.
- Original GitHub `https://github.com/wongdongwook/JSAC_MA-DeepSC`, supplied commit `f68a443cfe0d892586a4f71d36ad15a535b020d9`, `MASCN_4digits.ipynb`, `Evaluation_4digits.ipynb`, `CycleGAN(DA)_4digits.ipynb`.
- Legacy PyTorch code is extracted from the user's earlier Four Digits Colab notebooks and the previous Release Eval package. New code preserves the model layers, input scaling, 4-domain order, original AWGN convention and reconstructed baseline/evaluator protocol. It changes orchestration and preprocessing cache, adds a paper-schedule recipe and new rate-adaptive extension. Missing paper-author classifier/codec weights are independently reconstructed; this is not bit-exact original-author reproduction.
- PADC-Sionna supplied archive `src/padc_final_neural.py` (soft straight-through hard nearest mapping, bit labels, posterior means, power calibration and per-group learning rates), `src/padc_benchmark.py` (Sionna AWGN/RNG API); no source PADC model weights required. The Four Digits adaptation is not the original PADC experiment.

## 2. Data: exact original 8 files

The last server inventory did NOT find these assets. Use the official repository's Four Digits folder, not freshly downloaded unrelated torchvision splits.

```
MNIST_train.pt   MNIST_test.pt
MNISTM_train.pt  MNISTM_test.pt
SYN_train.pt     SYN_test.pt
USPS_train.pt    USPS_test.pt
```

Prior Colab recorded train counts 60000/59001/60000/7291 and test counts 10000/9001/9553/1860 (in the above domain order). Actual counts and SHA256 are recorded from server data. Check mismatches before scientific interpretation. Preprocessing uses legacy `madeepsc.collate`: 32x32 RGB float [-1,1], same original raw data; one shared mmap preprocessing pass and optional GPU-resident arrays eliminate repeated Drive/disk decoding. All workers read only. If RAM/VRAM is constrained use `--no-gpu-cache` on a NEW run (copies batches from host RAM instead). Keep source files immutable.

Official dataset download: `https://drive.google.com/drive/folders/1joqfCtRxitmrTZao49smzVnLT_6FSNRQ?usp=sharing`. `--download-data` tries that folder only if no existing unique dataset directory is found. Requires `gdown` in the venv and network access. If rate-limited, copy the eight original .pt files from Colab `MyDrive/datasets/4-digit dataset/` to `~/sclee/JSAC/datasets/FourDigits_original/` and pass `--data` explicitly. The launcher fails if data are missing or ambiguous. No fake substitute dataset. `--trusted-pt` enables legacy pickle loading ONLY if safe tensor loading fails on a trusted original dataset. Never use it on unknown files.

## 3. Experiment A: paper reproduction

Nine CR-specific MASCN generators and corresponding discriminators, 1 MDAN GAN, 6 bidirectional CycleGAN pairs, 4 domain-specific variable-rate DeepJSCC-V codecs and 4 independent classifiers. A shared classifier bank trained on real train images only is used for all methods. Classifier validation split is stratified per digit/domain. No test-based selection. Native target reference `DeepJSCC-V (Retrained)` is only evaluated on genuine target-domain inputs; never shown as translation of a different source. `DeepJSCC-V (no DA)` sends the unadapted source through the target-domain codec. Paper-style accuracy and common cross-only comparisons are both recorded.

Default `paper20`: MASCN 20 epochs, batch128, Adam 1e-4 betas .5/.999, D:G 5:1, GP10, label weight1, domain weight1, cycle weight10, identity0, first half constant LR then linear decay. MDAN/CycleGAN/DeepJSCC-V use the earlier reconstructed 20-epoch recipe with schedule. Four independent digit CNNs 25 epochs, batch256, validation best. This explicitly follows the paper's reported schedule and lambda_rec=10 rather than the older Colab MASCN recipe. Original notebook used 100 epochs constant LR, cycle weight1; both are not identical. To reuse existing completed original Colab weights, use `--import-mascn /path/to/mascn_repo_full_seed2026_id0_label1_off_bs128` (automatically selects `repo100` if recipe not specified). The package verifies final G/latest D matching and config, metadata, and copies into new run; missing CRs train with the same repo100 recipe. `--import-baselines /path/to/digits/full/<config_hash>` imports compatible complete baseline tasks, only exact recorded training config. Source old manifests do not contain data byte hashes, so moved files may require `--accept-legacy-relocated` ONLY after user verifies same exact data; relocation status is recorded. Do not mix paper20 and repo100 checkpoints in a single nominal comparison. No old optimizer checkpoint is changed. New runs train from scratch if imports not requested. For incompatible imports use a separate new output, not manual signature edits.

CR 0.1–0.9; nominal SNR 3,10,18 dB (paper conditions), additionally -6,-3,0,27 at CR .2,.7. Qualitative grids at CR .2,.7 and 3 dB. LPIPS v0.1 AlexNet, SSIM, PSNR only compare identity reconstruction with matching source image; no paired GT for translations. Digit accuracy on output via the target-domain independent classifier, co-trained MASCN D-head accuracy separately labeled. Clean test controls and confusion matrices included. The nominal source repo CR is NOT actual equal channel uses: MASCN uses `int(256*CR)*32` complex values, while separate JSCC uses `round(48*CR)*32`. Both nominal CR and actual CBR are output; do not claim equal-rate advantage from nominal-CR curves. Native real-coordinate noise has complex energy2 and complex noise variance4/10^(nominal/10), so physical Es/N0 = nominal-3.0103dB for native MASCN (JSCC also has original rate rounding). Keep these plots separate from the Sionna physical Es/N0 plots.

Frozen-prefix OOD study (separate): .2 trained weights and existing baseline banks, K=8,16,32,64,128,256; nominal SNR -6,-3,0,3,10,18,27; same test IDs, zero-fill inactive latent. This is not low-CBR trained performance.

## 4. Experiment B: variable-rate and finite-alphabet

Common source: final .2 MASCN (51 bottleneck channels x8x8 real coordinates = 1632 complex symbols). Keep architecture; explicitly transmit first 2K real coordinates and zero-fill others. The decoder receives SNR and implicit prefix mask, not a new learned explicit CBR attention module. One common variable-rate analog fine-tune for 40,000 optimizer updates, then all eight arms start from its exact latest checkpoint and train 80,000 more updates each. Thus total additional updates from anchor = 120k, excluding random-bit warmup. Compare to frozen common base (40k), fixed-budget analog (40k+80k) and APP replacement using the same Q64 neural-trained weights. No FEC, scalar-bit expansion, headers/pilots or RF overhead modeled. CBR=K/(3*32*32), K=[8,16,32,64,128,192,288,384,512,768,1056,1376]. Q4/Q8/Q16/Q64/Q128/Q256 use neural bit LLRs; Q64 APP is exact uniform-prior symbol posterior mean. All use equal K channel uses. QAM initial point geometry is shared between the two Q64 arms. Neural demappers warm up 3000 random-symbol BCE updates over Es/N0 -6..27, fixed initial codebook, then codebook and native G jointly optimized. New training, not reuse of earlier CelebA PHY weights. ReLU source latents are nonnegative; small QAM constellations may have initially concentrated use. Measure this rather than assuming every point is useful.

Sionna 2.2.x real AWGN, unit mean complex-symbol energy normalization, scale calibrated from 16 TRAIN images/domain at each of 12 rates and six SNR anchors, with identity and next-domain edit. Fixed scale lookup known at RX, noise variance corrected after scale. Actual test energy and all-zero latent-prefix fraction are recorded (zero-energy analog samples are not assumed to have unit power). The original ReLU bottleneck is preserved; inspect zero-prefix diagnostics at the lowest rates. Physical Es/N0 -6..27; native attention gets Es/N0+3.0103. 35% of train draws uniform -6..0, 30% 0..3, 35% 3..27. Half rate draws from first five K, half from remaining seven. Uniform per-domain sample presentations with replacement, batch64; validation images excluded from extension optimization. The paper-source GAN previously used all original train images, including extension holdout; the holdout is not independent of base pretraining. Test split remains disjoint from all training and selection.

Per-stage learning rates encoder 7e-6, decoder 1.5e-5, constellation 3e-5, demapper 1e-5. Adam, gradient clip1. BatchNorm running stats frozen during extension; affine weights trainable. Soft straight-through temperature .45->.09. Every step identity MSE+.25 L1+.1 LPIPS; every step edit L1+.1 LPIPS distillation of the original no-noise full-latent teacher, plus power penalty .05 and bit BCE .001 on the same noisy receive draw for neural arms. Frozen source discriminator's digit/domain CE is weakly ramped to .02 in final 25% of each stage; no new discriminator training and no independent test classifier used as loss. This design prioritizes reconstruction and mitigates the prior observed forgetting; differs from CelebA's every-four-step distillation and zero task loss. No claim of isolation of dataset effects. `--task-weight 0 --edit-every 4` is a separate study option, not identical to all CelebA settings. TF32 enabled only for extension by default; `--no-tf32-extension` on new run for strict FP32. Original paper training FP32 no TF32. All arms use same sampling seed/rate/SNR schedule. No guarantee of convergence or improvement.

Milestones 0,1k,5k,10k,20k,40k,60k,80k and final (where applicable); selection on train-derived validation only. Score PSNR+10SSIM−10LPIPS, high-SNR mean PSNR no more than .5dB below initial, digit accuracy within 5pp of initial. Initial eligible; selected step can be early. Common base latest used by all branches, irrespective of base selection. Checkpoint every 250 extension steps, 500 legacy updates, every epoch for classifiers; interrupted work rolls back to last atomic checkpoint. Models and optimizer states retained. Selected and latest evaluation both automatic; bitwise-identical selected/latest states reuse existing evaluation with relabeled checkpoint metadata. Full coarse evaluation: 12 rates × 8 physical Es/N0 =96 conditions; balanced min(test count) per domain (typically 1860 x4 =7440 distinct images), 3 noise draws, four target domains (identity is diagonal, not a fifth extra forward). Dense curve 0:0.25:3dB at K=8/128/1056, first 256 per domain from same test ordering, 3 repeats, separate `dense` grid. `--dense-n 0` uses full balanced test for dense also, expensive. Symbol diagnostic 0k, selected, latest uses same first256/domain, K=8/128/1056 × -6/3/18, one draw. Task/source-target-resolved histogram, entropy, Qeff, actual use count, distances and BER. 30 repeated CUDA event latency measurements with 10 warmups on one GPU at batch1 and 64, 3 rates, physical 3dB, model/channel only. No runtime estimates until actual throughput; full evaluation across all arms may cost more than training. Single seed and repeated noise draws are not independent training seeds.

## 5. Run on server (one command after source data available)

```bash
cd ~/sclee/JSAC
unzip -n MADeepSC_FourDigits_H200.zip
source .venv-sionna/bin/activate
.venv-sionna/bin/python -c 'import torch, torchvision, sionna, lpips, pandas, numpy, matplotlib; print(torch.__version__, sionna.__version__, torch.cuda.is_available())'
nvidia-smi
.venv-sionna/bin/python MADeepSC_FourDigits_H200/launch.py --stage audit
nohup .venv-sionna/bin/python -u MADeepSC_FourDigits_H200/launch.py \
  --workspace "$PWD" --out runs/fourdigits_h200_v1 \
  --gpus 0,1,2,3,4,5,6,7 --download-data --stage all \
  > fourdigits_h200.log 2>&1 &
```

If gdown missing: install only `gdown` using `python -m pip install gdown`; do not reinstall the working Torch/Sionna. Prefer existing trusted original files. Explicit data directory alternative: `--data "$PWD/datasets/FourDigits_original"` (omit --download-data). `--gpus` can list a subset of free physical GPUs; UUID mapping, reject occupied GPUs, no kill of unrelated processes. 55 scheduled jobs with dependencies, dynamically fill free GPUs. The preparation CPU job and real-GPU preflight precede training. Preflight tests real Sionna 2.2.x, noise power, native no-noise parity, image-only gradient for every trainable group on eight arms, pretrained LPIPS. No mock backend fallback in production. H200 actual performance remains untested here. Optional `--pilot` separate output `runs/fourdigits_pilot` is engineering-only; all models get tiny steps, no scientific results. Do not mix outputs.

```bash
watch -n 5 '.venv-sionna/bin/python MADeepSC_FourDigits_H200/launch.py --out runs/fourdigits_h200_v1 --stage status'
tail -f fourdigits_h200.log
.venv-sionna/bin/python MADeepSC_FourDigits_H200/launch.py --out runs/fourdigits_h200_v1 --stage live-report
```

If watch crashes, run status once without watch. Logs `runs/fourdigits_h200_v1/logs/<job>.log`. Run complete means all jobs complete and `RUN_COMPLETE.json` present, not merely existence of a partial review ZIP. On server shutdown or worker failure, rerun identical all command after fixing cause. Independent jobs continue if another fails; dependents show blocked_dependency. Completed jobs skipped, atomic checkpoints/cells reused. Immutable settings and source hash enforced; new budgets require new output. After completion regenerate final report with `--stage report`. Do not run final report concurrently with training (export reads checkpoints); use `--stage live-report` instead.

## 6. Outputs and GitHub preparation

```
runs/fourdigits_h200_v1/
  config.json, job_plan.json, PREFLIGHT.json, RUN_COMPLETE.json
  data/manifest.json                     # raw file hashes / original split metadata
  paper_mascn/checkpoints/cr_*/          # generator, discriminator + optimizer, logs
  paper_mascn/accuracy_eval/classifiers/  # best/last, train-val indices
  paper_baselines/checkpoints/            # all MDAN, six CycleGAN pairs, four codecs
  extension/{variable_base,analog_joint,q*}/ # initial, selected, latest, milestones, calibration, coords
  evaluation/                            # exact sample IDs, per-cell metrics, raw per-image arrays, per-target counts, panels
  paper_figures/                         # curves, cross-only metrics, usage, distances, learning, panels
  live_report/
  weights_release/                       # inference-only weight exports (all final models and extension 0/selected/latest)
  checkpoint_manifest.csv                # source and export SHA256 and sizes
  review_metrics.zip, review_figures.zip, review_private_images.zip
```

Per-cell `*_samples.npz`: each key method/source/target has shape [noise_repeats,n_images,7], columns true label, predicted label, correct(0/1), PSNR, SSIM, LPIPS, MSE (quality only for same-domain images). `ids__0..3` store source-domain local indices. Confusion counts in JSON, actual symbol counts per source/target/index in compressed CSV. `review_metrics.zip` contains compact aggregate data, training history, manifests and diagnostics; raw per-image arrays and full optimizer checkpoints remain on server. `review_private_images.zip` separate because third-party data/output reuse permission must be reviewed. `weights_release` inference-only exports do not imply permission to redistribute; all raw training checkpoints remain in run. No automatic public upload. Example inference on a file:

```bash
.venv-sionna/bin/python MADeepSC_FourDigits_H200/infer.py \
  --weights runs/fourdigits_h200_v1/weights_release/extension/q64_neural/selected.pt \
  --image input.png --target SYN --symbols 128 --snr 3 --output reconstructed.png
```

Main analysis: nominal paper plots vs actual CBR, native target reference separate, full selected/latest vs common base, task-specific usage Qeff, BER vs PSNR, low-Q benefit and overhead. Identity PSNR != digit accuracy; finite alphabets have equal symbol counts not equal bit rates. Do not assert statistical significance, exact reproduction, hardware RF validation or general superiority from single-seed data.

## 7. Local verification

`test_local.py` exercises the real legacy PyTorch model architectures on tiny synthetic inputs; substitutes AWGN and LPIPS only for local CPU testing. These are NOT dataset results and do not verify real GPU speed or Sionna integration. See LOCAL_TEST_LOG.txt for actual test status. The recorded end-to-end smoke run used the pre-final matrix-product distance implementation; the final explicit squared-distance implementation and zero-prefix diagnostic are checked separately in FINAL_CHECK_LOG.txt. Production preflight is mandatory and uses real Sionna and real pretrained LPIPS. Original real .pt data and server weights are not bundled. Inspect license/third-party terms before public release.
