# CelebA full-rate 7-GPU reproduction and classifier-loss ablation

Fresh experiment, not a continuation of `runs/celeba_h200_bs64`. The launcher defaults to `runs/celeba_h200_fullrate_bs64` and will not overwrite an unknown or incompatible run. It only accesses the provided raw CelebA dataset, not earlier checkpoint directories. **GPU 0 is excluded.** Each worker is bound by physical GPU UUID from `nvidia-smi`.

## 1. Run on the H200 server

From the project directory containing your existing `runs/` folder:

```bash
unzip CelebA_FullRate_7GPU.zip
# If the existing environment already has torch/torchvision, keep them.
python -m pip install -r CelebA_FullRate_7GPU/requirements.txt
# Replace this with the real dataset path (not the old run path).
find . -name list_attr_celeba.txt -print

nohup python -u CelebA_FullRate_7GPU/launch_fullrate.py \
  --data /absolute/path/to/CelebA \
  --out runs/celeba_h200_fullrate_bs64 \
  --gpus 1,2,3,4,5,6,7 \
  --batch 64 --epochs 20 --precision fp32 --stage all \
  > fullrate_7gpu.log 2>&1 &
```

Dataset layout: `list_attr_celeba.txt` and either `img_align_celeba.zip` or `img_align_celeba/` / `images/` containing the official 202,599 aligned JPEGs. Already extracted images are accepted. No gdown download or old experiment dependency. `--data` must point to the dataset root. Full profile requires exactly 202,599 annotation rows. Keep the existing PyTorch/CUDA/torchvision environment; dependencies file does not reinstall torch. LPIPS uses pretrained AlexNet; the all-stage launcher checks the official weights on CPU before GPU training, so a download failure is detected early. If offline, cache official weights before starting. No dummy LPIPS is substituted.

The default `all` stage prepares the dataset once, trains two independent classifiers (GPU 1 and 2), then all seven GPUs run their assigned arms, shared baseline tasks, and evaluations. The remaining baseline evaluation is distributed across GPUs, followed by a strict completeness check and report. Each arm trains **all nine rates**. `0.2` and `0.7` are first only to see paper-style samples early, then `0.1,0.3,0.4,0.5,0.6,0.8,0.9`. No reduced data, epoch, width, rate or step cap in full mode. On H200, the automatic GPU cache can store the full 9.3 GiB uint8 preprocessed image dataset in each GPU (requires spare VRAM). The preprocessing cache is shared on disk. Batch 64 is fixed by default; no silent OOM batch reduction. Use `--batch 128` with a different output directory only if desired after checking memory. `--precision bf16` is an explicit alternative for MASCN/classifiers; GP remains FP32 and shared baseline training remains FP32. FP32 with TF32 allowed is the default. Prefer at least 60 GiB free disk for cache, final G/D, best G, and active optimizer checkpoints. `--keep-optimizer` retains optimizer checkpoints after successful completion and needs more disk. Otherwise only this new run's `latest.pt` is removed after its final checkpoint is saved. Original runs are not touched.

## 2. Experiment matrix

| Physical GPU | Arm | domain weight | task weight | Task classifier |
|---:|---|---:|---:|---|
| 1 | 01_original_joint | 1 | 1 | joint D head |
| 2 | 02_very_weak_joint | 1 | 0.05 | joint D head |
| 3 | 03_no_task | 1 | 0 | none |
| 4 | 04_weak_domain_no_task | 0.2 | 0 | none |
| 5 | 05_frozen_constant | 1 | 0.05 | frozen teacher |
| 6 | 06_frozen_curriculum | 1 | 0 to 0.05 | frozen teacher |
| 7 | 07_joint_curriculum | 1 | 0 to 0.05 | joint D head |

These are newly specified numerical loss weights, not assertions about the exact settings of the unavailable earlier 7-GPU scripts. For arms 6–7, the first 50% of full training has zero pragmatic weight, then linearly ramp for 25% of updates, then keep 0.05 for the last 25%. Arm 7 ramps both D and G pragmatic terms, while arm 6 has no D pragmatic term. Frozen teacher parameters never update during GAN learning, but gradients pass through its input to G. The evaluator is a separate independent ResNet18 trained on real train images only, with a different seed and frozen for evaluation. Both choose their own best validation balanced accuracy. No generated/test images are used in classifier training. Domain BCE is summed over the five labels and divided by batch size as the earlier code; pragmatic BCE is averaged over all labels. Logs show actual weighted and raw terms. All seven MASCN arms have identical architecture, channel, preprocessing, same initial seed and training permutation per CR, and common validation/test IDs. Only the indicated classification strategy changes.

## 3. Full experimental conditions

- Source: supplied JSAC paper, DOI 10.1109/JSAC.2025.3559127, Sec. VI-B, Fig. 6–7; source repository `wongdongwook/JSAC_MA-DeepSC`, commit `f68a443cfe0d892586a4f71d36ad15a535b020d9`.
- Images 128x128 RGB, 178x178 center crop; full 202,599 images. Test 2,000 first from deterministic shuffle, separate validation 2,000 from remaining, train 198,599. The extra validation split is a deliberate deviation from paper's 200,599 training images; no training truncation or sample cap. Include final incomplete batch. Held-out test is used only after all epochs for each model. Validation is used for monitoring and saving a separate best G, not for early stopping or reducing budget. Main final report compares the final equal-budget checkpoints.
- MASCN source-derived generator, width 64, six residual blocks, AF blocks, WGAN-GP critic (width 64); separate pragmatic head added to fix the original public notebook's incompatible D output count. Same architecture for every arm. Exact authors' undocumented pragmatic implementation is not available.
- Adam 1e-4, beta=(0.5,0.999), first half fixed LR, second half linear decay to zero at end, GP=10, cycle L1=10, D:G=5:1, nominal AWGN SNR uniform integers 0–27 dB. Paper 20 epochs retained. With batch 64 and 198,599 train images, ceil(N/64)=3,104 D updates/epoch, 62,080 D and 12,416 G updates/model. Nine rates per GPU => 558,720 D updates, all 63 models => 3,911,040 D updates. Batch 64 matches exposure count, **not optimizer update count** of batch 16. For update-matched sensitivity, use e.g. `--epochs 80` in a separate new run directory; not the default and not the identical paper epoch protocol.
- Rate sweep follows the public fixed bottleneck `int(48*r)` and trains independent models at nominal r=0.1,0.2,...,0.9. Paper describes random r during training and physical ratio k/n; repository nominal rate differs. `actual_cbr=int(48*r)/96` records the real-coordinate count converted to complex uses per RGB scalar for CelebA. Do not call the nominal-r curve exact physical rate matching. Shared codec uses rounded 48*r channels. Preserve repository real-coordinate mean power 1, AWGN variance 2/gamma (nominal vs effective real-SNR difference). No hidden rate or noise rescaling.
- Shared baseline models trained NEW once, not repeated seven times: MDAN (1), CycleGAN (DA) four bidirectional attribute pairs (4), DeepJSCC-V seven native attribute-domain codecs (7). The latter two DeepJSCC-V comparisons use shared native codecs (no DA vs native-domain reconstruction). These source-based reconstructions lack unpublished author checkpoints and exact author classifier/codec training details. Baselines use full available data for each domain, 20 epochs. CycleGAN paired iteration uses min of source/target domain counts, random reshuffle each epoch. For all five methods of Fig. 6, default all-stage includes these baselines. `--arms-only` explicitly omits them, not complete paper comparison.
- InstanceNorm per-image input statistics fixed as primary inference for every MASCN (consistent with training); both input/running-stat modes are monitored live. This is a documented evaluation convention, not a claim of exact paper mode. Other baseline implementation conventions follow previous reconstructed source. All methods measured by independent evaluator, not their own training head.
- SNR 3,10,18 dB, 3 AWGN realizations per condition, same fixed test inputs. Primary paper-like equal-sized seven nonoverlapping attribute-source groups; secondary all 2,000 held-out test images. Target binary accuracy and changed-only target accuracy, other attributes' preservation. Black and blond targets set one hair bit and clear other hair bits, gender/age flip. Native retrained DeepJSCC-V is a native-label upper reference, not a paired transformation; hair results use native positive images only. Its changed-only accuracy is undefined. Exact author sample IDs/aggregation not published. PSNR/SSIM/LPIPS are same-domain identity reconstructions only, not against arbitrary unrelated target images. Noise SD is across channel draws, not independent training-seed uncertainty. Single training seed is a limitation for statistical claims.

## 4. Live monitor and resume

```bash
tail -f fullrate_7gpu.log
tail -f runs/celeba_h200_fullrate_bs64/logs/gpu6_train-arm.log
python CelebA_FullRate_7GPU/launch_fullrate.py --out runs/celeba_h200_fullrate_bs64 --stage status
```

Each arm/rate has `validation.csv`, `train_loss.csv`, `previews/step_*.png`, `live_curves.png`, `best_generator.pt`, `latest.pt` during active training, `final.pt`, `COMPLETE.json`. At steps 0,100,250,500,1000 and every epoch, monitor fixed held-out validation images, target/changed-only accuracy and preservation, identity/cycle PSNR, both InstanceNorm conventions, 3/10/18 dB. Do not wait until all models finish to inspect. The run does not automatically stop on low scores; a nonfinite loss fails loudly preserving the last valid checkpoint. Checkpoint every 1,000 D steps and epoch. Re-run same command (or omit `--data` and reuse immutable stored config):

```bash
python -u CelebA_FullRate_7GPU/launch_fullrate.py --out runs/celeba_h200_fullrate_bs64 --gpus 1,2,3,4,5,6,7 --stage all
```

If you need to resume only certain arms, use e.g. `--stage train --gpus 3,5,6` (always same arm-to-GPU mapping); once all finished, `--stage baselines` and `--stage evaluate` with all 7 GPUs. Never start duplicate workers on the same task. Lock files enforce exclusivity. Changing code/config requires a new run directory; completed tasks are skipped. `--stage status` does not launch GPU jobs. `--stage report` regenerates plots without GPU. `--partial` allows explicit provisional figures only from completed evaluation conditions.

## 5. Output

```
runs/celeba_h200_fullrate_bs64/
  config.json
  cache/READY.json, images.npy, labels.npy, splits.npz, filenames.json
  classifiers/{teacher,evaluator}/{best.pt,final.pt,clean_test.csv,train_log.csv}
  01_original_joint/cr_0.200/{final.pt,validation.csv,train_loss.csv,previews/,live_curves.png}
  ...
  07_joint_curriculum/cr_0.900/...
  baselines/<task>/...
  logs/gpu1_train-arm.log ... gpu7_train-arm.log
  evaluation/<method>/cr_0.200/{metrics.csv,manifest.json,preview_snr3.pt,COMPLETE.json}
  paper_figures/
    Fig6_all_7_strategies.png/.pdf
    Fig6_01_vs_baselines.png/.pdf ... Fig6_07_vs_baselines.png/.pdf
    Fig6_changed_only.png/.pdf
    Fig6_actual_CBR.png/.pdf
    Fig7_all_cr0.2_snr3_sample00.png/.pdf ...
    Fig7_01_cr0.2_snr3_sample00.png/.pdf ...
    CR_psnr_db.png/.pdf, CR_ssim.png/.pdf, CR_lpips.png/.pdf
    learning_cr0.1.png/.pdf ...
    metrics_summary.csv, metrics_repeats.csv, live_validation_all.csv
    report_manifest.json
  paper_figures.zip
```

Strict report requires all 63 MASCN + 36 shared baseline method/rate evaluation conditions (99 total; not 99 trained models), each with all requested SNR/noise draws and target metrics. The default full pipeline creates no missing/fabricated points. Partial plots are explicitly labeled and written to a separate directory. Results export excludes model weights and raw data. Verify clean classifier accuracy and changed-only metrics before interpreting high raw attribute accuracy.

## 6. Validation and limits

`test_fullrate.py` is a synthetic reduced-width CPU test only, never a scientific experiment. It exercises data preprocessing, two independent classifiers, all seven objective update paths, complete two-rate MASCN training and resume, all twelve shared baseline task paths, all three SNRs, outputs and strict incomplete-report gating. The preparation environment has no H200/CUDA and no actual CelebA dataset, so real memory use, wall time, BF16 runtime, and scientific accuracy are unverified. Original source is supplied with the wrapper. No actual performance curves are fabricated or bundled.
