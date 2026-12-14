# MA-DeepSC release evaluation on H200 (private pre-release)

Original paper: D. Won et al., *Multidomain Adaptive Semantic Communications*, IEEE JSAC, 43(7), 2506–2517, 2025, DOI: 10.1109/JSAC.2025.3559127.
Original repository: https://github.com/wongdongwook/JSAC_MA-DeepSC

**No publication, upload, license assignment, or parent-checkpoint modification is performed.** The package combines actual notebook source, numeric historical results, and new evaluation code. It is a pre-release audit, not an assertion that NIPA Level 3 is already satisfied.

## Start here

1. Upload/unzip this package in `~/sclee/JSAC`. Existing experiments and source folders must remain in place.
2. Use the working `.venv-sionna` environment (do not reinstall Torch/Sionna blindly). Check dependencies first.

```bash
cd ~/sclee/JSAC
unzip MADeepSC_Release_Eval_H200.zip
.venv-sionna/bin/python -c 'import torch, torchvision, sionna, lpips, numpy, pandas, matplotlib, PIL; print(torch.__version__, sionna.__version__, torch.cuda.is_available())'
nvidia-smi
.venv-sionna/bin/python MADeepSC_Release_Eval_H200/launch.py \
  --workspace "$PWD" --out runs/release_eval_v1 --stage audit
```

`runs/release_eval_v1/inventory/assets.json` lists detected data and checkpoint roots; `server_weights.csv` and `experiment_inventory.csv` list files. Four Digits and fixed-rate CelebA checkpoints may still be on Colab Drive, not on H200. The package auto-resolves ONLY unique candidates. If missing or ambiguous, set explicit paths after copying original folders to server. No model is silently replaced. Paths expected:

- `--digits-data`: directory containing MNIST/MNISTM/SYN/USPS `_train.pt` and `_test.pt` (8 files).
- `--digits-mascn-root`: original `mascn_repo_full_seed2026_id0_label1_off_bs128` containing `last_requested_config.json`, `checkpoints/cr_0.100/final_gen.pt`, etc., and preferably `accuracy_eval/classifiers/`.
- `--digits-paper-root`: baseline run root `.../digits/full/<config_hash>` containing `train_config.json`, `data_manifest.json` and `checkpoints/mdan/`, `cycle_*`, `jscc_*`.
- `--celeba-data`: CelebA root containing `list_attr_celeba.txt` and extracted `img_align_celeba/` or original ZIP.
- `--celeba-paper-root`: fixed-rate notebook run root `.../celeba/full/<config_hash>` containing `train_config.json`, `data_manifest.json`, `checkpoints/mascn_cr_.../`, `mdan/`, `cycle_*`, `jscc_*`, `classifier/{final,best}.pt`.
- `MADeepSC_PADC_Direct_Long_H200/` and `runs/celeba_padc_direct_long_v2/` must be the exact previous server package/run. Dependencies follow its config: `CelebA_ReconstructionFirst_H200`, `MADeepSC_Sionna_H200`, source checkpoints/cache and PHY files. The long code and actual H200 weights are not bundled here.

## Run all available evaluations

```bash
cd ~/sclee/JSAC
nohup .venv-sionna/bin/python -u MADeepSC_Release_Eval_H200/launch.py \
  --workspace "$PWD" --out runs/release_eval_v1 --stage all \
  --gpus 0,1,3,4,5 --paper-repeats 3 --panel-n 16 --usage-n 256 \
  --include-private-images > release_eval.log 2>&1 &
```

The scheduler uses physical GPU UUIDs; GPU 2,6,7 are excluded. It refuses occupied selected GPUs and never kills unrelated jobs. One worker per GPU, sequential queues:

| GPU | Work |
|---|---|
| 0 | Four Digits fixed-CR paper evaluation, then frozen-prefix extreme-low-CBR diagnostic |
| 1 | CelebA fixed-CR paper evaluation |
| 3 | Direct Q16 then Q64 APP diagnostics |
| 4 | Direct Q64 Neural then Q128 Neural diagnostics |
| 5 | Direct Q256 Neural then Analog control diagnostics |

`--stage diagnostics` runs only GPUs 3,4,5 and does not require Colab roots. `--stage paper` runs 0/1 only. `--stage report` regenerates CPU plots without GPU; `--stage pack` just packages. Re-run the exact same command for interruption recovery; result manifests prevent mixing settings. Do not change data, model, sample count or repeats in the same output. To evaluate a small preliminary subset use a **different output** with `--samples-per-group 32 --paper-repeats 1 --panel-n 4 --usage-n 16`. Never present subset review as full test.

If paper jobs are blocked, supply absolute paths with `--digits-data`, `--digits-mascn-root`, `--digits-paper-root`, `--celeba-data`, `--celeba-paper-root`. `--extra-root` adds another mounted data directory for inventory. When original digit PT data were copied from Colab, timestamps can change. Verify files against your original copy first, then explicitly enable `--accept-relocated-data` (metadata comparison still enforced; original content hash may not have been stored). Only use `--trusted-pt` for your own trusted original PT dataset if safe loading fails. `--train-missing-classifier` trains an independent digit evaluator in a NEW run, only on train data; default is no training. Missing source checkpoint is reported, not replaced.

## Experimental output

Original paper Sec. VI-B: 32x32 digits, 128x128 CelebA, nominal CR 0.1–0.9, SNR 3/10/18 dB, qualitative nominal CR .2/.7 and SNR 3. The paper defines CR as complex uses / source values, but the notebook parameter is a nominal bottleneck-width knob. Record both. Original Colab digit training used 100 epochs, baseline/face reconstructed schedule 20. No claim of exact author weights. Five comparison methods (MASCN, MDAN+DeepJSCC-V, CycleGAN+DeepJSCC-V, DeepJSCC-V no DA, native-target Retrained) use independent classifiers; same-input panels use four translation/control methods. Retrained reconstructs native target images and is NOT an input-to-target converter. Do not fabricate corresponding target ground truth. Only identity outputs have PSNR/SSIM/LPIPS. Full paper evaluation uses largest available balanced source-group sample and 3 channel draws. See per-ID manifests for actual n; CelebA balanced subset need not be 2,000. All valid samples are evaluated, not selected by test score.

Digits extreme CBR: fixed CR=0.1 MASCN checkpoint and frozen baseline codecs with a transmitted prefix of 8/16/32/64/128/256 complex symbols, zero-fill remaining latent; SNR -6,-3,0,3,10,18,27. Actual CBR k/3072. This is **out-of-distribution frozen-prefix diagnostic**, not trained adaptive low-CBR model; minimum reported CBR 0.002604. If trained low-CBR model is needed later, retrain a rate-adaptive architecture separately. `--skip-extreme` disables this task.

Direct diagnostics: source run already has full 2000x3 test metrics (129 conditions); do not repeat training. Latest and Selected use 16 fixed test IDs by default, twelve rate/SNR conditions, identity and four edit tasks, actual model previews and per-ID metrics. Set `--panel-n` higher in a separate output if desired (up to 2000; individual evaluations are expensive). Initial/Selected/Latest codebook usage uses 256 fixed test images, 3 representative CBR x 3 SNR, one draw, identity+four edits pooled per cell. A TorchDispatch instrumentation of the original direct link observes integer assignments only, reconciles counts with actual channel uses and rejects ambiguous/mismatching source sites. Source callsite and count diagnostics are saved. It does not infer usage from coordinate density. If the source implementation is not compatible or preview code fails on single IDs, inspect logs; source/API cannot be fully verified without H200. An explicit `--assignment-line` can resolve ambiguity AFTER inspecting source. No fake histograms.

Plots: all recorded PSNR, accuracy, SSIM, LPIPS against actual CBR and recorded SNR, PNG + vector PDF + exact plotted CSV. Selected vs Latest, source histories, BER/power, coordinate and effective codebook diagnostics. Channel transfer native AWGN/flat/TDL are separate from direct/uncoded panels, since physical noise convention, classifier, checkpoint and test protocol may differ. No interpolated or guessed matched curves. Same-source native/Sionna fading panels are comparisons of different channels; exact same-AWGN equivalence beyond prior preflight remains an explicit follow-up if required. Additional native 280k server report CSVs are discovered and preserved separately. Existing transfer image grids can be retrieved from its original paper_figures folder. Latency: paper pipeline CUDA event timing includes classifier (excludes disk and metrics); direct net-forward timing only when true forward hooks fire. Do not claim RF latency or over-the-air validation.

## Status and results

```bash
cd ~/sclee/JSAC
.venv-sionna/bin/python MADeepSC_Release_Eval_H200/launch.py \
  --workspace "$PWD" --out runs/release_eval_v1 --stage status
tail -n 80 release_eval.log
ls -lh runs/release_eval_v1/logs/
```

Status distinguishes BLOCKED_ASSETS, failed, queued, complete_process. A finished process does not imply full result coverage: check each COMPLETE.json, missing.json and symbol_usage_verification.json. GPU diagnostics use original code hash and source hashes and exact checkpoint SHA; failures are intentional rather than using mismatched models. `RUN_STATUS.json` contains final process states. Output:

- `inventory/`: paths, existing weights, source availability, existing digit low-CBR candidates.
- `digits_paper/`, `celeba_paper/`, `digits_extreme/`: full per-cell `cells/*.csv.gz`, summary metrics, sample selection and qualitative folders; data split and checkpoint fingerprints, parameter/latency records.
- `direct/<job>/`: per-ID private review, symbol usage counts and verification, parameter/latency if measured.
- `figures/`: plots by experiment, combined comparison panels, constellation coordinates/distance and usage, direct qualitative grids.
- `review_metrics.zip`: compact numeric results/status; excludes huge per-cell tables and weights.
- `review_figures.zip`: numeric PNGs only (no face qualitative panels).
- `review_private_images.zip`: optional local review image ZIP, not cleared for public publication. Inspect size; if huge, send only chosen panels/manifest. Raw per-image CSVs remain on server.

## Optional new training, ONLY if missing original weights

`train_missing.py` wraps actual notebook modules (`legacy/`) and writes new training outputs. Do not overwrite trained runs. For example, with an already verified digit MASCN root:

```bash
CUDA_VISIBLE_DEVICES=0 .venv-sionna/bin/python -u MADeepSC_Release_Eval_H200/train_missing.py \
  --dataset digits --data /path/to/4-digit-dataset \
  --digit-root /path/to/existing/digit-MASCN-run \
  --out runs/release_missing_digits --methods MDAN 'CycleGAN (DA)' \
  > release_train_digits.log 2>&1 &
```

This trains requested adaptation baselines and needed native JSCC banks with notebook settings; if all digit MASCN weights are absent, omit `--digit-root` and use `--digit-mascn` (100 epochs by default). For face training use `--dataset celeba --data /path/to/CelebA --out runs/release_missing_celeba`, GPU1, 20 epochs by default. These may take substantial time. Check actual missing.json first. New outputs are separate and not silently mixed into old models. If user wants to combine old and new, validate configuration/data and choose a complete consistent bank. No automatic retraining by default.

## Private release staging

```bash
.venv-sionna/bin/python MADeepSC_Release_Eval_H200/stage_assets.py \
  --workspace "$PWD" --eval-out runs/release_eval_v1 --out release_private_stage
```

Collects existing actual server sources, model weight path/sha256 manifest, selected data manifests, environment lock and GPU evidence. `--copy-weights` explicitly copies weights to private staging, can require many GB. No HF repo IDs or links are fabricated. Review source code, source dependencies, secrets, rights and checkpoint inventory. Apache-2.0 for own code requires author approval and third-party license compatibility; article license not code license. Do not redistribute restricted original CelebA/digit files, face panels or weights without clearance. See `docs/RELEASE_CHECKLIST.md`, `docs/RESEARCH_FINDINGS.md`, `docs/DATASET_AND_MODEL_CARD.md`.

## QA / limits

Local CPU synthetic tests checked paper protocol routing, native-target filtering, actual digit prefix output, symbol index count reconciliation, file inventory and real coordinate plots. Historic aggregate CSVs and actual coordinates were imported and hashed. We have not run on H200 or loaded actual remote weights. The direct worker interface is taken from the prior Long package, which is present on server but not in the currently attached files. Mandatory checks fail closed if incompatible. Original source/evaluator/data may be absent from H200. Inspect audit and logs before concluding a full reproduction. This package covers image semantic communication; LLM prompt-compression deliverable and Q1 submission/cost/research-time evidence are tracked separately, not produced by this code.
