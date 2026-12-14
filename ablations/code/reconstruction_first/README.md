# CelebA Reconstruction-first MASCN — H200 1–7

New experiment, not a continuation of the old checkpoints. The exact previous `CelebA_VariableRate_H200.zip` was not accessible when creating this package. The original repository-derived model extracts and Colab reproduction source were recovered, and the previous evaluation manifest defined the physical CBR. The new variable model is a reimplementation using those source layers, not an exact copy or checkpoint-compatible revision of the previous variable model. No previous run is deleted or overwritten. Original MASCN comparison here means **original-loss variable MASCN**, not a numerical reproduction of all paper models.

## Start

Use the existing working CUDA PyTorch and matching torchvision environment. Do not reinstall CUDA/PyTorch. Install additional dependencies (LPIPS uses pretrained AlexNet weights; cached weights or network access are required). Run from the project folder that contains `runs`.

```bash
unzip CelebA_ReconstructionFirst_H200.zip
python -m pip install -r CelebA_ReconstructionFirst_H200/requirements.txt
DATA_DIR=$(python -c 'import json; d=json.load(open("runs/celeba_h200_variable_lowrate_v1/config.json")); print(d.get("data_dir") or d.get("data") or "")')
echo "$DATA_DIR"
ls -lh "$DATA_DIR"
nohup python -u CelebA_ReconstructionFirst_H200/launch_reconstruction.py \
  --data "$DATA_DIR" --out runs/celeba_h200_reconstruction_first_v1 \
  --gpus 1,2,3,4,5,6,7 --batch 64 --stage all > reconstruction_7gpu.log 2>&1 &
```

If `DATA_DIR` is wrong, set it manually to the folder containing CelebA's `list_attr_celeba.txt` and `img_align_celeba.zip` or `img_align_celeba/`. Use a new `--out` if any immutable config changes. `--until-g 5000` is an optional early pause; all long-budget LR/phase schedules remain unchanged. Resume with the same `--out --gpus ... --stage all` and no stop option. All stages require GPU 1–7 to be free except CPU prepare/report/status; the launcher maps physical indices to UUIDs, never uses GPU0, never terminates someone else's process. Only one launcher per run. `kill -TERM <launcher_pid>` forwards termination to children; GAN/codec checkpoints save at update boundaries, classifier resumes at the last completed epoch; cache preparation may not immediately stop. No promise about runtime or memory until H200 execution.

## Main models and budgets

| Physical GPU | Job | G/codec optimizer updates | D updates |
|---|---|---:|---:|
| 1 | Reconstruction-first, seed 1 | 280000 | 800000 |
| 2 | Reconstruction-first, seed 2 | 280000 | 800000 |
| 3 | Late adaptive task, seed 1 | 280000 | 800000 |
| 4 | Late adaptive task, seed 2 | 280000 | 800000 |
| 5 | Original-loss variable MASCN, seed 1 | 280000 | 1400000 |
| 6 | Generic perceptual JSCC, then generic MSE JSCC | 280000 each | 0 |
| 7 | MDAN without channel | 160000 | 800000 |

The first four arms use the same G budget and D:G 5:1 after pretraining. Original-loss control has no reconstruction-only phase and consequently more D updates; this is NOT equal compute. Paired seeds match initialization, training batch draws and channel condition random seeds; GPU nondeterminism is not eliminated. Each update draws a batch uniformly without replacement within that batch; across updates sampling is with replacement. The default is FP32 parameters and gradients, TF32 acceleration on CUDA (disable with `--no-tf32`). GP in FP32; no mixed precision required. Actual peak VRAM is untested. GPU caching of uint8 data uses ~9.3 GiB per full cache and leaves 28 GiB headroom at allocation; this is not an OOM guarantee. `--no-gpu-cache` disables it for a new run.

## Reconstruction priority and gate

1. G 0–120k: identity-only reconstruction, no GAN, domain or pragmatic loss, no source labels in the input. MSE on [0,1] with weight 40–80 depending on log rate, L1 on [0,1] with weight 10, LPIPS with base weight 2 and higher emphasis at difficult conditions. LPIPS gradients on 16 random batch examples (not a random network); MSE/L1 on whole batch.
2. G 120k–240k: retain direct reconstruction every G update, add weak WGAN generator adversarial and domain BCE (both ramp to 0.1 during first 20k G), cycle L1 weight 5, same-domain conditioned MSE weight 10. D receives full WGAN-GP and weak domain loss. No pragmatic loss.
3. G 240k–280k: continue direct reconstruction and all phase-2 losses. Only late-task arms may activate frozen teacher loss, ramp maximum 0→0.05 over 20k eligible G updates. Each image gets `cap * h_rate * h_snr`, with h_rate = 1-log(u)/log(172), h_snr=clip((18-SNR)/24,0,1). At highest CBR or SNR >=18 dB, extra task weight is zero. Final decoder convolution's task-gradient norm is capped at 10% of direct-reconstruction gradient norm; this is a local proxy and NOT a whole-network guarantee.

The gate compares full fixed validation sweeps against the arm's saved G120k reconstruction reference and the generic perceptual JSCC's G120k reference (same validation IDs). Four rate/SNR strata plus anchor conditions (u1/-6, u1/3, u172/18). Default tolerance: PSNR no more than 0.75 dB lower, SSIM no more than 0.03 lower, LPIPS no more than 0.03 higher. If either reference is missing or any condition group fails, pragmatic weight remains zero and direct reconstruction weight becomes 1.5x in phase 3. Gate rechecked on full validation sweeps; both reconstruction-first arms apply same repair rule, but only late-task arms may activate task loss. No forced task activation; `task_active_g=0` is a legitimate outcome. No test data used for gates. Reference is matched pretraining budget, not a claim to beat the best fully trained baseline. Gate and loss histories are saved. Task optimization can still alter other layers or metrics. Fine-tuning is not claimed to improve restoration until measured.

## Rate, SNR, split, and baselines

Full 128x128 RGB CelebA: random 2,000 test + disjoint 2,000 validation + 198,599 training. Original center crop 178 -> 128, random horizontal flip in training. Teacher and evaluator independently trained with different seeds, selected by validation macro balanced accuracy; both freeze, evaluator is never optimized with GANs. Same attribute labels for domain and pragmatic head in reconstructed original-loss model, because unpublished distinct classifier implementation is unavailable.

Physical complex CBR u/384, u={1,2,4,8,16,24,36,48,64,96,132,172}; 128–22016 complex symbols per image. Fixed 48x32x32 latent rearranged into 192x16x16 prefix planes. Inactive planes zero and no noise, active real coordinate power 1 (complex power 2), real noise variance 10^(-SNR/10), actual complex SNR as specified. Known rate/SNR and target condition control metadata not counted. Encoder/decoder use public StarGAN-derived residual/AF layers, per-image InstanceNorm, joint rate/SNR conditioning, signed latent, no first decoder normalization; identity has explicit no-edit mode with no attribute labels. Rate sampling 60% first six rates, 40% remaining; SNR sampling 50% uniform integer -6..3 dB and 50% 4..27 dB, independent per example. Evaluation SNR -6,-3,0,3,10,18 dB; -6 is trained, not OOD. No guarantee of exact source identity at 128 complex uses and -6 dB.

After main jobs, seven native-domain JSCC codecs (Black, Blond, Brown hair, Male, Female, Young, Old) are trained on their respective real domain data, 280k MSE updates per domain, in parallel on GPUs 1–7. They remain frozen during MDAN inference. Main and domain stages are sequential by default. Comparisons: generic MSE JSCC, generic perceptual JSCC, MDAN+generic frozen JSCC, MDAN+domain frozen JSCC, domain JSCC no DA (target-domain codec on unconverted source), domain JSCC retrained/native (source/native domain codec, scored on native attribute labels). Native accuracy and requested-edit accuracy are plotted separately, not as equivalent tasks. For identity, native bank uses first positive hair category or gender; no-DA and retrained-native identity share that bank selection and therefore duplicate curves. Original-loss identity uses source attribute labels as in original MASCN; new primary identity does not. Edited images receive requested target vectors (including other GT source attributes) as in earlier experiment; this is a label-conditional benchmark. CycleGAN DA is not retrained in this package. Original author pretrained DeepJSCC-V weights not included. These are matched-rate reconstructed baselines, not exact paper figures.

## Evaluation and status

```bash
python CelebA_ReconstructionFirst_H200/launch_reconstruction.py --out runs/celeba_h200_reconstruction_first_v1 --stage status
python CelebA_ReconstructionFirst_H200/launch_reconstruction.py --out runs/celeba_h200_reconstruction_first_v1 --stage live-report
```

Early G100/500/1000/2500/5000 and each 5k G: quick validation on 4 rates and 3 SNRs (up to 28 balanced examples). Each 20k G and phase boundary: full 12x6 sweep (up to 112 fixed balanced examples), with `full_latest_*.png`, `quick_latest_*.png`, `learning_latest.png`, per-step generated image grids in each job. Pretrain evaluates reconstruction only; edit metrics begin after adaptation starts. Validation samples for quick/full differ, never mix their points in full learning curves. Checkpoints at least every 2k G, at all eval points, and phase boundaries. `status` reports historical whole-run ETA and phase-specific ETA; phase speeds change, evaluation time is separate. Main jobs have unequal budgets and elapsed time. Main report compares paired seed runs only at common full-sweep G count. Final test uses 2,000 all test images, separately balanced non-overlapping group subset, 12 rates x 6 SNR, 3 noise draws. Full inference is expensive. Final per-condition CSVs resume from saved results. Independent seeds summarized with mean/SD, no significance claim. PSNR/SSIM/LPIPS identity reconstruction only, not fictitious paired edited-image PSNR. Native and edit metrics distinct.

Stages `prepare`, `classifiers`, `train`, `domain-bank`, `evaluate`, `report`, `live-report`, `status` support separate runs. `--stage evaluate` requires every model complete; `--stage report` with some completed jobs generates a clearly marked partial report. Final `paper_figures.zip` includes curves, qualitative grids, seed CSVs, gate history/config manifest. Model weights excluded. No automatic comparison to old results under unmatched protocol.

## Validation

CPU synthetic integration tests (`test_smoke.py`, `test_eval_only.py`) passed: active symbol count, power normalization, inactive noise/gradient zero, paired training update paths, teacher/evaluator training path with tiny classifier, stage transitions, checkpoint resume, gate failure/activation, gradient cap, final/native/DA evaluation, CSV aggregation, PNG generation, partial report. Tests use reduced widths/steps and a synthetic perceptual proxy; real AlexNet LPIPS, real CelebA performance, full 72-condition runtime, H200 VRAM and GPU scheduling not executed here. The numerical thresholds, schedule and architecture changes are design choices to verify, not proven optimal. Do not interpret synthetic tests as benchmark results.
