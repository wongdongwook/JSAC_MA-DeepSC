# MA-DeepSC CelebA: seven H100 loss-supervision ablations

## Scope
This is a Linux multi-GPU experiment package derived from the actual previous `CelebA_Monitored_Ablation.zip`. It reuses the existing repository-derived MASCN encoder/decoder, discriminator and channel code, with no original checkpoint overwrite. It is a new controlled single-CR experiment, not the complete Fig. 6/7 sweep and not a claim of matching the unpublished original task classifier. In this package the term task classifier refers to CelebA's five-label pragmatic attribute classifier (not a text classifier).

One independent process is assigned to each physical GPU (nvidia-smi indices 1--7); no DDP, no GPU 0 use through the launcher. The launcher refuses GPUs that already have compute PIDs, inherited masks that prohibit a requested device, or duplicate arm indices. Device mapping is by GPU UUID. It never kills existing GPU jobs. Only the child processes launched by this invocation are stopped on Ctrl-C/SIGTERM. There is no cluster-wide reservation; use an allocated server/shell and coordinate with other users.

## 1. Data and environment
Use the existing CUDA PyTorch/torchvision environment on the H100 server. Do not reinstall CUDA or torch just for these experiments. Install missing Python dependencies from `requirements.txt`. The local data path must contain the official full CelebA 202,599 aligned JPGs (or ZIP) and `list_attr_celeba.txt`. Supported layout:

```
/path/to/CelebA/
  img_align_celeba.zip
  list_attr_celeba.txt
# or
/path/to/CelebA/
  img_align_celeba/000001.jpg ...
  list_attr_celeba.txt
```

Copy the original verified files already prepared in Drive to the server. Do not use Colab Drive paths on Linux. The ZIP is extracted once under `<out>/cache/` before starting parallel workers. Prefer local NVMe extracted data to avoid the seven-process JPEG I/O bottleneck. Use only under the dataset's research-use agreement. The code checks dataset counts, sample IDs/labels and annotation hash. It does not independently checksum all extracted JPEG bytes; use the original verified archive. No downloader is used here.

## 2. Launch

```bash
unzip MADeepSC_H100_7Ablations.zip
cd MADeepSC_H100_7Ablations
python -c 'import torch,torchvision; print(torch.__version__,torchvision.__version__,torch.cuda.is_available())'
nvidia-smi
pip install -r requirements.txt  # if missing dependencies; keep your existing venv

nohup python -u launch.py \
  --data /path/to/CelebA \
  --out runs/celeba_h100_cr07_seed20261201 \
  --gpus 1,2,3,4,5,6,7 \
  --steps 15000 \
  > launcher.log 2>&1 &
```

Replace `/path/to/CelebA` with the actual server path. `--steps` is **per arm discriminator updates**, not epochs. Default 15,000 includes 5,000 warm-up steps, 5,000 ramp steps, then 5,000 steps near/at full task weight. For first smoke check use `--steps 1000` or `2000`; then rerun exactly the same command with `--steps 15000` or `20000`. Existing `latest.pt` is restored automatically. The 20-epoch LR schedule is fixed across budgets; changing the requested step budget does not change LR decay. A different seed, loss schedule, CR, data, or batch size requires a new `--out` directory. To run only some arms use `--gpus 3,5,6` (or any subset). Do not run the same output-arm concurrently. Physical GPU 0 is rejected. One process sees its GPU as logical `cuda:0` inside PyTorch; this is intentional.

If the original CelebA evaluator checkpoint from the previous Drive run is available on the server, add:

```bash
--evaluator-checkpoint /path/to/old_celeba/checkpoints/classifier/best.pt
```

It is imported only if the saved training/validation ID and label signatures match. Otherwise the default trains an independent ResNet18 evaluator. A separate MobileNetV3-small task teacher is trained once on real training images, then frozen. New classifiers are trained for 10 epochs, using an internal 5% validation split within the GAN training pool, selecting best mean per-attribute balanced accuracy. The original 10% classifier validation partition is removed from all new GAN training; fixed live validation is sampled from that partition. The original 2,000-image test split remains untouched. When importing the old evaluator, its old validation partition overlaps live monitoring (this is GAN-held-out monitoring, not a fresh classifier test). Real clean balanced accuracy is printed and recorded; low balanced accuracy warns and should prompt review before interpreting frozen teacher results. Classifier preparation runs once on the first chosen GPU before launching all seven GAN arms. It can be a substantial one-time cost; use `--prepare-only` to separate it. Existing verified classifier weights are reused when repeating the same config.

`--lpips` enables true pretrained AlexNet LPIPS during live and chosen-checkpoint evaluation; it may need internet access for official pretrained weights. Without it LPIPS is NaN, never a proxy. PSNR, SSIM and qualitative previews are always enabled. If using it, include the flag from the first invocation, including all resumes. All other numerical settings stay unchanged. Source file hashes are part of the run config. Do not edit the source of a run in place.

## 3. Hypotheses and controlled design

| GPU | Arm | Domain lambda | Task lambda | Task classifier |
|---:|---|---:|---:|---|
|1|original_joint|1|1|co-trained D pragmatic head|
|2|very_weak_joint|1|0.01|co-trained D pragmatic head|
|3|no_task|1|0|off|
|4|weak_domain_no_task|0.1|0|off|
|5|frozen_constant|1|0.05|separate pretrained frozen teacher|
|6|frozen_curriculum|1|0 to 0.05|separate pretrained frozen teacher; delayed|
|7|joint_curriculum|1|0 to 0.05|co-trained D pragmatic head; delayed|

Every arm starts with exactly the same G/D initial parameters (including the inactive pragmatic head), fixed nominal CR 0.7, full architecture width 64, 128x128 input, batch 16, Adam lr 1e-4 beta=(.5,.999), cycle weight 10, GP weight 10, G every fifth D update, random training SNR integers 0--27 dB, original repository real AWGN power convention (P=2). Domain BCE is sum across attributes / batch; task BCE is elementwise mean, as in previous implementation. These are not comparable raw loss scales. The frozen teacher never enters either optimizer; its gradients flow only to generated pixels and G. D's domain classification head still trains in all seven arms; in arms 3/4/5/6 its separate pragmatic head does not receive a task loss. The teacher and evaluator are separate models with separate parameters and no generated-image fitting. Their architecture differs, so comparison of joint versus frozen is a comparison of supervision designs, not an isolated proof that freezing alone is causal.

For GPU 6/7: with zero-based step `s`, task weight is `0.05 * clamp((s - warmup)/ramp, 0, 1)`. Default `--warmup 5000 --ramp 5000`. First 5,000 D steps correspond to only 1,000 G updates: exploratory, NOT a guarantee of full reconstruction convergence. Use live grids to decide whether longer warm-up is warranted. A longer predefined curriculum can be run in a new output directory with e.g. `--warmup 30000 --ramp 10000 --steps 45000` while keeping the other settings identical. Do not change these parameters mid-resume. GPU 3/6/7 are deliberately identical during the zero-task warm-up (up to GPU numerical nondeterminism); meaningful schedule comparison is after activation. At a validation boundary, logged lambda is the weight for the next update; train_loss.csv logs the actual applied weights.

This experiment keeps both InstanceNorm evaluation modes (`running_stats` and `input_stats`), primary comparison predeclared as per-image `input_stats` to match training normalization, SNR 3 dB. Both modes are reported at 3 and 18 dB. This does not assume the earlier failure was caused by normalization or task loss. GPU 1/2/3 test task scale, 3/4 domain scale, 5/6 constant vs delayed frozen supervision, 6/7 frozen vs joint delayed design. GPU 3 is not free of all classification: domain BCE remains. The frozen teacher receives the target attribute vector, same as the joint task head; the unpublished original task-label protocol is not known.

## 4. Monitor while training

```bash
tail -f launcher.log
tail -f runs/celeba_h100_cr07_seed20261201/logs/prepare.log
# after shared preparation:
tail -f runs/celeba_h100_cr07_seed20261201/logs/06_frozen_curriculum.log
python status.py --out runs/celeba_h100_cr07_seed20261201
```

`status.py` uses CPU only and displays saved progress, latest per-arm metrics, and common-step comparisons (only active/result-bearing arms; do not treat incomplete arms as missing zero scores). It writes comparison plots/CSV. Use `watch -n 60 python status.py --out runs/celeba_h100_cr07_seed20261201` or rerun it periodically. Early monitoring at step 0,100,250,500,1000,2000,3000,5000,7500,10000,12500,15000,20000, etc.; exact target boundary also monitored. Latest checkpoint every 500 D steps plus each monitor point. Snapshots at major milestones and final requested budget. Saved curves are actual outputs, not paper curve fits.

```
runs/.../
  READY.json, config.json, shared_validation.pt
  teacher_clean_live.csv, evaluator_clean_live.csv
  classifiers/{teacher,evaluator}/best.pt
  logs/{prepare,01_original_joint,...}.log
  01_original_joint/
    status.json
    latest.pt                      # G/D, optimizers, step and histories
    snapshots/g_0005000.pt         # G-only milestone weights
    train_loss.csv                 # raw/weighted loss, actual weights
    validation.csv                 # per target, SNR and normalization
    summary.csv
    gradient_probe.csv             # weighted norms/cosines vs cycle, final conv proxy
    previews/step_0000500.png      # fixed validation images, target edits and identity
    live_curves.png
  ...
  comparison/{same_step.csv,comparison.png,per_attribute_and_norm.csv}
```

Judge both changed-only task accuracy and non-target attribute preservation plus identity/cycle PSNR/SSIM/LPIPS and visual outputs. Changed-only excludes samples already matching a requested attribute. High classifier accuracy alone does not establish natural appearance or identity fidelity. Final-convolution gradient norm and cosine are diagnostic proxies only. No test-set-driven model selection or automatic early ranking. New evaluation uses a fixed balanced live subset of up to 84 distinct examples (12 per seven attribute groups), same IDs and noise seeds across arms. It is a preliminary subset, not precise population performance. Repeat promising variants with additional seeds and a larger validation subset before generalizing.

## 5. Optional chosen-model held-out evaluation
After choosing arm, checkpoint and normalization from validation, run a single declared checkpoint on the untouched balanced test set. Example only (choose based on results, not preassigned):

```bash
CUDA_VISIBLE_DEVICES=6 python evaluate_chosen.py \
  --out runs/celeba_h100_cr07_seed20261201 \
  --arm 6 --step 15000 --norm input_stats --confirm-heldout
```

Ensure GPU 6 is idle/allocated (the manual single-GPU evaluator is not the launcher). The chosen snapshot is verified. Tests SNR 3,10,18, one noise draw, one CR; report is not a full Fig. 6 sweep. Do not use test to choose other arms or norm modes.

## 6. Verification / limitations
Synthetic CPU tests with width=2, batch=2 verified all seven arms, exact same zero-task warm-up weights for arms 3/6/7, activated ramp and checkpoint resume, frozen teacher pixel gradients and no teacher parameter updates, both normalization modes, identity SSIM, preview and same-step comparison, mocked GPU busy/mask/UUID mapping. Separate synthetic JPEG test with tiny substitute classifiers verified data splitting, real-only preparation, reuse, weight hashes and validation isolation. Full-size H100 execution and genuine CelebA classifier/GAN convergence have NOT been run here. Actual GPU availability, disk space, LPIPS weights and server paths are unverified. No existing user's jobs, checkpoints, or server files were changed. The first experiments are diagnostics to choose a trustworthy setting, not a published benchmark result.
