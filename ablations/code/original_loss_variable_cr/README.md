# CelebA Variable-CR MASCN (paper-range reconstruction)

This package reconstructs Algorithm 1 and Section VI-B of D. Won et al.,
"Multidomain Adaptive Semantic Communications," IEEE JSAC, 43(7), 2506–2517,
2025. It uses the CelebA encoder/decoder architecture extracted from the supplied
public source at commit `f68a443cfe0d892586a4f71d36ad15a535b020d9`.
It is a post-publication, algorithm-aligned reproduction, not an exact copy of
unreleased weights/implementation. Do not present its results as original paper
measurements. The source repo's licence and third-party dataset/weight terms must
be reviewed before public redistribution.

## Scope

One new CelebA variable-rate MASCN, trained from random initialization; no
separate models per CR. Existing fixed-rate, Reconstruction-first 280k, Late
Task, Sionna, and Four Digits experiments are not modified or imported. This
package provides the missing paper-range MASCN and a new independent evaluator;
it does not retrain the four separate comparison systems (MDAN, CycleGAN,
DeepJSCC-V and native retrained reference) or Sionna branches. In particular,
previous baselines should not be overlaid as fair comparisons without checking
actual CR, Es/N0, split, evaluation model, and task protocol. Current test rows
can be evaluated alongside matched baseline runs later.

## Paper-aligned training

* 128x128 RGB, center crop 178x178, bilinear resize, [-1,1], training-only
  deterministic horizontal flips.
* 202,599 images: random seed 1234, exactly 2,000 held-out test images; 200,599
  GAN training images. The paper does not specify a random seed; 1234 follows the
  public notebook. Unlike the notebook's off-by-one test count, exactly 2000.
* One uniform continuous CR sample in [0.1,1.0] and SNR sample in [0,27] dB per
  minibatch. Batch size 16, 20 epochs, drop last incomplete batch.
* 12,537 D updates/epoch, 250,740 D updates total and 50,148 G updates (5:1).
* Adam (beta1=.5, beta2=.999), LR 1e-4 during first 10 epochs, linear decay to
  zero over final 10 (last update uses the pre-update LR, which approaches 0).
* WGAN-GP implementation of adversarial training from the notebook (GP weight 10).
  Domain classification 1, cycle L1 10, pragmatic classification 1 as paper.
  D pragmatic loss uses real original labels; G pragmatic loss uses requested
  target labels (paper equations 12–15). The public notebook's inconsistent
  triple-output loop and contradictory original/target losses are not copied.
  Domain BCE is summed across attributes, divided by batch size. Pragmatic BCE
  is averaged over examples and attributes; these reductions are reconstructed
  conventions. A third independent five-logit head is added to the public
  two-head discriminator to implement the paper's pragmatic branch.
* Same five attributes: Black_Hair, Blond_Hair, Brown_Hair, Male, Young. Shuffle
  full five-attribute vectors within each training minibatch to form targets.
* Original SNR attention blocks, residual blocks, and image resolution retained.
  The original bottleneck has up to 48 real channels; 96 real channels at
  32x32 are needed for actual k/n=1.0, with n=3*128*128=49,152. This package
  enlarges the compression/decompression layers and applies a prefix of
  2*round(CR*n) real values (one pair per complex symbol). It uses the same
  trainable weights for all CRs, transmits only the prefix and zero-pads the
  received prefix. Inactive coordinates never see noise. This is a practical
  reconstruction of semantic prioritization, not a claim that the authors used
  this exact prefix mask. CR affects the channel prefix; no new CR attention
  module is invented. Receiver is assumed to know the rate budget; signalling
  overhead is not included. Per-example active real-coordinate power is 1
  (complex Es=2 except all-zero input); independent Gaussian real noise variance
  10^(-SNR/10) gives physical Es/N0. This differs from original repo's real noise
  convention. Actual CR and requested CR are logged for every D update.
* FP32 tensors, TF32 acceleration enabled by default on H200. `--no-tf32` for a
  separate strict-numerics run. No mixed precision by default. Single seed.
  Training checkpoint and RNG restore implemented, deterministic epoch order
  and flips; bitwise GPU reproducibility is not guaranteed.

## Server execution

Data are expected in `~/sclee/JSAC/datasets/CelebA`, the path found in your
previous experiment inventory, with `list_attr_celeba.txt` and either extracted
JPEGs (`img_align_celeba`, `images`, etc.) or `img_align_celeba.zip`. Set `--data`
explicitly if relocated. No network download of dataset. A new ~10 GB uint8
preprocessing cache is created in this run, with source and split fingerprints;
allow space for checkpoints, optimizer state and reports (at least 15 GB free
recommended). Existing datasets and checkpoints are read-only.

```bash
cd ~/sclee/JSAC
unzip -n MADeepSC_CelebA_Variable_H200.zip
source .venv-sionna/bin/activate
.venv-sionna/bin/python -c 'import torch,torchvision,lpips,numpy,pandas,matplotlib,PIL; print(torch.__version__,torch.cuda.is_available())'
.venv-sionna/bin/python MADeepSC_CelebA_Variable_H200/launch.py --stage audit
nvidia-smi
nohup .venv-sionna/bin/python -u MADeepSC_CelebA_Variable_H200/launch.py \
  --workspace "$PWD" --data "$PWD/datasets/CelebA" \
  --out runs/celeba_paper_variable_v1 --gpus 0,1,2 --stage all \
  > celeba_paper_variable.log 2>&1 &
```

GPU indices can be changed to any currently idle GPU set (e.g. 3,4,5). The
launcher maps physical GPU indices to UUIDs and refuses busy GPUs. First GPU
runs one GAN, second runs independent evaluator in parallel (one GPU means
sequential). After both finish, three SNR evaluation shards are distributed
across available GPUs. Extra GPUs beyond three are not needed for the default
single-model experiment. This avoids changing the paper's global batch size or
introducing distributed GAN optimization differences. GPU2 may be idle during
training; no claim of 3-GPU training speedup. Actual runtime depends on training
and evaluation throughput.

Real-GPU preflight checks min/max rate forward, physical symbol count/power,
actual LPIPS AlexNet v0.1 and one complete D/G update. If pretrained LPIPS assets
are not cached, PyTorch may need to download AlexNet weights; fail rather than
replace the metric with an untrained proxy. In case of missing modules, install
only the missing dependency into `.venv-sionna` (e.g. `python -m pip install
lpips` using that interpreter), not a new torch build over a working GPU env.
This paper reproduction uses native PyTorch AWGN, not Sionna PHY.

Status and reports:

```bash
watch -n 5 '.venv-sionna/bin/python MADeepSC_CelebA_Variable_H200/launch.py --out runs/celeba_paper_variable_v1 --stage status'
tail -f celeba_paper_variable.log
.venv-sionna/bin/python MADeepSC_CelebA_Variable_H200/launch.py --out runs/celeba_paper_variable_v1 --stage live-report
```

Checkpoint every 1000 D updates and at each epoch, training-monitor evaluation
every 5000 D updates and at final. Monitor uses fixed training images, not
held-out test; it is explicitly labelled, never used for model selection.
Independent accuracy appears in monitor once evaluator training is finished.
Resume after interruption by rerunning the same all-stage command. Do not start
another launcher while first is running. `--stage train` only fits both models;
`--stage evaluate` evaluates trained models; `--stage report` regenerates full
reports without GPU. A different `--epochs`, seed, TF32, data path, etc. requires
a different output directory. `--epochs` may be used for separate longer-training
experiments; the default 20 epochs is the paper recipe. `--no-private-images`
can be used on a new run to omit face panels.

## Independent evaluator and evaluation

The ResNet-18 attribute evaluator starts from random initialization, trained on
training images only (15 epochs, AdamW, batch 64). Hold out 2,000 images from its
training population for validation, select the highest macro balanced accuracy;
GAN still uses all 200,599 non-test images. Neither evaluator nor GAN uses test
images during training. This evaluator is not the paper's unpublished classifier
or necessarily identical to the earlier CelebA evaluator; clean-test per-attribute
accuracy is recorded. Final GAN weights are fixed at 20 epochs, not test-selected.

* 9 CRs 0.1..0.9 x 3 SNRs 3/10/18 dB x 2,000 test images x 3 independent channel
  noise realizations x 5 requests (identity, black, blond, gender flip, age flip).
  Expected 810,000 per-image rows. Technical noise draws are not independent
  model-training seeds. Same fixed IDs for every cell.
* Report both all 2,000 randomly held-out images and a disjoint balanced subset
  assigned to the seven attribute source groups (hair3, gender2, age2). Group
  construction is an explicit reconstruction of the paper's balanced test
  protocol, not the authors' unreleased split. No double-counting overlapping
  attributes. Inspect `cache/split.json` for exact IDs. No metrics invented if a
  subgroup has no changed examples.
* Identity PSNR (per-image, 120 dB cap), Gaussian SSIM, AlexNet LPIPS v0.1, MSE.
  No pixel-reference PSNR on attribute edits because a ground-truth edited
  image is unavailable. Identity accuracy is exact all-five match; per-attribute
  mean is also saved. Edit accuracy is requested attribute correctness, with
  changed-only, non-target preservation, predicted/target attribute vectors and
  measured transmit energy. Hair edits set the three hair bits mutually
  exclusive, but primary accuracy checks the requested hair bit.
* Paper-style Fig. 6 target-accuracy panels; CR/SNR curves; training and sampling
  plots. Same eight test inputs at CR .2/.7 and SNR 3 for private panels, plus
  fixed training-monitor panels. Private image files are not intended for
  redistribution without confirming CelebA's terms.

## Output

`runs/celeba_paper_variable_v1/`: `config.json`, `cache/READY.json`,
`cache/split.json`, `checkpoints/{latest.pt,final_gen.pt,final_disc.pt,rate_sampling.csv,train_log.csv}`, `classifier/{latest.pt,best.pt,validation.csv}`,
`evaluation/snr_*/cr_*.csv.gz`, `paper_figures/metrics.csv`,
`paper_figures/summary.csv`, `live_report/`, `environment/`, `logs/`,
`weights_release/`, `checkpoint_manifest.csv`, `RUN_COMPLETE.json`.

Send `review_metrics.zip` first, plus `review_figures.zip` and optionally
`review_private_images.zip`. Archives omit weights and raw images/cache (the
private panels archive alone contains face images). Actual learned model files
remain in `weights_release/`, with SHA-256 recorded. No upload to GitHub or
Hugging Face is performed. Use `infer.py --help` for single-image inference.

## Verification scope

`test_local.py` runs a synthetic 40-image CPU fixture with reduced GAN width and
one epoch; actual variable-prefix channel, D/G losses, resume, independent
ResNet-18 training, evaluation, charts, archive/weight export are exercised.
LPIPS is replaced only inside that test by a proxy, never in production. This
is not a benchmark. Actual full-width H200 training and actual CelebA/LPIPS
were not executed in the authoring environment; the server preflight is mandatory.
