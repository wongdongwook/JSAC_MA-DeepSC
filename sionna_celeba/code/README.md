# PADC-style MASCN Direct: 40k -> 120k continuation on H200 GPUs 3-7

## Purpose

This is a controlled longer-training experiment, not a new architecture or task-loss ablation. Continue the six completed jobs in `runs/celeba_padc_direct_v1` from their **latest 40,000-update** checkpoints to 120,000 cumulative joint updates (80,000 additional). Preserve the original image reconstruction, power, bit BCE and edit-distillation losses, sampling, learning rates, optimizer moments, source data and pretrained PHY. Do not start from selected (which may be 0/1k/5k/10k), and do not repeat random-bit warmup. The original v1 code and output are untouched. Source v1 code hash matches the supplied archive and completed result config. Source fingerprints and checkpoint signatures are checked on the server. The original straight-through temperature schedule has already reached 0.09 at 40k; keep it at 0.09 during continuation rather than jumping back up by stretching the schedule. This is an extension of the original 40k run, not a fresh run with an annealing schedule spanning 120k from the beginning.

## GPU assignment

| Physical GPU | Training and evaluation queue |
|---|---|
| 3 | Q16 Neural, then Analog Joint (sequential) |
| 4 | Q64 Neural |
| 5 | Q128 Neural |
| 6 | Q256 Neural |
| 7 | Q64 APP |

GPU 0, 1, 2 are never allocated. GPU3 runs two jobs serially so the analog control can receive the same 120k training budget. Frozen original analog (280k base) and Q64 neural-trained / APP RX cross-comparison are also evaluated. Each process sees the allocated physical GPU UUID as cuda:0. No unrelated jobs are killed. Launcher refuses occupied selected GPUs. All fits finish before starting the test phase. GPU3's queue may dominate runtime.

## Preserved settings

- Original reconstruction-first 280k source; direct finite alphabet with 1 active complex latent = 1 channel use, no scalar I/Q bit expansion, no LDPC.
- Batch 16, eval batch 16, original per-group LR (encoder 7e-6; decoder and conditioning 1.5e-5; constellation 3e-5; neural 1e-5).
- Original loss: reconstruction (MSE/L1/LPIPS per source code) + 0.05 power penalty + 0.001 bit BCE for neural receivers; clean edit teacher distillation weight 1 every fourth update. No new task/classification or adversarial loss. This isolates the change in training duration; it does not fix the prior accuracy degradation by design.
- CBR units 1,2,4,8,16,24,36,48,64,96,132,172 (actual CBR = units/384); SNR mixture 35% U[-6,0], 30% U[0,3], 35% U[3,27]. Same train-only power calibration and same validation IDs as v1 (previous results: 56 validation images).
- Validation at every 10k from 50k onwards and final target. Keep the original validation gate (high-SNR PSNR within 0.5 dB and changed-only accuracy within 5 percentage points of the initial model, as in v1), and original score. Previous selected model remains eligible, even if earlier than 40k. Save milestone weights at 40k, 80k and final 120k (or chosen target), periodic latest checkpoint every 250 updates, and selected checkpoint. No test-set selection. More training may improve PSNR while reducing task accuracy; compare both checkpoint policies.
- Full test: all 2,000 original test images, three channel draws per image, same test ID generation and old evaluator. 96 coarse rate/SNR conditions plus 33 additional dense conditions (129 total per series). Dense sweep 0:0.25:3 dB at the original three representative CBRs (units 1,16,132). Five targets per condition (identity + four edits). 6,000 image transmissions per target/condition, 3,870,000 per series. 8 series per full report including the two reference modes. Both latest and selected reports by default; exact identical checkpoint states are reused, as is the frozen analog reference. Full evaluation is expensive and is separate from training ETA; do not infer elapsed test time from training updates/s.
- The report contains original 96-cell balanced mean (`summary.csv`) separately from all sampled cells (dense points overrepresent selected SNR/rates). Report each checkpoint's actual steps, not just the target budget. One source seed, AWGN simulations, no RF hardware overhead, no claim of significant superiority. Calibration is on training data and measured test transmit energy is reported, rather than asserting exactly equal realized energy.

## Run once, from the original JSAC directory

```bash
cd ~/sclee/JSAC
unzip MADeepSC_PADC_Direct_Long_H200.zip
source .venv-sionna/bin/activate
nvidia-smi
nohup .venv-sionna/bin/python -u \
  MADeepSC_PADC_Direct_Long_H200/launch.py \
  --parent runs/celeba_padc_direct_v1 \
  --out runs/celeba_padc_direct_long_v2 \
  --gpus 3,4,5,6,7 --steps 120000 \
  --stage all --test-n 0 --test-repeats 3 --checkpoint both \
  > padc_direct_long.log 2>&1 &
```

`--stage all` automatically imports completed parent states, runs a real GPU preflight, trains, evaluates both full-test checkpoint policies and makes reports. Dense evaluation is default; `--coarse` omits the dense extras. `--checkpoint latest` runs only the fixed-budget full evaluation if compute is limited; `--checkpoint selected` runs only validation-selected evaluation. Default is both. `--steps` is a cumulative budget, not an additional budget; it must be greater than 40,000. Choose a new `--out` for a changed training budget; do not edit an existing config. The parent must contain the original completed six jobs, checkpoint files, validation manifest and source data; a results-only ZIP is not enough to resume training. Source model, cache, PHY and code paths are taken from the parent config. The launcher uses a shared lock on the old launcher lock, verifies source/checkpoint fingerprints, writes migrated copies into the new output, and never edits parent files. Staging directories for interrupted imports may be recreated. Requires several GB of additional disk storage for checkpoints plus evaluation previews.

Status / intermediate reports:

```bash
watch -n 5 '.venv-sionna/bin/python MADeepSC_PADC_Direct_Long_H200/launch.py --out runs/celeba_padc_direct_long_v2 --stage status'
tail -f padc_direct_long.log
.venv-sionna/bin/python MADeepSC_PADC_Direct_Long_H200/launch.py \
  --out runs/celeba_padc_direct_long_v2 --stage live-report
```

The log for preflight is `runs/celeba_padc_direct_long_v2/logs/gpu3_preflight_preflight.log`. Each worker has a separate log. A `queued` label on the analog row denotes its place in GPU3's queue, not a guarantee it is idle. After interruption rerun the same all-stage command with same output and options. Original 40k directory remains available. New partial test cells are retained and verified by manifests. A planned pause can be requested on first launch with `--until-step 60000`; rerun without it to resume (full test runs only once all fits finish). `--stage evaluate` alone reruns/resumes only full evaluation after all fits finish; `--stage report` regenerates reports from completed evaluation files.

## Results

- `review_test_n2000_r3_both_dense.zip`: combined report, recommended single upload. Contains both latest and selected metrics, figures, representative image montages, constellation and training histories, checkpoint comparison and paired condition deltas.
- `review_test_n2000_r3_latest_dense.zip`: fixed 120k budget comparison.
- `review_test_n2000_r3_selected_dense.zip`: validation-selected model comparison.
- `review_live.zip`: intermediate validation report.

All archives exclude weights and raw tensor arrays. `paper_figures/test_n2000_r3_both_dense/checkpoint_comparison.csv` compares 40k/80k/120k validation metrics and selected steps. Full test has all metrics, CBR and SNR plots, power and BER, representative domain-edit images, learned codebooks, and cliff summaries. Reports are descriptive; repeated channel draws are not independent training seeds.

## Verification scope

The original ZIP's code hash and uploaded parent result configuration were checked. CPU smoke test uses synthetic source model and mocked AWGN API. It verifies all six image-only gradient paths, exact migration of original model and Adam tensors, unchanged parent bytes, resumable continuation, latest and selected evaluations including identical-state reuse, and combined archive generation. Real H200 checkpoints and actual Sionna are on the user's server, not present locally. Mandatory preflight restores migrated states and optimizer, verifies source parity and finite nonzero gradients, and checks the actual evaluation callback. A failure stops before training; inspect worker log rather than deleting existing checkpoints. Synthetic test metrics in LOCAL_TEST_LOG.txt are not CelebA results.
