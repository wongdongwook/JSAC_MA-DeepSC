# MA-DeepSC + Sionna Autoencoder: uncoded digital link

## Goal and relation to the prior runs

Separate read-only experiment, to be run AFTER the SoftCliff run releases GPUs 3--7. No LDPC, no outer FEC encoder/decoder, no CRC, no ARQ and no coding-block padding in the transmitted path. The official Sionna Autoencoder notebook trains a constellation and a neural demapper with random uncoded bits and BCE; it adds an outer LDPC code for its default evaluation. Our earlier m2 PHY checkpoint was trained uncoded in the same spirit. We now use that checkpoint to transport actual quantized MASCN latent bits directly. The source checkpoint signature still contains K=768 and N=1536 from the previous package; these values are provenance only, not a code or framing operation in this run.

Reference: https://nvlabs.github.io/sionna/phy/tutorials/notebooks/Autoencoder.html (sections Neural Demapper and Trainable End-to-end System: Conventional Training).

The existing pretrained MASCN and PHY are frozen. This is not joint end-to-end training of the image encoder and learned modulation. GPU7 fits the image receiver only. No previous SoftCliff weights or results are required or overwritten.

## Actual path

Image -> frozen MASCN encoder (Reconstruction-first seed1, 280k G updates) -> rate mask and original latent normalization -> real 4-bit scalar quantizer -> bit mapper -> Sionna AWGN -> APP or pretrained neural demapper -> hard or soft dequantization -> frozen MASCN decoder (GPU7: optional receiver adapter and partial decoder fine-tuning). The mapper is a learnable constellation lookup, not a new continuous-valued latent encoder. Quantization is necessary to interface to this bit-input mapper.

| Physical GPU | Job | PHY | Dequantization | Training |
|---|---|---|---|---|
| 3 | qam_hard | fixed QPSK + APP | hard threshold | none; also evaluates analog equal-symbol and quantization-only references |
| 4 | learned_hard | pretrained m2 constellation + neural demapper | hard threshold | none |
| 5 | qam_soft | fixed QPSK + APP | soft posterior-mean approximation | none |
| 6 | learned_soft | pretrained m2 constellation + neural demapper | soft posterior-mean approximation | none |
| 7 | learned_soft_rx | same learned m2 | soft | receiver adaptation, maximum 3000 steps, validation selection |

GPU 0/1/2 are never allocated. Each worker sees only the physical GPU UUID assigned to it. The launcher refuses to start if selected GPUs are occupied, without terminating existing processes. The preflight runs on physical GPU3. The first four jobs evaluate while GPU7 fits and then evaluates. Same source classifier, image protocol and quantizer as SoftCliff. The learned QPSK checkpoint was originally trained for up to 30k random-bit BCE updates over Es/N0 -6..27 dB with a low-SNR-biased distribution. No new PHY training. The 16/64-QAM variants are deliberately not included in this controlled QPSK study.

## Rate accounting and comparison to coded experiment

Each latent unit u contains 128 complex values / 256 real values. Each real value is quantized with 4 bits, clipping at +/-3.5. Each QPSK symbol carries two bits. Therefore a unit uses 1024 payload bits and 512 transmitted complex symbols, with zero padding. For 128x128x3 source scalars, actual CBR = 512*u/49152 = u/96. No coding/padding overhead. This is a data-symbol-only budget, not a full radio waveform budget. Both PHYs use unit average constellation power over uniform labels, same Es/N0, and exactly the same bit mapping cost. Because image payload bits need not be uniform, the actual empirical symbol distribution may differ; uniform-constellation normalization is not a measurement of per-image transmit power. Analog native symbols have power 2 and noise variance scaled by the same factor; Es/N0 is the comparison axis. No CRC/headers/pilots included.

| u | Actual uncoded CBR | Evaluation |
|---|---|---|
| 1 | 0.010416667 | coarse; same latent length as previous coded u1 |
| 2 | 0.020833333 | coarse; same latent length as coded u2 |
| 3 | 0.03125 | dense; equal symbol budget to coded u1 |
| 4 | 0.041666667 | coarse; same latent length as coded u4 |
| 8 | 0.083333333 | coarse; same latent length as coded u8 |
| 9 | 0.09375 | dense; equal symbol budget to coded u4 |
| 16 | 0.166666667 | coarse; same latent length as coded u16 |
| 33 | 0.34375 | dense; equal symbol budget to coded u16 |

The three equal-CBR anchors correspond to 1536, 4608, 16896 transmitted complex symbols. u=3,9,33 were not in the original RF-v1 discrete training rate set; the codec accepts integer masks, but these results represent interpolation to unseen latent sizes. CSV explicitly marks this and flags analog matched rates unseen in training too. GPU7 training and validation use only previously trained latent units. When comparing coded and uncoded, distinguish same latent length (different physical rate) from equal actual CBR (different latent length); do not claim a pure LDPC effect from the latter alone. The old coded run has five CBRs, only these three are exactly matched by the dense uncoded grid. Same source test IDs and noise repetitions can be used across runs, but old evaluator seeds depend on latent size, so cross-run comparisons at different u are not paired noise draws.

The 3 dense rates evaluate -6,-3,0:0.25:3,6,10,18 dB (18 points); the remaining 5 rates evaluate -6,-3,0,1,2,3,6,10,18 dB (9 points). 99 conditions per series, 5 targets each. Identical IDs and channel seeds across uncoded digital methods. Each transmission is split into memory-bounded mapper chunks, not codewords or packets. `--symbol-chunk 1024` controls the maximum number of QPSK symbols per image per mapper call. Preserve this setting within a run. No LDPC BLER is reported. Payload BER and symbol error rate are calculated from the LLR signs; image-payload error fraction is not a codeword BLER. Bit BCE and mean LLR magnitude/confidence are reported; zero-error points are observed zero, not proofs of zero BER.

Soft reconstruction uses p_i = sigmoid(LLR_i). Under a factorized bit-marginal approximation, the old quantizer q -> 0.5*clip(q-8,-7,7) gives:

    E[z_q] = 0.5*(8*p0+4*p1+2*p2+p3-8+prod_i(1-p_i)).

This is not an exact joint posterior (learned-symbol bit marginals may be dependent, priors may not be uniform and learned LLRs may be uncalibrated). Hard vs soft changes image reconstruction, not transmitted bits or hard-sign BER. Removing FEC removes the LDPC waterfall mechanism but does not guarantee better PSNR or no sharp degradation. At high SNR coding may outperform uncoded transport despite its additional cost.

## Training / validation

GPU7 uses receiver-only fit: 1--500 adapter, 501--1500 adapter + decoder AFs, 1501--3000 also decoder tail, learning rates 1e-5/5e-6/2.5e-6. Receiver confidence is computed from the received demapper probabilities, never ground-truth errors. Freeze all transmitter and PHY weights, no gradients through the quantizer/demapper; image loss and clean edit distillation as in SoftCliff. Sample SNR 50% U[-6,0], 35% U[0,3], 15% U[3,18]. Sample previously trained latent units, low-rate preference. Validation on 3 seen units (1,4,16) x 7 SNRs, up to 112 balanced val images; choose best safe checkpoint (step 0 eligible). No adversarial or task-loss retraining. One source model seed; no significance claims.

## Run on existing server

Wait for the previous run to finish and verify free GPUs with nvidia-smi. Do not run both launchers on the same GPUs. Existing environment/source paths retained:

```bash
cd ~/sclee/JSAC
unzip MADeepSC_Sionna_Uncoded_H200.zip
source .venv-sionna/bin/activate
nvidia-smi
nohup python -u MADeepSC_Sionna_Uncoded_H200/launch_uncoded.py \
  --out runs/celeba_sionna_uncoded_v1 --gpus 3,4,5,6,7 \
  --stage all --max-steps 3000 --batch 16 \
  --test-n 256 --test-repeats 1 > uncoded.log 2>&1 &
```

Defaults (override on a NEW output with --source-code, --source-run, --phy-code, --phy-run):
- CelebA_ReconstructionFirst_H200
- runs/celeba_h200_reconstruction_first_v1
- MADeepSC_Sionna_H200
- runs/celeba_sionna_transfer_v1

The previously delivered SoftCliff package is not required. Do not edit original source files/checkpoints; launcher checks exact source package hashes, checkpoint signatures and cache manifests. Previous source_import retains its checks for all three completed RF models/classifiers; only Reconstruction-first is executed, and only m2 PHY is used. Mandatory real-Sionna preflight checks mapped constellation power, no-noise mapping/LLR sign at high SNR, high-SNR BER, latent no-noise parity, rate counts and receiver gradient freeze. On failure see logs/gpu3_preflight_preflight.log; no silent mock fallback.

```bash
watch -n 5 'python MADeepSC_Sionna_Uncoded_H200/launch_uncoded.py --out runs/celeba_sionna_uncoded_v1 --stage status'
tail -f uncoded.log
```

For a shorter pilot add --until-step 500 to the original command; GPU7 pauses, other jobs evaluate. Resume original command without --until-step after pause. Existing completed condition CSVs and checkpoints are reused. Config is immutable. Do not change code or options in-place for a resumed run. Report completed jobs without GPU allocation:

```bash
python MADeepSC_Sionna_Uncoded_H200/launch_uncoded.py \
  --out runs/celeba_sionna_uncoded_v1 --stage report --test-n 256 --test-repeats 1
```

`--stage live-report` produces training-only report. After pilot and GPU7 fit finish, full test:

```bash
nohup python -u MADeepSC_Sionna_Uncoded_H200/launch_uncoded.py \
  --out runs/celeba_sionna_uncoded_v1 --stage evaluate \
  --test-n 0 --test-repeats 3 > uncoded_full.log 2>&1 &
```

`--test-n 0` selects all 2000 source test images. The full sweep is more expensive. The results directory contains review_test_n0256_r1.zip or review_test_n2000_r3.zip; send the relevant compact ZIP. `review_live.zip` if generated separately. Summary CSVs include all_metrics.csv, cliff_summary.csv, paired_deltas.csv, rate_plan.csv, evaluated_conditions.csv, validation history, SNR and CBR plots, and limited representative generated-image montages for matched CBR anchors. No raw tensors/checkpoints or bulk preview images in review ZIP. Report status lists completed jobs; compare only complete results. Both coded and uncoded review ZIPs are useful for the cross-experiment comparison.

## Verification boundaries

CPU tests exercise the actual RF model/pack/unpack and receiver fitting with mocked Sionna mapping/AWGN blocks, validate 99 condition keys and rate counts, compare the soft expectation with an explicit enumeration of all 16 code values, check no-noise latent parity, verify hard-sign diagnostics, freeze gradients, resume and report. No real Sionna or H200 available locally; actual checkpoint behavior and link quality must be validated on the server. The synthetic test values in LOCAL_TEST_LOG.txt are NOT CelebA experiment results. This package is a separate experiment, not a claim that uncoded PHY has already improved performance.
