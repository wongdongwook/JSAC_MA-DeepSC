# MA-DeepSC — Sionna transfer experiments (H200 1–7)

This is an **extension** of the completed `CelebA_ReconstructionFirst_H200` experiment. It does not retrain the 280k-update image models from scratch. It reads the exact original source files, cached splits and final checkpoints, and writes a separate run. No source files, source checkpoints or data are modified. Do not put the new output under the source run. Keep the previous source directory intact. Only one seed per image model is used here; repeat with the second original seed in a separate, explicitly configured experiment before making a multi-seed claim. The original late-task model might have had its task gate disabled during training; its `COMPLETE.json` is recorded rather than assuming it used task loss.

## Requirements and execution

Linux, Python >=3.11, CUDA-enabled PyTorch >=2.9, matching torchvision, Sionna PHY 2.2.0 (PyTorch API). Sionna 1.x/TensorFlow is not compatible. Install in an isolated virtual environment inheriting the working server PyTorch, not by replacing the server base environment. Inspect `torch.cuda.is_available()` and PyTorch/torchvision versions after installation. No RT package or TensorFlow is required. The original source and weights must exist on the server. AlexNet LPIPS needs its existing cached pretrained weights or permitted download access.

```bash
cd ~/sclee/JSAC
unzip MADeepSC_Sionna_H200.zip
python -m venv --system-site-packages .venv-sionna
source .venv-sionna/bin/activate
python -m pip install -r MADeepSC_Sionna_H200/requirements.txt
python -c 'import torch,torchvision,sionna; print(torch.__version__,torchvision.__version__,sionna.__version__,torch.cuda.is_available())'
```

If torch is older than 2.9, provision a separate compatible CUDA PyTorch environment (do not overwrite a working base environment). The launcher checks actual Sionna 2.2.x APIs, source code hash and checkpoint signatures, source split ID hashes, and presence of final checkpoints. It uses GPU UUIDs for physical IDs 1–7, rejects busy GPUs rather than terminating any process, and never starts a worker on GPU 0.

Recommended initial run: validation and fine-tuning, plus digital PHY training. No full independent image test yet. The preflight runs first automatically on GPU 1; do not run another preflight while jobs are active.

```bash
nohup python -u MADeepSC_Sionna_H200/launch.py \
  --source-code CelebA_ReconstructionFirst_H200 \
  --source-run runs/celeba_h200_reconstruction_first_v1 \
  --out runs/celeba_sionna_transfer_v1 \
  --gpus 1,2,3,4,5,6,7 \
  --batch 32 --max-steps 10000 --phy-steps 30000 \
  --stage fit > sionna_transfer.log 2>&1 &
```

`--stage all` performs the same fitting and independent image evaluation. `--stage preflight` runs only the actual installed Sionna API check on GPU1. `--stage adapt` fits only the six image jobs; `--stage phy` trains the independent digital PHY on GPU7. The launcher creates an immutable config. Resume an interrupted fit with the same `--out` and `--stage fit`; all completed jobs are skipped. Config changes require a new output folder. Use `--force-adapt` only on a new run if a zero-shot model must nevertheless be adapted. `--no-gpu-cache` avoids copying original uint8 arrays to GPU memory. Terminating the launcher forwards TERM to child processes; training saves at the next update boundary, but active validation/LDPC evaluation may finish its current operation before exit. No H200 speed/VRAM estimates are guaranteed.

```bash
watch -n 5 'python MADeepSC_Sionna_H200/launch.py --out runs/celeba_sionna_transfer_v1 --stage status'
tail -f sionna_transfer.log
python MADeepSC_Sionna_H200/launch.py --out runs/celeba_sionna_transfer_v1 --stage live-report
```

After fitting, run the independent image test using GPUs 1–6; GPU7 is not needed.

```bash
nohup python -u MADeepSC_Sionna_H200/launch.py \
  --out runs/celeba_sionna_transfer_v1 --stage evaluate \
  > sionna_test.log 2>&1 &
```

The final test defaults to all 2,000 original held-out images, 12 CBRs x 6 SNRs, one channel draw per image and condition. It compares native AWGN, Sionna AWGN (unchanged model), target-channel zero-shot, and selected adapted checkpoint. This inference workload can be much larger than the brief fine-tuning; for a smaller *new* run set `--test-n 256` at initialization. Use `--test-repeats 3` at initialization if multiple channel draws are desired. Test is never used for model selection. Per-condition CSVs allow resuming test inference. Validation uses up to 112 fixed balanced examples, two independent channel draws. Real Sionna preflight is mandatory; if statistical AWGN parity exceeds tolerance, the job stops before adaptation and logs the reason. Inspect `phy_sanity.json`, `awgn_equivalence.json` and the worker log instead of bypassing the check.

## Physical GPU allocation

| GPU | Model | Target channel |
|---|---|---|
| 1 | Original-loss MASCN | SISO Rayleigh block fading |
| 2 | Reconstruction-first | SISO Rayleigh block fading |
| 3 | Late adaptive task | SISO Rayleigh block fading |
| 4 | Original-loss MASCN | SISO TDL-A OFDM |
| 5 | Reconstruction-first | SISO TDL-A OFDM |
| 6 | Late adaptive task | SISO TDL-A OFDM |
| 7 | Independent digital PHY | AWGN, QPSK/16-QAM/64-QAM constellations, neural demappers |

All six image jobs start from the exact existing seed-1 final checkpoint of their variant (`05_original_joint`, `01_rec_seed1`, `03_late_task_seed1`). There is no encoder reinitialization or full-image-model retraining. Native model has 48x32x32 latent rearranged to 192 planes; each active plane uses 128 complex symbols, so CBR=u/384. Sionna AWGN uses `no=2*10**(-EsN0dB/10)` because the legacy active real-coordinate power is 1 (complex power 2). Native and Sionna noise are equivalent statistically, not identical random draws. Known CBR, SNR and target domain metadata are unchanged from source model. Target edit evaluation receives the requested 5-attribute vector including unchanged GT attributes, as in the source experiment; Original-loss uses source attribute conditioning for identity, while the reconstruction-first/late models use no-edit without GT attributes. These are label-conditional results and not strictly identical information at identity.

Rayleigh: `GenerateFlatFadingChannel` and `ApplyFlatFadingChannel`, one random complex coefficient per image. TDL: Sionna 3GPP TDL-A, 300 ns RMS spread, 3.5 GHz, zero speed, 128 subcarriers, 60 kHz SCS; `cir_to_ofdm_channel` and `ApplyOFDMChannel`, channel constant over the image. Both use SISO MMSE equalization with perfect receiver CSI; no TX CSI adaptation, Doppler, pilot-based estimation or actual waveform. OFDM is an ideal frequency-domain link: count data resource elements, not pilots, CP, guards, control or framing. Dense tensor padding exists for GPU compute only; inactive positions are masked and do not count as transmitted symbols. Do not claim complete NR PUSCH or over-the-air performance.

## Minimal adaptation

1. Verify exact no-noise model wiring and complex noise variance. Evaluate unmodified native and Sionna AWGN, then new channel with no learned adapter (zero-shot). Statistical AWGN check uses 0.5 dB PSNR / 0.025 SSIM / 0.03 LPIPS / 5 pp edit-accuracy tolerances across strata and a lowest-rate/SNR anchor. If already good enough, keep step 0.
2. G+0–2k: zero-initialized receiver residual symbol adapter only. Inputs: equalized real/imag IQ, receiver reliability, CBR and nominal SNR. Encoder and decoder frozen.
3. G+2k–5k: additionally unfreeze existing decoder AF blocks; encoder always frozen. LR halves.
4. G+5k–10k: also unfreeze the last four decoder layers. LR quarter of initial. No discriminator training; fixed teacher is a copy of the original codec producing clean-channel, same-rate edit outputs. Direct reconstruction uses the source MSE/L1/LPIPS loss on identity; add weak edit-distillation L1 + LPIPS to preserve behavior. No new classification loss or teacher training during channel transfer. Distillation target is not paired ground truth. Same objective for all three methods to isolate channel adaptation.
5. Validation at +500, +1k, +2k, +5k, +10k (max budget also evaluated). Full sweep at +2k, +5k and +10k; quick anchors otherwise. Stop if selected candidate meets AWGN quality tolerance in each of four strata and lowest-rate/lowest-SNR anchor, including mean edit accuracy no more than 5 pp lower; or if patience (two non-improving full evaluations) expires. At selection, compare against target-channel zero-shot using a quality-first score, with per-stratum and extreme-anchor non-degradation guard (0.25 dB / 0.015 SSIM / 0.02 LPIPS / 5 pp edit tolerance). Zero-shot remains a candidate. If none improves acceptably, select step 0. Hitting max budget does not imply matched AWGN quality. Channel adaptation cannot overcome physical outage; thresholds are design choices.

Training samples reuse original split/cache, uniform random batches, horizontal flip, same rate and SNR sampler: 60% probability first six low rates, 50% probability integer SNR -6..3 dB, otherwise uniform higher rates and 4..27 dB. Evaluation SNR -6,-3,0,3,10,18. No retraining of classifier. Weight files store decoder + adapter only, and original source checkpoint hash; load base checkpoint and `Adapted.restore()` to deploy. `selected.pt` is validation-selected; `latest.pt` resumes optimizer. No source checkpoint overwritten.

## Independent digital PHY (GPU 7)

Based on the Sionna tutorial *End-to-end Learning with Autoencoders*: train constellation points initialized from QAM jointly with neural demapper (3 inputs: Re, Im, log10 N0; two hidden layers of 128; m output LLRs). Sionna `Constellation`, `Mapper`, `AWGN`, `Demapper`, `LDPC5GEncoder`, `LDPC5GDecoder` are used. Uniform random bits and uncoded BCE, not images. Three modulation orders m=2,4,6 are trained sequentially, up to 30k updates EACH; early stopping after validation BCE stagnates. SNR uses common Es/N0, range -6..27 dB, 50% low-SNR stratum. Unit-energy digital constellation; `no=10**(-EsN0/10)`. Evaluate both learned modem and fixed QAM APP demapper, uncoded and rate-1/2 5G LDPC (K=768,N=1536,20 BP iterations), over -6..27 dB. Report bit and block errors, denominators, BER/BLER, BCE, constellation and validation history. Eb/N0 for rate 1/2 separately recorded as Es/N0 - 10log10(m*0.5); uncoded case is not confused with that reference. No RL training, no complete NR PHY framing. Zero-error plots use 1/N display floor; raw CSV preserves zero errors.

Tutorial source: https://nvlabs.github.io/sionna/phy/tutorials/notebooks/Autoencoder.html (conventional differentiable approach, not RL). Sionna 2.2 channel documentation: https://nvlabs.github.io/sionna/v2.2.0/phy/api/channel/channel.html . Sionna is Apache-2.0; cite Sionna and original MA-DeepSC paper. This extension does not reproduce all original paper baselines. Source code licensing and CelebA redistribution rights must be checked before external publication. Do not publish raw dataset or private paths/IDs. No original repository code/data/weights bundled here.

## Optional digital image link (no additional image training)

After GPU7 completes, use the pretrained learned PHY to transmit quantized MASCN latents through 5G LDPC, and compare against fixed QAM APP + LDPC and quantization-only controls. Three original image models on GPUs 1–3. Default 16-QAM, 4-bit fixed scalar quantization of normalized latent, clipping ±3.5, 4 representative rates and six SNRs, fixed 128 independent test images. This is a zero-shot interface experiment, NOT joint source-channel training through hard LDPC. No CRC or retransmission. The actual digital CBR includes **all coded bits and final LDPC block padding**. It differs from the nominal analog CBR; do not overlay nominal x-axis as equal resource. For u=1 and 16-QAM, payload=1024 bits, 2 blocks of 1536 coded bits, 768 complex channel uses, actual CBR=0.015625 vs analog 0.002604. A quantization-aware fine-tune at matched physical budget is future work, not silently implemented as an identity mapping. Digital image report uses `actual_digital_cbr`.

```bash
nohup python -u MADeepSC_Sionna_H200/launch.py \
  --out runs/celeba_sionna_transfer_v1 --stage digital-image \
  > sionna_digital_image.log 2>&1 &
```

## Outputs

- `<job>/phy_sanity.json`, `awgn_equivalence.json`, `zero_shot_gate.json`, `source.json`: exact checkpoint ID/hash and validation evidence.
- `<job>/history.csv`, `train_loss.csv`, `status.json`, `gate_*.json`, `val_*.csv`, `previews/`, `live_figures/`: intermediate plots, images, per-condition metrics, progress and stop reason.
- `<job>/selected.pt`, `latest.pt`, `ADAPT_COMPLETE.json`: adapted decoder/adapter weights, source reference and resume.
- `<job>/test_metrics.csv`, `test/`: final native/Sionna AWGN/zero-shot/adapted evaluation; `EVAL_COMPLETE.json` only after all conditions.
- `digital_phy/m{2,4,6}/`: learned constellation/demapper checkpoint, uncoded and coded BER/BLER, loss/validation histories, plots; `digital_phy/*_all.png` combined.
- `live_report/` and `paper_figures/`: six image jobs, per-channel separate CBR plots and aligned qualitative grids. Live latest checkpoints may have different step counts; marked as such. `digital_image/` optional separate test.
- `results_for_review.zip`: compact CSV/JSON/PNG archive, no model weights. Contains sample indices/source paths in metadata; inspect before sharing publicly.

## Validation limitations

Local CPU tests used the exact original RF source architecture with small random width and mock Sionna-shaped operations: no-noise parity, power/count, mask/gradient, flat and TDL shapes, quantizer, cost, validation guard and report images. **Real Sionna is not installed in the authoring environment; there is no H200.** These tests do not verify real Sionna APIs, LDPC numerical results, performance, VRAM or timing. Mandatory preflight on the server exercises real Sionna flat/TDL forward/backward, native checkpoint load, AWGN statistics, learned mapper gradient, ideal-LLR 5G LDPC roundtrip and LPIPS before training. It exits on failures. Use `tail -n 50 .../logs/gpu1_preflight_phy.log` to inspect errors. No actual new scientific result is asserted.
