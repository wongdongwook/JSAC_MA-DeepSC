# CelebA seven-arm post-hoc figure generation

Place this directory next to `runs/` in the original server project. Run the following from the project root in the same Python environment as training. No training or checkpoint writes.

```bash
unzip CelebA_Posthoc_Figures.zip
python CelebA_Posthoc_Figures/plot_celeba_results.py --run runs/celeba_h200_bs64 --mode saved
CUDA_VISIBLE_DEVICES=1 python -u CelebA_Posthoc_Figures/plot_celeba_results.py --run runs/celeba_h200_bs64 --mode infer --device cuda:0 --cr 0.7 --snrs 3 10 18 --batch 32 --repeats 3 --examples 3
```

The default CR is 0.7; check your original config.json and change `--cr` if different. The 7 arms are loss variants, not seven rate points. Figure 6-style layout: 4 target attributes (blond hair, black hair, gender, age) by 3 SNR values, comparing arms on the x-axis. Also plots SNR accuracy, changed-only accuracy, saved learning curves, and identity reconstruction PSNR/SSIM (LPIPS optional in infer with `--lpips`, requires existing dependency and pretrained LPIPS weights). Fig. 7-style output compares all seven models on exactly the same input/target/SNR. Saves PNG and PDF; no fake CR points. The original paper uses a CR sweep and a balanced test population; these outputs are a fixed-CR ablation comparison using the shared validation population, not an exact replication of the paper. For a final held-out test use a separate untouched cache with the same normalization, attribute order, and data schema via `--validation`. Do not select variants on this final test.

Saved mode reads per-arm CSVs and chooses the latest common recorded step across available arms, with warnings if any arms are missing. `--step` selects a particular common step. No GPU is required. If available, saved previews are montaged; their source IDs and original normalization must be checked before treating them as matched images. Inference mode produces fresh matched image panels. It loads latest checkpoints and the independent evaluator strictly, checks checkpoint step equality, uses the same validation inputs and deterministic noise seeds across arms, and saves repeat-wise and aggregated metrics. Noise SD represents repeat-to-repeat channel randomness, not independent training seeds or confidence intervals. The shared validation set was used during training monitoring and is not an untouched final test. Output defaults to `runs/celeba_h200_bs64/paper_figures/{saved,inference}`.

## Compatibility and troubleshooting

The original server-specific seven-arm training ZIP and actual trained states were not available in the preparation environment. Loader is based on the available original CelebA MASCN model and monitored-ablation implementation, with common checkpoint container/prefix support and strict state-dict validation. No partial loads, no random substitute classifier. The shared tensor cache must contain aligned N x 3 x 128 x 128 images and N x 5 labels ordered Black_Hair, Blond_Hair, Brown_Hair, Male, Young. Default image range [-1,1], raw input to an independent ResNet with five logits; if your original training uses [0,1] cached floats or ImageNet classifier normalization use `--val-range 01` or `--classifier-input imagenet` respectively, after checking the original preprocessing. Default `--norm input_stats` and `--noise-mode repo_iid` match the earlier monitored implementation; change only if confirmed by your original server configuration. Do not use the teacher that participated in training as the independent evaluator.

If saved logs/checkpoints aren't detected, run:

```bash
python CelebA_Posthoc_Figures/plot_celeba_results.py --run runs/celeba_h200_bs64 --mode inspect > celeba_layout.txt
```

For nonstandard file names use `--checkpoint-name checkpoints/latest.pt` (relative to each arm) and `--evaluator runs/celeba_h200_bs64/classifiers/<actual_evaluator>.pt`. `--trusted-pt` permits unpickling only if you trust your own checkpoint; safe weights-only loading is default. Custom model/dataset adapters can be supplied via `--adapter` (see function calls in script). If the state format differs, provide the layout text and original server training source for exact compatibility. A mismatched model is deliberately rejected.

## Verification

CPU synthetic fixture with 7 small generators, independent ResNet state, 3 dummy input tensors, saved CSVs at steps 500 and 1000: saved 4x3 panels, learning curves, montage, strict inference, matched qualitative panel, reconstruction metrics and CSV/PDF/PNG output were generated. No actual server/GPU checkpoints were accessible for testing. Synthetic data is not included in this package and is not a performance result.
