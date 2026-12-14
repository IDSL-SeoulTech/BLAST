# BLAST: Beam Search over Layer Sets with Scaling-Aware Similarity for Training-Free Self-Speculative Decoding

BLAST speeds up LLM inference with training-free self-speculative decoding. A layer-skipped subnetwork of the target model drafts tokens, and the full model verifies them. BLAST picks *which* layers to skip with two components:

- **Smooth γ-weighted cosine similarity.** Hidden states are compared under a per-layer weighting `γ̃^(ℓ/L)` built from the final RMSNorm scale γ. Late layers are therefore scored in the geometry of the LM-head input rather than in the raw activation geometry.
- **Beam search over the (layer, skip-count) grid.** Each cell keeps the top-B candidate layer sets instead of the single path of a width-1 DP. All keep-expansions of a row are batched into one layer forward, so the search costs L layer-forward calls for any B.

The layer set is re-selected every `--update-interval` cycles. Re-selection reuses the hidden states of the verify pass, so it needs no extra full-model forward.

This repository contains the BLAST implementation, the baselines it is compared with (CLaSp, KnapSpec, SWIFT, vanilla autoregressive decoding), and the Spec-Bench evaluation driver.

## 1. Create and Activate an Environment

You need Linux and one NVIDIA GPU with FP16 support. A 24 GB GPU is enough for the 7–8B models in the main table.

```bash
cd BLAST
conda create -n blast python=3.11 -y
conda activate blast
```

## 2. Install Dependencies and Check GPUs

The code was run with Python 3.11, PyTorch 2.5.1 (CUDA 11.8) and Transformers 4.57.1. Install the PyTorch build that matches your CUDA first, then the rest.

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118   # match your CUDA
pip install -r requirements.txt
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.device_count())"
```

Model weights are not included. They are downloaded from the Hugging Face Hub by `--model-path` (e.g. `meta-llama/Llama-3.1-8B`), or loaded from a local directory.

## 3. Reproduce the Main Table

The main table compares Vanilla, SWIFT, CLaSp, KnapSpec and BLAST on the 6 Spec-Bench tasks (`mt_bench gsm8k cnndm nq wmt14 dpr_rag`, 80 questions each, bundled in `data/`) with greedy decoding in FP16 on one GPU. Models: LLaMA-3-8B, LLaMA-3.1-8B, Qwen2-7B, Qwen2.5-7B.

Vanilla, CLaSp, KnapSpec and BLAST, all 6 tasks for one model:

```bash
MODEL_TAG=l31-8b MODEL_PATH=meta-llama/Llama-3.1-8B M=14 bash scripts/run_eval.sh
```

SWIFT (all 6 tasks in one run, skip ratio = M / number of layers):

```bash
cd speculative_methods/SWIFT/third_party/Spec-Bench
CUDA_VISIBLE_DEVICES=0 python -m evaluation.inference_swift \
    --model-path meta-llama/Llama-3.1-8B --model-id l31-8b-swift --bench-name spec_bench \
    --temperature 0.0 --top-p 0.0 --dtype float16 --max-new-tokens 1024 \
    --skip-ratio 0.4375 --context-window 32 --opt-interval 1 --bayes-interval 25 \
    --max-opt-iter 1000 --max-tolerance-iter 300 --max-score 0.95 --optimization --bayes \
    --answer-file ../../../../results/main_l31-8b/l31-8b-swift-all.jsonl
cd -
```

Speedup and acceptance per task, against Vanilla:

```bash
cat results/main_l31-8b/l31-8b-vanilla-*.jsonl > results/main_l31-8b/vanilla-all.jsonl
for m in blast clasp knapspec; do
  cat results/main_l31-8b/l31-8b-$m-*.jsonl > results/main_l31-8b/$m-all.jsonl
  python calc_speed.py --answer results/main_l31-8b/$m-all.jsonl --base results/main_l31-8b/vanilla-all.jsonl
done
python calc_speed.py --answer results/main_l31-8b/l31-8b-swift-all.jsonl --base results/main_l31-8b/vanilla-all.jsonl
```

BLAST hyperparameters (defaults of `run.py`):

| Argument | Default | Meaning |
|---|---|---|
| `--skip-budget` | 14 | M, number of skipped layers |
| `--beam-width` | 8 | B, beam width of the layer-set search |
| `--max-draft-tokens` | 25 | K, maximum draft length per cycle |
| `--update-interval` | 128 | cycles between layer-set re-selections |
| `--exit-threshold` | 0.8 | draft early-exit confidence threshold |

## 4. Repository Structure

- `run.py`: runner for `--method vanilla|clasp|knapspec|blast`.
- `harness.py`: Spec-Bench evaluation loop (prompt template, timing, answer files).
- `calc_speed.py`: speedup and acceptance from answer files.
- `scripts/run_eval.sh`: all 6 tasks for one model. `scripts/smoke_methods.sh`: 2-question check of every method.
- `speculative_methods/blast/`: BLAST (`beam_select.py` layer-set search, `runner_tree.py` draft/verify loop).
- `speculative_methods/CLaSp/`, `speculative_methods/KnapSpec/`, `speculative_methods/SWIFT/`: baselines.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details. Baseline implementations keep the licenses and attributions of their original authors (CLaSp, SWIFT, KnapSpec, Spec-Bench, Medusa tree utilities).

## Acknowledgments

This work was supported by Institute of Information & communications Technology Planning & Evaluation (IITP, AI Computing Support Project for R&D) grant funded by the Korea government(MSIT) (High-Performance Research AI Computing Infrastructure Support at the 2 PFLOPS Scale, RS-2026-25505492)
