# BLAST

**Beam Search over Layer Sets with Scaling-Aware Similarity for Training-Free Self-Speculative Decoding**

BLAST is a training-free self-speculative decoding method. A layer-skipped subnetwork of the target model drafts tokens and the full model verifies them, so no extra model or training is needed. BLAST fixes two failure modes of similarity-guided layer selection:

- **Smooth γ-weighted cosine similarity.** Raw hidden-state cosine is dominated by a few massive activation dimensions. BLAST weights each dimension by the final RMSNorm scale γ, phased in with depth (`γ̃^(ℓ/L)`), so later layers are compared in the space the LM head actually reads.
- **Beam-based layer-wise search.** Single-candidate DP drops layer sets that would win after later layers. BLAST keeps the top-B layer sets in each (layer, skip-count) state.

Across four LLMs and six Spec-Bench tasks, BLAST gives 1.13×–1.24× average end-to-end speedup with greedy decoding, keeping the target model's output.

## Repository layout

| path | content |
|---|---|
| `run.py` | Runner for `--method vanilla \| clasp \| knapspec \| blast`. |
| `harness.py` | Spec-Bench evaluation loop: prompt template, timing, answer files. |
| `calc_speed.py` | Per-task speedup and acceptance from answer files. |
| `data/spec_bench_question.jsonl` | Spec-Bench prompts, 6 tasks × 80. |
| `scripts/run_eval.sh` | All 6 tasks × {vanilla, clasp, knapspec, blast} for one model. |
| `scripts/smoke_methods.sh` | 2-question check of every method. |
| `speculative_methods/blast/` | BLAST. `beam_select.py`: γ-weighted similarity and beam search. `runner_tree.py`: draft/verify loop. |
| `speculative_methods/CLaSp/`, `KnapSpec/` | Baselines, run through `run.py`. |
| `speculative_methods/SWIFT/` | SWIFT baseline, vendored Spec-Bench runner (`third_party/Spec-Bench`). |

## Setup

| item | version |
|---|---|
| Python | 3.11 |
| PyTorch | 2.5.1 (CUDA 11.8) |
| Transformers | 4.57.1 |
| GPU | one 24 GB GPU for 7–8B models in FP16 (paper: RTX 3090) |

```bash
conda create -n blast python=3.11 -y && conda activate blast
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118   # match your CUDA
pip install -r requirements.txt
```

Models: `meta-llama/Meta-Llama-3-8B`, `meta-llama/Llama-3.1-8B`, `Qwen/Qwen2-7B`, `Qwen/Qwen2.5-7B`. Weights are not included; `--model-path` takes a Hugging Face id or a local directory.

## Usage: main table for one model

Vanilla, CLaSp, KnapSpec and BLAST on all 6 tasks:

```bash
MODEL_TAG=l3-8b MODEL_PATH=meta-llama/Meta-Llama-3-8B M=14 bash scripts/run_eval.sh
```

SWIFT on all 6 tasks (skip ratio = M / number of layers = 14/32):

```bash
cd speculative_methods/SWIFT/third_party/Spec-Bench
CUDA_VISIBLE_DEVICES=0 python -m evaluation.inference_swift \
    --model-path meta-llama/Meta-Llama-3-8B --model-id l3-8b-swift --bench-name spec_bench \
    --temperature 0.0 --top-p 0.0 --dtype float16 --max-new-tokens 1024 \
    --skip-ratio 0.4375 --context-window 32 --opt-interval 1 --bayes-interval 25 \
    --max-opt-iter 1000 --max-tolerance-iter 300 --max-score 0.95 --optimization --bayes \
    --answer-file ../../../../results/main_l3-8b/l3-8b-swift-all.jsonl
cd -
```

Speedup and acceptance per task, against vanilla:

```bash
R=results/main_l3-8b
cat $R/l3-8b-vanilla-*.jsonl > $R/vanilla-all.jsonl
for m in blast clasp knapspec; do
  cat $R/l3-8b-$m-*.jsonl > $R/$m-all.jsonl
  python calc_speed.py --answer $R/$m-all.jsonl --base $R/vanilla-all.jsonl
done
python calc_speed.py --answer $R/l3-8b-swift-all.jsonl --base $R/vanilla-all.jsonl
```

BLAST defaults in `run.py`:

| argument | default | meaning |
|---|---|---|
| `--skip-budget` | 14 | M, number of skipped layers |
| `--beam-width` | 8 | B, beam width |
| `--max-draft-tokens` | 25 | K, maximum draft length per cycle |
| `--update-interval` | 128 | draft–verify cycles between layer-set updates |
| `--exit-threshold` | 0.8 | draft early-exit confidence threshold |

## Results (greedy, FP16, single RTX 3090)

End-to-end speedup over autoregressive decoding (AR = 1.00×):

| Model | Method | MT-Bench | GSM8K | CNN/DM | NQ | WMT14 | DPR | Avg |
|---|---|---|---|---|---|---|---|---|
| LLaMA-3-8B | SWIFT | 1.03× | 0.99× | 1.03× | 1.09× | 1.02× | 1.05× | 1.04× |
| | CLaSp | 1.11× | 1.20× | 1.04× | 1.15× | 1.13× | 1.09× | 1.12× |
| | KnapSpec | 0.98× | 1.00× | 0.97× | 0.99× | 0.96× | 0.98× | 0.98× |
| | **BLAST** | **1.21×** | **1.28×** | **1.21×** | **1.27×** | **1.26×** | **1.20×** | **1.24×** |
| Qwen2-7B | SWIFT | 0.90× | 0.97× | 0.85× | 0.92× | 1.01× | 0.87× | 0.92× |
| | CLaSp | 1.09× | 1.07× | 1.04× | 1.10× | 1.21× | 1.06× | 1.09× |
| | KnapSpec | 0.87× | 0.87× | 0.83× | 0.91× | 1.01× | 0.86× | 0.89× |
| | **BLAST** | **1.14×** | **1.10×** | **1.08×** | **1.13×** | **1.23×** | **1.09×** | **1.13×** |

Average speedup on the other two models:

| Model | SWIFT | CLaSp | KnapSpec | BLAST |
|---|---|---|---|---|
| LLaMA-3.1-8B | 1.03× | 1.11× | 0.98× | **1.24×** |
| Qwen2.5-7B | 0.79× | 1.12× | 0.82× | **1.17×** |

## License

MIT. See [LICENSE](LICENSE). Baseline code keeps the licenses and attributions of its original authors (CLaSp, SWIFT, KnapSpec, Spec-Bench, Medusa tree utilities).

## Acknowledgments

This work was supported by Institute of Information & communications Technology Planning & Evaluation (IITP, AI Computing Support Project for R&D) grant funded by the Korea government(MSIT) (High-Performance Research AI Computing Infrastructure Support at the 2 PFLOPS Scale, RS-2026-25505492)
