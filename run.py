"""Unified runner — drives all methods through the shared harness (harness.py).

  --method vanilla | clasp | knapspec | blast

All methods are evaluated on the SAME load_data(task, source) and produce the
same answer-JSONL format, so outputs are directly comparable.

  - vanilla  : plain autoregressive generation (speedup denominator)
  - clasp    : CLaSp baseline (DP layer selection, raw cosine)
  - knapspec : KnapSpec baseline (speculative_methods/KnapSpec)
  - blast    : BLAST (beam layer search, smooth γ-weighted similarity)

  CUDA_VISIBLE_DEVICES=0 python run.py --method blast --model-path meta-llama/Meta-Llama-3-8B \
      --model-id l3-8b --task gsm8k --limit 2 --max-new-tokens 64
"""
import argparse
import os
import sys

import torch
from fastchat.utils import str_to_torch_dtype
from transformers import AutoModelForCausalLM, AutoTokenizer

_WS = os.path.dirname(os.path.abspath(__file__))
_METHODS = os.path.join(_WS, "speculative_methods")
_KNAP = os.path.join(_METHODS, "KnapSpec")   # has knapspec/ package
sys.path.insert(0, _WS)
sys.path.insert(0, _METHODS)                 # blast/, CLaSp/ packages
import harness


@torch.inference_mode()
def vanilla_forward(inputs, model, tokenizer, max_new_tokens,
                    temperature=0.0, do_sample=False, top_p=1.0, top_k=0, **_):
    input_ids = inputs.input_ids
    gkw = dict(do_sample=do_sample, max_new_tokens=max_new_tokens,
               pad_token_id=tokenizer.eos_token_id)
    if do_sample:
        gkw["temperature"] = temperature
        gkw["top_p"] = top_p
        if top_k and int(top_k) > 0:
            gkw["top_k"] = int(top_k)
    else:
        gkw["temperature"] = None
    out = model.generate(input_ids, **gkw)
    new_token = len(out[0][len(input_ids[0]):])
    return out, new_token, new_token, [1] * new_token


def build_method(method, model, args):
    """Return (forward_func, forward_kwargs) for the chosen method."""
    do_sample = args.temperature > 0
    if method == "vanilla":
        return vanilla_forward, dict(temperature=args.temperature, do_sample=do_sample,
                                     top_p=args.top_p, top_k=args.top_k)

    if method in ("clasp", "blast"):
        M = args.skip_budget if args.skip_budget is not None else 14
        fk = dict(
            num_skip_layers=M,
            max_draft_tokens=args.max_draft_tokens,
            loi=args.update_interval,
            stop_threshold=args.exit_threshold,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
            do_sample=do_sample, samp_seed=args.seed,
        )
        if method == "blast":
            from blast import blast_forward
            fk["beam_width"] = args.beam_width
            return blast_forward, fk
        from CLaSp import clasp_forward
        return clasp_forward, fk

    if method == "knapspec":
        sys.path.insert(0, _KNAP)
        from knapspec.runner import knapspec_forward
        from knapspec.profile_modules import get_coefficients
        cache = os.path.join(_WS, "logs", "coeff", f"{args.model_id}.json")
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        coeffs = get_coefficients(model, cache_path=cache, override=args.coefficients,
                                  max_seq_len=args.profile_max_seqlen, refresh=args.refresh_coeff)
        M = args.skip_budget if args.skip_budget is not None else 8
        fk = dict(
            coefficients=coeffs, gamma=args.gamma, skip_budget=M,
            optimize_interval=args.optimize_interval, sim_threshold=args.sim_threshold,
            confidence_threshold=args.confidence_threshold,
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, do_sample=do_sample,
        )
        return knapspec_forward, fk

    raise ValueError(f"unknown method={method}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=["vanilla", "clasp", "knapspec", "blast"])
    p.add_argument("--model-path", required=True)
    p.add_argument("--model-id", required=True, help="short model tag, e.g. l3-8b (used in filename + JSONL)")
    p.add_argument("--run-tag", default="run", help="results subdir")
    p.add_argument("--answer-file", default=None, help="explicit path (overrides run-tag layout)")
    # data
    p.add_argument("--task", required=True, choices=harness.ACTIVE_TASKS)
    p.add_argument("--source", default="spec_bench", choices=["spec_bench", "original"])
    p.add_argument("--data-num", type=int, default=80)
    p.add_argument("--limit", type=int, default=None, help="cap #questions (smoke/debug)")
    # generation
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0 = greedy; > 0 enables nucleus sampling")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--dtype", default="float16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--raw-prompt", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--conv-template", default=None,
                   help="force fastchat conv template (e.g. vicuna), overriding tokenizer.chat_template")
    # blast / clasp
    p.add_argument("--skip-budget", type=int, default=None,
                   help="M — layers to skip (default: 14 for blast/clasp, 8 for knapspec)")
    p.add_argument("--beam-width", type=int, default=8, help="B — beam width (blast)")
    p.add_argument("--max-draft-tokens", type=int, default=25, help="K — max draft depth per cycle")
    p.add_argument("--update-interval", type=int, default=128,
                   help="layer-set re-selection interval (draft-verify cycles)")
    p.add_argument("--exit-threshold", type=float, default=0.8,
                   help="draft early-exit confidence threshold")
    # knapspec
    p.add_argument("--gamma", type=int, default=10)
    p.add_argument("--optimize-interval", type=int, default=64)
    p.add_argument("--sim-threshold", type=float, default=0.5)
    p.add_argument("--confidence-threshold", type=float, default=0.7)
    p.add_argument("--coefficients", default=None, help='"c1,c2,c3" override (skip profiling)')
    p.add_argument("--profile-max-seqlen", type=int, default=None)
    p.add_argument("--refresh-coeff", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    # results/<run_tag>/<model>-<method>-<task>[-<source>].jsonl  (source suffix only if not spec_bench)
    suffix = "" if args.source == "spec_bench" else f"-{args.source}"
    answer_file = args.answer_file or os.path.join(
        _WS, "results", args.run_tag,
        f"{args.model_id}-{args.method}-{args.task}{suffix}.jsonl")

    print(f"Loading model {args.model_path} ({args.dtype})...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=str_to_torch_dtype(args.dtype),
        low_cpu_mem_usage=True, device_map="auto", attn_implementation="sdpa")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    forward, fk = build_method(args.method, model, args)
    print(f"[run] method={args.method} task={args.task} source={args.source} "
          f"limit={args.limit} -> {answer_file}")

    harness.run_eval(
        model=model, tokenizer=tokenizer, forward_func=forward,
        model_id=args.model_id, answer_file=answer_file,
        max_new_tokens=args.max_new_tokens, task=args.task, source=args.source,
        seed=args.seed, data_num=args.data_num, limit=args.limit,
        raw_prompt=args.raw_prompt, force_conv=args.conv_template, **fk)
    print(f"Done -> {answer_file}")


if __name__ == "__main__":
    main()
