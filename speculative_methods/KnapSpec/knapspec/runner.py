# runner.py
#
# Adapter that exposes KnapSpec under the Spec-Bench `forward_func` contract used
# by evaluation/eval.py (the same contract CLaSp's clasp_forward uses):
#
#   forward_func(inputs, model, tokenizer, max_new_tokens, **kwargs)
#       -> (output_ids, new_token, step, accept_length_list)
#
# and sets model._draft_token_num / model._accepted_draft_num so the harness can
# record the honest acceptance rate.
import torch

from .utils import Env
from .generator import KnapspecGenerator


def knapspec_forward(
    inputs,
    model,
    tokenizer,
    max_new_tokens,
    *,
    coefficients=None,
    gamma=4,
    skip_budget=8,
    optimize_interval=64,
    sim_threshold=0.5,
    confidence_threshold=0.7,
    temperature=0.0,
    top_k=0,
    top_p=1.0,
    do_sample=False,
    **kwargs,
):
    """Run one KnapSpec generation for a single prompt (Spec-Bench contract)."""
    if coefficients is None:
        raise ValueError(
            "knapspec_forward requires latency `coefficients=(c1,c2,c3)`. "
            "inference_knapspec.py profiles these once and forwards them."
        )

    input_ids = inputs.input_ids if hasattr(inputs, "input_ids") else inputs["input_ids"]
    input_ids = input_ids.to(model.device)
    prompt_ids = input_ids[0].tolist()

    env = Env(
        model=model,
        tok=tokenizer,
        device=str(model.device),
        eos_id=tokenizer.eos_token_id,
        pad_id=tokenizer.pad_token_id,
    )

    generator = KnapspecGenerator(
        env=env,
        gamma=gamma,
        skip_budget_M=skip_budget,
        optimize_interval=optimize_interval,
        coefficients=coefficients,
        sim_threshold=sim_threshold,
        confidence_threshold=confidence_threshold,
    )

    result = generator.generate_from_ids(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        sample=bool(do_sample),
    )

    output_ids = result.output_ids or []
    full_ids = prompt_ids + output_ids
    out_tensor = torch.tensor([full_ids], dtype=torch.long, device=model.device)

    # Honest acceptance-rate counters consumed by eval.get_model_answers.
    model._draft_token_num = int(result.total_drafted)
    model._accepted_draft_num = int(result.total_accepted)

    # Per-question phase latency (s) for the optional CLASP_PROFILE breakdown.
    # KnapSpec measures these with its own internal timers (generate_from_ids),
    # not the clasp section() profiler — within-method split is meaningful.
    model._knapspec_phase_s = (
        float(result.draft_time or 0.0),
        float(result.verify_time or 0.0),
        float(result.optimization_time or 0.0),
    )

    accept_length_list = result.accept_length_list or []
    new_token = len(output_ids)
    step = int(result.total_steps)

    return out_tensor, new_token, step, accept_length_list
