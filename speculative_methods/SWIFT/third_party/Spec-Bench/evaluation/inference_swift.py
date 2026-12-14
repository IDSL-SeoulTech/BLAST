"""Generate answers with SWIFT inside the Spec-Bench evaluation loop."""

import argparse
import logging

import numpy as np
import torch
from fastchat.utils import str_to_torch_dtype
from transformers import AutoConfig, AutoTokenizer

from evaluation.eval import run_eval, reorg_answer_file
from model.swift.kv_cache import initialize_past_key_values
from model.swift.modeling_llama import LlamaForCausalLM
from model.swift.utils import (
    evaluate_posterior,
    generate_candidates,
    generate_swift_buffers,
    get_cache_configuration,
    get_choices_list,
    initialize_swift,
    prepare_logits_processor,
    reset_swift_mode,
    set_logger,
    swift_draft,
    swift_optimization,
    tree_decoding,
    update_inference_inputs,
)


def swift_forward(
    inputs,
    model,
    tokenizer,
    max_new_tokens,
    statistics=None,
    optimizer=None,
    utility=None,
    logits_processor=None,
    max_steps=512,
):
    input_ids = inputs.input_ids
    assert input_ids.shape[0] == 1, "Only support batch size 1 for now."

    input_ids = input_ids.clone()
    accept_length_list = []
    model._draft_token_num = None

    past_key_values, past_key_values_data, current_length_data = initialize_past_key_values(model.model)
    model.past_key_values = past_key_values
    model.past_key_values_data = past_key_values_data
    model.current_length_data = current_length_data

    input_len = input_ids.shape[1]
    cur_length = input_len
    reset_swift_mode(model)
    swift_logits, sample_token, top1_prob = initialize_swift(
        input_ids,
        model,
        max_new_tokens,
        past_key_values,
        past_key_values_data,
        current_length_data,
        logits_processor=logits_processor,
    )

    input_past_key_values_data = [item.clone() for item in past_key_values_data]
    input_current_length_data = current_length_data.clone()

    new_token_num = 0
    draft_token_num = 0
    total_acc_num = 0

    for idx in range(max_steps):
        draft_token_num += len(top1_prob)
        swift_choices = eval(f"{get_choices_list(top1_prob, logits_processor=logits_processor)}")
        swift_buffers = generate_swift_buffers(
            swift_choices,
            device=model.model.layers[-1].self_attn.q_proj.weight.device,
        )
        model.swift_buffers = swift_buffers
        model.swift_choices = swift_choices
        model.model.swift_mask = swift_buffers["swift_attn_mask"]

        candidates, cart_candidates_prob, tree_candidates = generate_candidates(
            swift_logits,
            swift_buffers["tree_indices"],
            swift_buffers["retrieve_indices"],
            sample_token,
            logits_processor,
        )

        logits, _ = tree_decoding(
            model,
            tree_candidates,
            past_key_values,
            swift_buffers["swift_position_ids"],
            input_ids,
            swift_buffers["retrieve_indices"],
        )

        best_candidate, accept_length, sample_p = evaluate_posterior(
            logits,
            candidates,
            logits_processor,
            cart_candidates_prob,
            swift_logits[2],
            swift_buffers["p_indices"],
            tree_candidates,
            swift_buffers["b_indices"],
        )

        input_ids, new_token_num, sample_token = update_inference_inputs(
            input_ids,
            candidates,
            best_candidate,
            accept_length,
            swift_buffers["retrieve_indices"],
            logits_processor,
            new_token_num,
            past_key_values_data,
            current_length_data,
            sample_p,
        )

        if (
            statistics is not None
            and statistics["optimization"]
            and new_token_num > (statistics["context_window"] + 1)
            and idx % statistics["opt_interval"] == 0
        ):
            swift_optimization(
                model,
                input_ids[:, input_len:],
                input_past_key_values_data,
                input_current_length_data,
                new_token_num,
                statistics,
                optimizer=optimizer,
                utility=utility,
            )

        swift_logits, top1_prob = swift_draft(
            model,
            input_ids=sample_token,
            new_token_num=new_token_num,
            past_key_values_data=past_key_values_data,
            current_length_data=current_length_data,
            max_new_tokens=max_new_tokens,
            logits_processor=logits_processor,
        )

        accept_length_tree = input_ids.shape[1] - cur_length
        cur_length += accept_length_tree
        accept_length_list.append(accept_length_tree)
        total_acc_num += accept_length_tree - 1

        if tokenizer.eos_token_id in input_ids[0, input_len:].tolist():
            break
        if new_token_num > max_new_tokens:
            break

    if draft_token_num > 0:
        logging.info("token acceptance rate: %s", total_acc_num / draft_token_num)
    model._draft_token_num = draft_token_num
    return input_ids, new_token_num, idx + 1, accept_length_list


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-id", type=str, required=True)
    parser.add_argument(
        "--bench-name",
        type=str,
        default="mt_bench",
        help="The name of the benchmark question set.",
    )
    parser.add_argument(
        "--question-begin",
        type=int,
        help="A debug option. The begin index of questions.",
    )
    parser.add_argument(
        "--question-end",
        type=int,
        help="A debug option. The end index of questions.",
    )
    parser.add_argument("--answer-file", type=str, help="The output answer file.")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="The maximum number of new generated tokens.",
    )
    parser.add_argument(
        "--num-choices",
        type=int,
        default=1,
        help="How many completion choices to generate.",
    )
    parser.add_argument(
        "--num-gpus-per-model",
        type=int,
        default=1,
        help="The number of GPUs per model.",
    )
    parser.add_argument(
        "--num-gpus-total",
        type=int,
        default=1,
        help="The total number of GPUs.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="The temperature for SWIFT sampling.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.0,
        help="The top-p value for SWIFT sampling.",
    )
    parser.add_argument(
        "--skip-ratio",
        type=float,
        default=0.45,
        help="The skipped layer ratio of SWIFT.",
    )
    parser.add_argument(
        "--opt-interval",
        type=int,
        default=1,
        help="The interval of SWIFT optimization.",
    )
    parser.add_argument(
        "--bayes-interval",
        type=int,
        default=25,
        help="The interval of Bayesian optimization.",
    )
    parser.add_argument(
        "--max-opt-iter",
        type=int,
        default=1000,
        help="The maximum layer set optimization iteration.",
    )
    parser.add_argument(
        "--max-tolerance-iter",
        type=int,
        default=300,
        help="The maximum tolerance of layer set search iteration.",
    )
    parser.add_argument(
        "--max-score",
        type=float,
        default=0.95,
        help="The early stop threshold of layer set search.",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=32,
        help="The context window of SWIFT.",
    )
    parser.add_argument(
        "--optimization",
        action="store_true",
        default=False,
        help="Enable layer set optimization.",
    )
    parser.add_argument(
        "--bayes",
        action="store_true",
        default=False,
        help="Enable Bayesian optimization of the layer set.",
    )
    parser.add_argument(
        "--cache-hit",
        action="store_true",
        default=False,
        help="Use cached SWIFT layer configuration if available.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float32", "float64", "float16", "bfloat16"],
        help="Override the default dtype.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=512,
        help="The maximum speculative decoding iterations per turn.",
    )

    args = parser.parse_args()

    question_file = f"data/{args.bench_name}/question.jsonl"
    if args.answer_file:
        answer_file = args.answer_file
    else:
        answer_file = f"data/{args.bench_name}/model_answer/{args.model_id}.jsonl"

    set_logger()
    print(f"Output to {answer_file}")

    torch.nn.Linear.reset_parameters = lambda x: None

    # Dispatch the SWIFT-enhanced model class based on the model architecture.
    _config = AutoConfig.from_pretrained(args.model_path)
    _model_type = getattr(_config, "model_type", "")
    _architectures = getattr(_config, "architectures", None) or []
    if _model_type == "qwen2" or any("Qwen2" in a for a in _architectures):
        from model.swift.modeling_qwen2 import Qwen2ForCausalLM as _SwiftModelClass
    else:
        _SwiftModelClass = LlamaForCausalLM

    model = _SwiftModelClass.from_pretrained(
        args.model_path,
        torch_dtype=str_to_torch_dtype(args.dtype),
        low_cpu_mem_usage=True,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    if args.temperature > 1e-5:
        logits_processor = prepare_logits_processor(
            temperature=args.temperature,
            top_p=args.top_p,
        )
    else:
        logits_processor = None

    if args.cache_hit:
        cached = get_cache_configuration(model_name=args.model_id, task_name=args.bench_name)
        if cached is None:
            attn_skip_layer_id_set = np.arange(1, model.config.num_hidden_layers - 1, 2)
            mlp_skip_layer_id_set = np.arange(1, model.config.num_hidden_layers - 1, 2)
        else:
            args.optimization = False
            args.bayes = False
            attn_skip_layer_id_set, mlp_skip_layer_id_set = cached
    else:
        attn_skip_layer_id_set = np.arange(1, model.config.num_hidden_layers - 1, 2)
        mlp_skip_layer_id_set = np.arange(1, model.config.num_hidden_layers - 1, 2)

    model.set_skip_layers(attn_skip_layer_id_set, mlp_skip_layer_id_set)

    optimizer = None
    utility = None
    if args.optimization or args.bayes:
        try:
            from bayes_opt import BayesianOptimization, UtilityFunction
        except ImportError as exc:
            raise ImportError(
                "SWIFT optimization requires `bayesian-optimization`. "
                "Install Spec-Bench requirements again after updating them."
            ) from exc

        pbounds = {f"x{i}": (0, 1) for i in range((model.config.num_hidden_layers - 2) * 2)}
        optimizer = BayesianOptimization(
            f=None,
            pbounds=pbounds,
            random_state=1,
            verbose=1,
            allow_duplicate_points=True,
        )
        optimizer.set_gp_params(alpha=1e-2)
        utility = UtilityFunction(kind="ucb", kappa=2.5, xi=0.0)

    statistics = {
        "origin_score": 0,
        "opt_iter": 0,
        "tolerance_iter": 0,
        "skip_ratio": args.skip_ratio,
        "acceptance_rate_list": [],
        "opt_interval": args.opt_interval,
        "bayes_interval": args.bayes_interval,
        "max_opt_iter": args.max_opt_iter,
        "max_tolerance_iter": args.max_tolerance_iter,
        "max_score": args.max_score,
        "context_window": args.context_window,
        "optimization": args.optimization,
        "bayes": args.bayes,
    }

    run_eval(
        model=model,
        tokenizer=tokenizer,
        forward_func=swift_forward,
        model_id=args.model_id,
        question_file=question_file,
        question_begin=args.question_begin,
        question_end=args.question_end,
        answer_file=answer_file,
        max_new_tokens=args.max_new_tokens,
        num_choices=args.num_choices,
        num_gpus_per_model=args.num_gpus_per_model,
        num_gpus_total=args.num_gpus_total,
        optimizer=optimizer,
        utility=utility,
        statistics=statistics,
        logits_processor=logits_processor,
        max_steps=args.max_steps,
    )

    reorg_answer_file(answer_file)
