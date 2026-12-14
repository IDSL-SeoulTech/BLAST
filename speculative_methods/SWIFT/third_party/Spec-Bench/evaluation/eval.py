"""Generate answers with local models.

Usage:
python3 gen_model_answer.py --model-path lmsys/fastchat-t5-3b-v1.0 --model-id fastchat-t5-3b-v1.0
"""
# adapted from fastchat: https://github.com/lm-sys/FastChat/blob/main/fastchat/llm_judge/gen_model_answer.py

import json
import os
import time
import torch
import numpy as np
import shortuuid

from fastchat.llm_judge.common import load_questions
from fastchat.model import get_conversation_template
from tqdm import tqdm


RAW_PROMPT_BENCHMARKS = {"humaneval"}


def _infer_benchmark_name(question_file):
    return os.path.basename(os.path.dirname(os.path.normpath(question_file)))


def _resolve_template_sources(model, tokenizer, model_id):
    sources = []
    candidates = [
        getattr(tokenizer, "name_or_path", None),
        getattr(getattr(model, "config", None), "_name_or_path", None),
        getattr(getattr(getattr(model, "model", None), "config", None), "_name_or_path", None),
        getattr(getattr(getattr(model, "base_model", None), "config", None), "_name_or_path", None),
        model_id,
    ]
    for candidate in candidates:
        if isinstance(candidate, str) and candidate and candidate not in sources:
            sources.append(candidate)
    return sources


def _init_prompt_builder(model, tokenizer, benchmark_name, model_id):
    # SWIFT_RAW_PROMPT=1 -> same condition as the main runner's --raw-prompt (no chat template).
    if os.environ.get("SWIFT_RAW_PROMPT") == "1" or benchmark_name in RAW_PROMPT_BENCHMARKS:
        return {"mode": "raw", "name": "raw"}

    # For a fair comparison, prompt rules match the main harness (make_conversation):
    # chat_template if available (native template + system prompt), otherwise (base LLaMA) vicuna.
    chat_template = getattr(tokenizer, "chat_template", None)
    if chat_template:
        return {"mode": "hf_chat_template", "name": "hf_chat_template",
                "messages": [{"role": "system", "content": "You are a helpful assistant."}]}

    conv = get_conversation_template("vicuna")
    return {"mode": "fastchat", "name": conv.name, "conv": conv, "source": "vicuna"}


def _prepare_prompt(prompt_builder, tokenizer, user_prompt):
    mode = prompt_builder["mode"]
    if mode == "raw":
        return user_prompt, None, None, None

    if mode == "hf_chat_template":
        prompt_builder["messages"].append({"role": "user", "content": user_prompt})
        try:  # same as harness._ChatConvShim: thinking off (e.g. Qwen3)
            prompt = tokenizer.apply_chat_template(
                prompt_builder["messages"], tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                prompt_builder["messages"], tokenize=False,
                add_generation_prompt=True,
            )
        return prompt, None, None, None

    conv = prompt_builder["conv"]
    conv.append_message(conv.roles[0], user_prompt)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt(), conv.stop_token_ids, conv.stop_str, conv.name


def _finalize_prompt_turn(prompt_builder, assistant_output):
    mode = prompt_builder["mode"]
    if mode == "raw":
        return
    if mode == "hf_chat_template":
        prompt_builder["messages"].append({"role": "assistant", "content": assistant_output})
        return
    prompt_builder["conv"].messages[-1][-1] = assistant_output


def _postprocess_output(output_ids, tokenizer, stop_token_ids=None, stop_str=None, conv_name=None):
    if stop_token_ids:
        stop_token_ids_index = [i for i, token_id in enumerate(output_ids) if token_id in stop_token_ids]
        if len(stop_token_ids_index) > 0:
            output_ids = output_ids[: stop_token_ids_index[0]]

    output = tokenizer.decode(
        output_ids,
        spaces_between_special_tokens=False,
    )
    if stop_str and output.find(stop_str) > 0:
        output = output[: output.find(stop_str)]
    for special_token in tokenizer.special_tokens_map.values():
        if isinstance(special_token, list):
            for special_tok in special_token:
                output = output.replace(special_tok, "")
        else:
            output = output.replace(special_token, "")
    output = output.strip()

    if conv_name == "xgen" and output.startswith("Assistant:"):
        output = output.replace("Assistant:", "", 1).strip()
    return output


def _summarize_choice(choice):
    total_time = float(sum(choice["wall_time"]))
    total_tokens = int(sum(choice["new_tokens"]))
    accept_lengths = choice.get("accept_lengths", [])
    mean_accept_length = float(np.mean(accept_lengths)) if accept_lengths else 0.0
    mean_steps = float(np.mean(choice["decoding_steps"])) if choice["decoding_steps"] else 0.0

    if "acceptance_rate" in choice:
        accept_ratio = float(choice["acceptance_rate"])
    else:
        total_accept = int(sum(accept_lengths)) if accept_lengths else 0
        accept_ratio = float(total_accept / max(total_tokens, 1))

    return {
        "latency": total_time,
        "tokens_per_sec": float(total_tokens / max(total_time, 1e-6)),
        "mean_accept_length": mean_accept_length,
        "mean_accept_ratio": accept_ratio,
        "mean_steps": mean_steps,
    }


def _summarize_question(choices):
    choice_summaries = [_summarize_choice(choice) for choice in choices]
    return {
        "latency": float(np.mean([item["latency"] for item in choice_summaries])),
        "tokens_per_sec": float(np.mean([item["tokens_per_sec"] for item in choice_summaries])),
        "mean_accept_length": float(np.mean([item["mean_accept_length"] for item in choice_summaries])),
        "mean_accept_ratio": float(np.mean([item["mean_accept_ratio"] for item in choice_summaries])),
        "mean_steps": float(np.mean([item["mean_steps"] for item in choice_summaries])),
    }


def _init_metrics_summary():
    return {
        "latencies": [],
        "tokens_per_sec": [],
        "accept_lengths": [],
        "accept_ratios": [],
        "steps": [],
        "accept_length_sum": 0.0,
        "accept_length_count": 0,
    }


def _merge_metrics_summaries(metrics_summaries):
    merged = _init_metrics_summary()
    for summary in metrics_summaries:
        if not summary:
            continue
        merged["latencies"].extend(summary.get("latencies", []))
        merged["tokens_per_sec"].extend(summary.get("tokens_per_sec", []))
        merged["accept_lengths"].extend(summary.get("accept_lengths", []))
        merged["accept_ratios"].extend(summary.get("accept_ratios", []))
        merged["steps"].extend(summary.get("steps", []))
        merged["accept_length_sum"] += float(summary.get("accept_length_sum", 0.0))
        merged["accept_length_count"] += int(summary.get("accept_length_count", 0))
    return merged


def _write_spec_metrics(answer_file, metrics_summary, model_id, max_new_tokens, temperature):
    if not metrics_summary["latencies"]:
        return

    spec_metrics = {
        "model_id": model_id,
        "num_questions": len(metrics_summary["latencies"]),
        "mean_latency": float(np.mean(metrics_summary["latencies"])),
        "total_latency": float(np.sum(metrics_summary["latencies"])),
        "mean_tokens_per_sec": float(np.mean(metrics_summary["tokens_per_sec"])),
        "mean_accept_length": float(np.mean(metrics_summary["accept_lengths"])),
        "mean_accept_ratio": float(np.mean(metrics_summary["accept_ratios"])),
        "mean_steps": float(np.mean(metrics_summary["steps"])),
        "timestamp": time.time(),
        "meta": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    }

    if answer_file.endswith(".jsonl"):
        spec_metrics_path = answer_file[:-6] + "_spec_metrics.jsonl"
    else:
        spec_metrics_path = f"{answer_file}_spec_metrics.jsonl"

    with open(spec_metrics_path, "w", encoding="utf-8") as fout:
        json.dump(spec_metrics, fout, indent=2, ensure_ascii=False)
        fout.write("\n")


def _get_warmup_kwargs(kwargs):
    warmup_kwargs = dict(kwargs)
    statistics = warmup_kwargs.get("statistics")
    if isinstance(statistics, dict):
        warmup_statistics = dict(statistics)
        warmup_statistics["optimization"] = False
        warmup_statistics["draft_cycle_search"] = False
        warmup_kwargs["statistics"] = warmup_statistics
    return warmup_kwargs


def run_eval(
        model,
        tokenizer,
        forward_func,
        model_id,
        question_file,
        question_begin,
        question_end,
        answer_file,
        max_new_tokens,
        num_choices,
        num_gpus_per_model,
        num_gpus_total,
        **kwargs,
):
    questions = load_questions(question_file, question_begin, question_end)
    benchmark_name = _infer_benchmark_name(question_file)

    # Split the question file into `num_gpus` files
    assert num_gpus_total % num_gpus_per_model == 0
    use_ray = num_gpus_total // num_gpus_per_model > 1

    if use_ray:
        import ray
        ray.init()
        get_answers_func = ray.remote(num_gpus=num_gpus_per_model)(
            get_model_answers
        ).remote
    else:
        get_answers_func = get_model_answers

    num_chunks = num_gpus_total // num_gpus_per_model
    chunk_size = max(1, len(questions) // num_chunks) if questions else 1
    ans_handles = []
    for i in range(0, len(questions), chunk_size):
        ans_handles.append(
            get_answers_func(
                model,
                tokenizer,
                forward_func,
                model_id,
                questions[i: i + chunk_size],
                answer_file,
                max_new_tokens,
                num_choices,
                benchmark_name,
                **kwargs,
            )
        )

    if use_ray:
        metrics_summaries = ray.get(ans_handles)
    else:
        metrics_summaries = ans_handles

    merged_metrics = _merge_metrics_summaries(metrics_summaries)
    if merged_metrics["accept_length_count"] > 0:
        print("#Mean accepted tokens: ", merged_metrics["accept_length_sum"] / merged_metrics["accept_length_count"])
    else:
        print("#Mean accepted tokens: N/A")

    _write_spec_metrics(
        answer_file=answer_file,
        metrics_summary=merged_metrics,
        model_id=model_id,
        max_new_tokens=max_new_tokens,
        temperature=kwargs.get("temperature"),
    )


@torch.inference_mode()
def get_model_answers(
        model,
        tokenizer,
        forward_func,
        model_id,
        questions,
        answer_file,
        max_new_tokens,
        num_choices,
        benchmark_name,
        **kwargs,
):
    if not questions:
        return _init_metrics_summary()

    model.eval()
    print('Check model training state:', model.training)

    cuda_visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
    print('CUDA VISIBLE DEVICES:', cuda_visible_devices)
    print('Benchmark:', benchmark_name)

    question = questions[0]
    warmup_builder = _init_prompt_builder(model, tokenizer, benchmark_name, model_id)
    print('Prompt format:', warmup_builder["name"])
    warmup_kwargs = _get_warmup_kwargs(kwargs)

    # warmup
    for _ in range(3):
        torch.manual_seed(0)
        prompt_builder = _init_prompt_builder(model, tokenizer, benchmark_name, model_id)
        turns = []
        steps = []
        new_tokens = []
        wall_time = []
        for j in range(len(question["turns"])):
            qs = question["turns"][j]
            prompt, stop_token_ids, stop_str, conv_name = _prepare_prompt(prompt_builder, tokenizer, qs)
            inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
            input_ids = inputs.input_ids
            total_time = 0.0
            output = "ERROR"
            new_token = 0
            step = 0
            try:
                torch.cuda.synchronize()
                start_time = time.time()
                output_ids, new_token, step, accept_length_tree = forward_func(
                    inputs,
                    model,
                    tokenizer,
                    max_new_tokens,
                    **warmup_kwargs,
                )
                torch.cuda.synchronize()
                total_time = time.time() - start_time
                output_ids = output_ids[0][len(input_ids[0]):]
                output = _postprocess_output(
                    output_ids,
                    tokenizer,
                    stop_token_ids=stop_token_ids,
                    stop_str=stop_str,
                    conv_name=conv_name,
                )
            except RuntimeError as e:
                print("ERROR question ID: ", question["question_id"])
                output = "ERROR"

            turns.append(output)
            steps.append(int(step))
            new_tokens.append(int(new_token))
            wall_time.append(total_time)
            _finalize_prompt_turn(prompt_builder, output)
    print('Warmup done')

    metrics_summary = _init_metrics_summary()
    for question in tqdm(questions):

        choices = []
        for i in range(num_choices):
            cur_accept_lengths_tree = []
            cur_draft_tokens = 0
            draft_cycle_records_by_turn = []
            torch.manual_seed(i)
            prompt_builder = _init_prompt_builder(model, tokenizer, benchmark_name, model_id)
            turns = []
            steps = []
            new_tokens = []
            wall_time = []
            for j in range(len(question["turns"])):
                qs = question["turns"][j]
                prompt, stop_token_ids, stop_str, conv_name = _prepare_prompt(prompt_builder, tokenizer, qs)
                inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
                input_ids = inputs.input_ids
                total_time = 0.0
                output = "ERROR"
                new_token = 0
                step = 0
                accept_length_tree = []
                try:
                    statistics = kwargs.get("statistics")
                    if isinstance(statistics, dict):
                        statistics["runtime_context"] = {
                            "question_id": question["question_id"],
                            "category": question["category"],
                            "turn_id": int(j + 1),
                            "choice_index": int(i),
                            "model_id": model_id,
                        }
                    torch.cuda.synchronize()
                    start_time = time.time()
                    output_ids, new_token, step, accept_length_tree = forward_func(
                        inputs,
                        model,
                        tokenizer,
                        max_new_tokens,
                        **kwargs,
                    )
                    if kwargs.get("statistics", {}).get("draft_cycle_search", False):
                        turn_cycle_records = kwargs["statistics"].get("last_cycle_records", [])
                        draft_cycle_records_by_turn.append(
                            [dict(row) for row in turn_cycle_records]
                        )
                    draft_token_num = getattr(model, "_draft_token_num", None)
                    if draft_token_num is not None:
                        cur_draft_tokens += int(draft_token_num)
                    torch.cuda.synchronize()
                    total_time = time.time() - start_time
                    output_ids = output_ids[0][len(input_ids[0]):]
                    output = _postprocess_output(
                        output_ids,
                        tokenizer,
                        stop_token_ids=stop_token_ids,
                        stop_str=stop_str,
                        conv_name=conv_name,
                    )
                except RuntimeError as e:
                    print("ERROR question ID: ", question["question_id"])
                    output = "ERROR"
                    if kwargs.get("statistics", {}).get("draft_cycle_search", False):
                        draft_cycle_records_by_turn.append([])
                finally:
                    statistics = kwargs.get("statistics")
                    if isinstance(statistics, dict):
                        statistics["runtime_context"] = {}

                turns.append(output)
                steps.append(int(step))
                new_tokens.append(int(new_token))
                wall_time.append(total_time)
                cur_accept_lengths_tree.extend(accept_length_tree)
                _finalize_prompt_turn(prompt_builder, output)
            choice = {
                "index": i,
                "turns": turns,
                "decoding_steps": steps,
                "new_tokens": new_tokens,
                "wall_time": wall_time,
                "accept_lengths": cur_accept_lengths_tree,
            }
            if cur_draft_tokens > 0:
                choice["draft_tokens"] = cur_draft_tokens
                choice["acceptance_rate"] = (
                    sum(cur_accept_lengths_tree) - len(cur_accept_lengths_tree)
                ) / cur_draft_tokens
            if kwargs.get("statistics", {}).get("draft_cycle_search", False):
                choice["draft_cycle_records"] = draft_cycle_records_by_turn
            choices.append(choice)

        # Dump answers
        os.makedirs(os.path.dirname(answer_file), exist_ok=True)
        with open(os.path.expanduser(answer_file), "a") as fout:
            ans_json = {
                "question_id": question["question_id"],
                "category": question["category"],
                "answer_id": shortuuid.uuid(),
                "model_id": model_id,
                "choices": choices,
                "tstamp": time.time(),
            }
            fout.write(json.dumps(ans_json) + "\n")

        question_summary = _summarize_question(choices)
        metrics_summary["latencies"].append(question_summary["latency"])
        metrics_summary["tokens_per_sec"].append(question_summary["tokens_per_sec"])
        metrics_summary["accept_lengths"].append(question_summary["mean_accept_length"])
        metrics_summary["accept_ratios"].append(question_summary["mean_accept_ratio"])
        metrics_summary["steps"].append(question_summary["mean_steps"])
        metrics_summary["accept_length_sum"] += float(sum(sum(choice["accept_lengths"]) for choice in choices))
        metrics_summary["accept_length_count"] += int(sum(len(choice["accept_lengths"]) for choice in choices))

    return metrics_summary


def reorg_answer_file(answer_file):
    """Sort by question id and de-duplication"""
    answers = {}
    with open(answer_file, "r") as fin:
        for l in fin:
            l = l.strip()
            if not l:
                continue
            try:
                qid = json.loads(l)["question_id"]
            except json.JSONDecodeError:
                continue
            answers[qid] = l + "\n"

    qids = sorted(list(answers.keys()))
    with open(answer_file, "w") as fout:
        for qid in qids:
            fout.write(answers[qid])
