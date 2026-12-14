"""Shared evaluation harness — Spec-Bench's run_eval/forward_func flow,
reimplemented as our own self-contained code (no Spec-Bench folder vendored).

Adds `load_data(task, source, ...)`:
  - source="spec_bench" (default): reuse Spec-Bench's fixed 80-row subsets,
    but split by ORIGINAL benchmark name (task). No sampling (rows are fixed).
  - source="original": load from the original HF dataset, shuffle(seed).select(N).
    Swappable later via the same interface.

forward_func contract (unchanged from Spec-Bench):
    forward_func(inputs, model, tokenizer, max_new_tokens, **kwargs)
        -> (output_ids, new_token, step, accept_length_list)
"""
import json
import os
import time

import numpy as np
import shortuuid
import torch
from tqdm import tqdm

from fastchat.model import get_conversation_template

_HERE = os.path.dirname(os.path.abspath(__file__))
SPEC_BENCH_QUESTION_FILE = os.path.join(_HERE, "data", "spec_bench_question.jsonl")

# task (original benchmark name) -> Spec-Bench category
MT_CATS = {"writing", "roleplay", "reasoning", "math",
           "coding", "extraction", "stem", "humanities"}
SPEC_CAT = {
    "gsm8k": "math_reasoning",
    "cnndm": "summarization",
    "nq": "qa",
    "wmt14": "translation",
    "dpr_rag": "rag",   # retrieved documents are embedded in the Spec-Bench prompts
}
ACTIVE_TASKS = ["mt_bench", "gsm8k", "cnndm", "nq", "wmt14", "dpr_rag"]


# ---------------------------------------------------------------------------
# Data loading — source switch
# ---------------------------------------------------------------------------
def _load_spec_bench(task):
    """Reuse Spec-Bench's fixed rows, relabel category -> original task name."""
    rows = [json.loads(l) for l in open(SPEC_BENCH_QUESTION_FILE)]
    cats = MT_CATS if task == "mt_bench" else {SPEC_CAT[task]}
    out = []
    for r in rows:
        if r.get("category") in cats:
            out.append({
                "question_id": r["question_id"],
                "category": task,                 # report under original name
                "turns": r["turns"],
                "reference": r.get("reference", []),
            })
    return out


def _load_original(task, seed=42, data_num=80):
    """Future swap-in: sample from the original HF dataset (SWIFT-style)."""
    from datasets import load_dataset
    if task == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        ds = ds.shuffle(seed=seed).select(range(min(data_num, len(ds))))
        rows = [{"turns": ["Question: " + e["question"] + "\nAnswer:"],
                 "reference": [e["answer"]]} for e in ds]
    elif task == "cnndm":
        ds = load_dataset("cnn_dailymail", "3.0.0", split="test")
        ds = ds.shuffle(seed=seed).select(range(min(data_num, len(ds))))
        rows = [{"turns": ["Article: " + e["article"] + "\nSummarize the article above."],
                 "reference": [e["highlights"]]} for e in ds]
    elif task == "nq":
        ds = load_dataset("nq_open", split="validation")
        ds = ds.shuffle(seed=seed).select(range(min(data_num, len(ds))))
        rows = [{"turns": [e["question"] + "?"],
                 "reference": e["answer"]} for e in ds]
    elif task == "wmt14":
        ds = load_dataset("wmt14", "de-en", split="test")
        ds = ds.shuffle(seed=seed).select(range(min(data_num, len(ds))))
        rows = [{"turns": ["Translate German to English: " + e["translation"]["de"]],
                 "reference": [e["translation"]["en"]]} for e in ds]
    else:
        raise ValueError(f"original source not defined for task={task}")
    return [{"question_id": 200000 + i, "category": task, **r}
            for i, r in enumerate(rows)]


def load_data(task, source="spec_bench", seed=42, data_num=80):
    """Return a list of question dicts: {question_id, category, turns, reference}."""
    if source == "spec_bench":
        return _load_spec_bench(task)
    if source == "original":
        return _load_original(task, seed=seed, data_num=data_num)
    raise ValueError(f"unknown source={source}")


# ---------------------------------------------------------------------------
# Chat-template dispatch (faithful to Spec-Bench fork)
# ---------------------------------------------------------------------------
_CHAT_SYSTEM_PROMPT = "You are a helpful assistant."


class _ChatConvShim:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.roles = ("user", "assistant")
        self.messages = []
        self.stop_str = None
        self.stop_token_ids = None
        self.name = "chat"

    def append_message(self, role, message):
        self.messages.append([role, message])

    def get_prompt(self):
        msgs = [{"role": "system", "content": _CHAT_SYSTEM_PROMPT}]
        for role, content in self.messages:
            if content is None:
                continue
            msgs.append({"role": role, "content": content})
        try:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
        except TypeError:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)


class _RawConvShim:
    def __init__(self):
        self.roles = ("user", "assistant")
        self.messages = []
        self.stop_str = None
        self.stop_token_ids = None
        self.name = "raw"

    def append_message(self, role, message):
        self.messages.append([role, message])

    def get_prompt(self):
        users = [c for r, c in self.messages if r == "user" and c is not None]
        return users[-1] if users else ""


def make_conversation(tokenizer, model_id, raw_prompt=False, force_conv=None):
    if raw_prompt:
        return _RawConvShim()
    if force_conv:                       # override tokenizer.chat_template (e.g. base LLaMA
        return get_conversation_template(force_conv)   # w/ spurious chat_template -> vicuna)
    if getattr(tokenizer, "chat_template", None):
        return _ChatConvShim(tokenizer)
    return get_conversation_template("vicuna")


# ---------------------------------------------------------------------------
# Eval driver
# ---------------------------------------------------------------------------
def run_eval(model, tokenizer, forward_func, model_id, answer_file,
             max_new_tokens, task, source="spec_bench", seed=42, data_num=80,
             num_choices=1, limit=None, **kwargs):
    questions = load_data(task, source=source, seed=seed, data_num=data_num)
    if limit:
        questions = questions[:limit]      # smoke/debug cap (applies to all sources)
    print(f"[harness] task={task} source={source} -> {len(questions)} questions")
    os.makedirs(os.path.dirname(os.path.expanduser(answer_file)), exist_ok=True)
    get_model_answers(model, tokenizer, forward_func, model_id, questions,
                      answer_file, max_new_tokens, num_choices, seed=seed, **kwargs)
    reorg_answer_file(answer_file)


@torch.inference_mode()
def get_model_answers(model, tokenizer, forward_func, model_id, questions,
                      answer_file, max_new_tokens, num_choices, **kwargs):
    model.eval()
    seed = int(kwargs.pop("seed", 42))
    raw_prompt = bool(kwargs.pop("raw_prompt", False))
    force_conv = kwargs.pop("force_conv", None)
    print("CUDA VISIBLE DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"),
          "| seed:", seed, "| raw_prompt:", raw_prompt)

    def _run_one(question):
        torch.manual_seed(seed)
        conv = make_conversation(tokenizer, model_id, raw_prompt, force_conv)
        turns, steps, new_tokens, wall_time, acc_lens = [], [], [], [], []
        draft_tok = accepted_tok = 0
        for j in range(len(question["turns"])):
            conv.append_message(conv.roles[0], question["turns"][j])
            conv.append_message(conv.roles[1], None)
            conv.stop_str = "</s>"
            inputs = tokenizer([conv.get_prompt()], return_tensors="pt").to("cuda")
            input_ids = inputs.input_ids
            try:
                torch.cuda.synchronize()
                t0 = time.time()
                output_ids, new_token, step, accept_len = forward_func(
                    inputs, model, tokenizer, max_new_tokens, **kwargs)
                torch.cuda.synchronize()
                total_time = time.time() - t0
                acc_lens.extend(accept_len)
                draft_tok += int(getattr(model, "_draft_token_num", 0) or 0)
                accepted_tok += int(getattr(model, "_accepted_draft_num", 0) or 0)
                output_ids = output_ids[0][len(input_ids[0]):]
                output = tokenizer.decode(output_ids, spaces_between_special_tokens=False)
                if conv.stop_str and output.find(conv.stop_str) > 0:
                    output = output[: output.find(conv.stop_str)]
                for st in tokenizer.special_tokens_map.values():
                    for tok in (st if isinstance(st, list) else [st]):
                        output = output.replace(tok, "")
                output = output.strip()
            except RuntimeError as e:
                print("ERROR qid", question["question_id"], "->", repr(e))
                output, step, new_token, total_time = "ERROR", 0, 0, 0.0
                torch.cuda.empty_cache()
            turns.append(output); steps.append(int(step))
            new_tokens.append(int(new_token)); wall_time.append(total_time)
            conv.messages[-1][-1] = output
        choice = {"index": 0, "turns": turns, "decoding_steps": steps,
                  "new_tokens": new_tokens, "wall_time": wall_time,
                  "accept_lengths": acc_lens}
        if draft_tok > 0:
            choice["draft_tokens"] = draft_tok
            choice["accepted_draft_tokens"] = accepted_tok
            choice["acceptance_rate"] = accepted_tok / draft_tok
        return choice

    # warmup (3x on first question)
    for _ in range(3):
        _run_one(questions[0])
    print("Warmup done")

    # Optional per-phase latency breakdown (Draft/Verify/Opt/Other), env-gated.
    # NOTE: adds cuda.synchronize() per section -> distorts throughput; run on a
    # SMALL sample separately, not the speedup sweep. Only blast/clasp emit sections.
    _profs = []
    _profile = os.environ.get("BLAST_PROFILE") == "1"
    _ks_phase = {"Draft": 0.0, "Verify": 0.0, "Opt": 0.0}  # knapspec self-timed (seconds)
    if _profile:
        for _mod in ("blast.profiling", "CLaSp.profiling"):
            try:
                _p = __import__(_mod, fromlist=["PROF"]).PROF
                _p.reset(enabled=True)   # discard warmup, time only the measured loop
                _profs.append(_p)
            except Exception:            # knapspec/vanilla: no section() profiler
                pass
        print("[PROFILE] enabled (per-phase latency; throughput is NOT comparable)")

    all_acc = []
    for question in tqdm(questions):
        choices = [_run_one(question) for _ in range(num_choices)]
        all_acc.extend(choices[0]["accept_lengths"])
        if _profile:  # accumulate knapspec self-timed phases (s) for the breakdown
            ph = getattr(model, "_knapspec_phase_s", None)
            if ph:
                _ks_phase["Draft"] += ph[0]; _ks_phase["Verify"] += ph[1]; _ks_phase["Opt"] += ph[2]
        with open(os.path.expanduser(answer_file), "a") as fout:
            fout.write(json.dumps({
                "question_id": question["question_id"],
                "category": question["category"],
                "answer_id": shortuuid.uuid(),
                "model_id": model_id,
                "choices": choices,
                "tstamp": time.time(),
            }) + "\n")
    print("#Mean accepted tokens:", np.mean(all_acc) if all_acc else float("nan"))
    _prof = next((p for p in _profs if p.totals), None)  # whichever method actually emitted sections
    if _prof is not None:                       # blast/clasp: synchronized section() profiler
        print("[PROFILE]", json.dumps(_prof.summary()))
    elif _profile and sum(_ks_phase.values()) > 0:   # knapspec: self-timed phases (ms)
        ms = {k: round(v * 1000.0, 3) for k, v in _ks_phase.items()}
        tot = sum(ms.values())
        pct = {k: round(100.0 * v / tot, 2) for k, v in ms.items()} if tot else {}
        print("[PROFILE]", json.dumps({"phase_ms": ms, "phase_pct": pct, "total_ms": round(tot, 3)}))


def reorg_answer_file(answer_file):
    answers = {}
    for l in open(answer_file):
        answers[json.loads(l)["question_id"]] = l
    with open(answer_file, "w") as fout:
        for qid in sorted(answers):
            fout.write(answers[qid])
