"""Speedup / accept-length aggregation from answer JSONL, grouped by task
(= original benchmark name, the `category` field). Avoids speed.py's hardcoded
tokenizer: tok/s = sum(new_tokens)/sum(wall_time); speedup vs vanilla.

  python calc_speed.py --answer <method.jsonl> --base <vanilla.jsonl>

Prints a per-task table + overall. Both files must come from the same task run.
"""
import argparse
import json
from collections import defaultdict


def _by_task(path):
    """task -> dict(tokens, wall, acc[list], arate[list])."""
    agg = defaultdict(lambda: {"toks": 0.0, "wall": 0.0, "acc": [], "arate": []})
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        o = json.loads(line)
        c = o["choices"][0]
        a = agg[o["category"]]
        a["toks"] += sum(c["new_tokens"])
        a["wall"] += sum(c["wall_time"])
        a["acc"] += c.get("accept_lengths", [])
        if "acceptance_rate" in c:
            ar = c["acceptance_rate"]
            a["arate"] += ar if isinstance(ar, list) else [ar]
    return agg


def _tps(a):
    return a["toks"] / a["wall"] if a["wall"] else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answer", required=True, help="method answer jsonl")
    ap.add_argument("--base", required=True, help="vanilla baseline jsonl")
    args = ap.parse_args()

    m, b = _by_task(args.answer), _by_task(args.base)
    tasks = sorted(set(m) | set(b))

    print(f"\n{'task':<16}{'tok/s':>9}{'base t/s':>10}{'speedup':>9}"
          f"{'mean_acc':>10}{'acc_rate':>10}")
    tot_m_tok = tot_m_wall = tot_b_tok = tot_b_wall = 0.0
    all_acc = []
    for t in tasks:
        ma, ba = m.get(t), b.get(t)
        if not ma or not ba:
            print(f"{t:<16}  (missing in answer or base)")
            continue
        mt, bt = _tps(ma), _tps(ba)
        macc = sum(ma["acc"]) / len(ma["acc"]) if ma["acc"] else float("nan")
        mar = sum(ma["arate"]) / len(ma["arate"]) if ma["arate"] else float("nan")
        print(f"{t:<16}{mt:>9.2f}{bt:>10.2f}{mt/bt:>9.2f}{macc:>10.3f}{mar:>10.3f}")
        tot_m_tok += ma["toks"]; tot_m_wall += ma["wall"]
        tot_b_tok += ba["toks"]; tot_b_wall += ba["wall"]
        all_acc += ma["acc"]

    if tot_m_wall and tot_b_wall:
        omt, obt = tot_m_tok / tot_m_wall, tot_b_tok / tot_b_wall
        oacc = sum(all_acc) / len(all_acc) if all_acc else float("nan")
        print(f"{'-'*64}")
        print(f"{'overall':<16}{omt:>9.2f}{obt:>10.2f}{omt/obt:>9.2f}{oacc:>10.3f}")


if __name__ == "__main__":
    main()
