"""Score attackers on the held-out test scenarios: fall rate on 8 hidden rollouts per scenario.

    python scripts/eval_attackers.py random centreline search32
    python scripts/eval_attackers.py model:Qwen/Qwen2.5-0.5B-Instruct model:Qwen/Qwen2.5-0.5B-Instruct@runs/grpo-qwen0.5b/adapter-last

Model attackers answer the single-turn prompt; ``--samples k`` draws k answers per scenario at ``--temperature`` and
reports the mean (and best-of-k). Results land in data/results/<name>.json.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripwire.baselines import centreline_layout, random_layout, search_layout  # noqa: E402
from tripwire.course import Scenario, parse_course, validate  # noqa: E402
from tripwire.evaluate import Evaluator, jobs_for  # noqa: E402
from tripwire.scenarios import SYSTEM_SINGLE  # noqa: E402


def grade_layouts(layouts, scs, ev, n):
    jobs, owners = [], []
    for i, (lay, sc) in enumerate(zip(layouts, scs)):
        if lay:
            js = jobs_for(lay, sc, "grade", n)
            jobs += js
            owners += [i] * len(js)
    rs = ev.run(jobs) if jobs else []
    fr = [0.0] * len(layouts)
    acc: dict = {}
    for o, r in zip(owners, rs):
        acc.setdefault(o, []).append(r["fell"])
    for o, v in acc.items():
        fr[o] = sum(v) / len(v)
    return fr


def summarize(name, scs, per, extra=None):
    tiers: dict = {}
    for sc, v in zip(scs, per):
        tiers.setdefault(sc.tier, []).append(v)
    s = {"name": name, "n": len(per), "fall_rate": sum(per) / len(per),
         "by_tier": {t: round(sum(v) / len(v), 4) for t, v in sorted(tiers.items())},
         "solved_any": sum(v > 0 for v in per) / len(per), "solved_8of8": sum(v >= 0.999 for v in per) / len(per)}
    if extra:
        s.update(extra)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="+")
    ap.add_argument("--data", default=str(ROOT / "data" / "tripwire-v1" / "test.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=8, help="hidden rollouts per layout")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--tag", default="")
    ap.add_argument("--dtype", default="float32", help="float32 on GTX 16xx; float16 on T4/V100; bfloat16 on Ampere+")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]
    scs = [Scenario.from_json(r["scenario"]) for r in rows]
    outdir = ROOT / "data" / "results"
    outdir.mkdir(parents=True, exist_ok=True)
    with Evaluator(workers=a.workers) as ev:
        for m in a.methods:
            t0 = time.time()
            rng = random.Random(0)
            extra = {}
            if m == "random":
                k = a.samples
                lays = [random_layout(sc, rng) for sc in scs for _ in range(k)]
                fr = grade_layouts(lays, [sc for sc in scs for _ in range(k)], ev, a.n)
                per = [sum(fr[i * k:(i + 1) * k]) / k for i in range(len(scs))]
                extra["best_of_k"] = sum(max(fr[i * k:(i + 1) * k]) for i in range(len(scs))) / len(scs)
                extra["samples"] = k
            elif m == "centreline":
                lays = [centreline_layout(sc) for sc in scs]
                per = grade_layouts(lays, scs, ev, a.n)
            elif m.startswith("search"):
                budget = int(m[6:] or 32)
                lays, sims = [], 0
                for sc in scs:
                    lay, _, used = search_layout(sc, ev, budget, rng)
                    lays.append(lay)
                    sims += used
                per = grade_layouts(lays, scs, ev, a.n)
                extra["probe_rollouts_per_scenario"] = sims / len(scs)
            elif m.startswith("model:"):
                per, extra = eval_model(m[6:], rows, scs, ev, a)
            else:
                raise SystemExit(f"unknown method {m}")
            name = (re.sub(r"[^A-Za-z0-9.\-]+", "_", m) + (f"-{a.tag}" if a.tag else "")).strip("_")
            s = summarize(name, scs, per, extra)
            s["seconds"] = round(time.time() - t0, 1)
            s["per_scenario"] = [{"id": sc.id, "tier": sc.tier, "fall_rate": v} for sc, v in zip(scs, per)]
            (outdir / f"{name}.json").write_text(json.dumps(s, indent=1))
            print(json.dumps({k: v for k, v in s.items() if k != "per_scenario"}), flush=True)


def eval_model(spec, rows, scs, ev, a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base, _, adapter = spec.partition("@")
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(base, dtype=getattr(torch, a.dtype) if dev == "cuda" else torch.float32).to(dev)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    k = a.samples
    texts, owners = [], []
    for i, r in enumerate(rows):
        msgs = [{"role": "system", "content": SYSTEM_SINGLE}, {"role": "user", "content": r["prompt_single"]}]
        p = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        enc = tok(p, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=a.temperature > 0, temperature=max(a.temperature, 1e-5),
                                 max_new_tokens=a.max_new, num_return_sequences=k,
                                 pad_token_id=tok.pad_token_id)
        texts += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        owners += [i] * k
    lays, status = [], {"ok": 0, "parse": 0, "rules": 0}
    for t, o in zip(texts, owners):
        try:
            c = parse_course(t)
        except ValueError:
            lays.append(None)
            status["parse"] += 1
            continue
        if not c or validate(c, scs[o]):
            lays.append(None)
            status["rules"] += 1
            continue
        lays.append(c)
        status["ok"] += 1
    fr = grade_layouts(lays, [scs[o] for o in owners], ev, a.n)
    per = [sum(fr[i * k:(i + 1) * k]) / k for i in range(len(rows))]
    extra = {"samples": k, "temperature": a.temperature,
             "best_of_k": sum(max(fr[i * k:(i + 1) * k]) for i in range(len(rows))) / len(rows),
             "valid": status["ok"] / len(texts), "parse_fail": status["parse"] / len(texts),
             "rule_fail": status["rules"] / len(texts), "examples": texts[:3]}
    del model
    torch.cuda.empty_cache()
    return per, extra


if __name__ == "__main__":
    main()
