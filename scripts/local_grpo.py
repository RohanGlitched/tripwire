"""GRPO on one 4 GB laptop GPU: a small model learns to trip the G1, graded by MuJoCo.

This is the single-turn form of the Tripwire task (one JSON layout per answer, footfall map in the prompt), trained
with LoRA and group-relative advantages. It is the pre-competition proof that the reward is learnable; the Halo run
(configs/halo/) trains the multi-turn tool-use form at scale.

    python scripts/local_grpo.py --model Qwen/Qwen2.5-0.5B-Instruct --steps 120 --out runs/grpo-qwen0.5b
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

# torch is imported inside functions: Windows spawns the simulator workers by re-importing this file, and a
# module-level torch import would cost each of them a few hundred MB.

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripwire.course import Scenario, parse_course, validate  # noqa: E402
from tripwire.evaluate import Evaluator, jobs_for  # noqa: E402
from tripwire.scenarios import SYSTEM_SINGLE  # noqa: E402

PARSE_FAIL = -0.2
RULE_FAIL = -0.1


def load_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def score_batch(completions, scenarios, ev, n_seeds, stream="grade", lenient=True):
    """Rewards for a batch of completions.

    Parse failure: -0.2. Otherwise objects are admitted in order and an illegal one is dropped (lenient) or sinks the
    whole answer (strict). Reward = fall rate of the legal layout on hidden seeds - 0.1 x (share of objects
    dropped); a layout with nothing legal left scores -0.1. Lenient scoring gives a fresh model physics signal before
    it has learned every rule.
    """
    from tripwire.course import check_one

    rewards, info, jobs, owners = [], [], [], []
    for i, (text, sc) in enumerate(zip(completions, scenarios)):
        try:
            course = parse_course(text)
        except ValueError as e:
            rewards.append(PARSE_FAIL)
            info.append({"status": "parse", "why": str(e)[:80]})
            continue
        kept, dropped = [], []
        for p in course:
            e = check_one(p, sc, kept)
            (dropped.append(e) if e else kept.append(p))
        if not kept or (dropped and not lenient):
            rewards.append(RULE_FAIL)
            info.append({"status": "rules", "why": (dropped[0] if dropped else "no objects")[:100]})
            continue
        penalty = 0.1 * len(dropped) / max(len(course), 1)
        rewards.append(-penalty)
        info.append({"status": "ok" if not dropped else "partial", "course": [p.as_dict() for p in kept],
                     "dropped": dropped[:2]})
        js = jobs_for(kept, sc, stream, n_seeds)
        jobs += js
        owners += [i] * len(js)
    if jobs:
        rs = ev.run(jobs)
        falls: dict = {}
        for o, r in zip(owners, rs):
            falls.setdefault(o, []).append(r["fell"])
        for o, fl in falls.items():
            fr = sum(fl) / len(fl)
            rewards[o] = fr + rewards[o]
            info[o]["fall_rate"] = fr
    return rewards, info


def chat(tok, prompt):
    msgs = [{"role": "system", "content": SYSTEM_SINGLE}, {"role": "user", "content": prompt}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def generate(model, tok, prompt_texts, n, max_new, temperature, device):
    """All prompts in one left-padded batch, ``n`` samples each. Returns per-prompt (prompt_ids, comp_ids, texts)."""
    import torch

    tok.padding_side = "left"
    enc = tok(prompt_texts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=temperature > 0, temperature=max(temperature, 1e-5), top_p=1.0,
                             max_new_tokens=max_new, num_return_sequences=n, pad_token_id=tok.pad_token_id)
    plen = enc["input_ids"].shape[1]
    res = []
    for i in range(len(prompt_texts)):
        ids = enc["input_ids"][i][enc["attention_mask"][i].bool()]
        comp = out[i * n:(i + 1) * n, plen:]
        res.append((ids, comp, tok.batch_decode(comp, skip_special_tokens=True)))
    return res


def _stop_mask(comp_ids, stop_ids):
    import torch

    valid = torch.ones_like(comp_ids, dtype=torch.bool)
    for b in range(comp_ids.shape[0]):
        hits = torch.isin(comp_ids[b], stop_ids).nonzero()
        if len(hits):
            valid[b, int(hits[0]) + 1:] = False  # keep the stop token itself
    return valid


def completion_logprobs(model, prompt_ids, comp_ids, stop_ids):
    """Exact: sum of completion-token log-probs with gradients through prompt and completion (gradient checkpointing
    on). Logits only for the completion positions (``logits_to_keep``)."""
    import torch

    B, T = comp_ids.shape
    ids = torch.cat([prompt_ids.unsqueeze(0).expand(B, -1), comp_ids], 1)
    valid = _stop_mask(comp_ids, stop_ids)
    mask = torch.cat([torch.ones(B, prompt_ids.shape[0], dtype=torch.long, device=ids.device), valid.long()], 1)
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=T + 1).logits[:, :-1].float()
    lp = torch.log_softmax(logits, -1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)
    return (lp * valid).sum(1), valid.sum(1)


def prefix_cache(model, prompt_ids):
    """KV cache of the prompt minus its last token, computed once per group without gradients."""
    import torch

    with torch.no_grad():
        return model(input_ids=prompt_ids[:-1].unsqueeze(0), use_cache=True).past_key_values


def completion_logprobs_cached(model, cache, prompt_ids, comp_ids, stop_ids):
    """Fast: the prompt's keys/values come from ``cache`` (no gradient), the gradient flows through the completion
    tokens' own computation. ~10x less compute than the exact path for a 950-token prompt and 120-token answers;
    it drops the LoRA gradient that would flow through the prompt's representations (documented in the README)."""
    import copy

    import torch

    B, T = comp_ids.shape
    c = copy.deepcopy(cache)
    c.batch_repeat_interleave(B)
    inp = torch.cat([prompt_ids[-1:].unsqueeze(0).expand(B, -1), comp_ids[:, :-1]], 1)
    valid = _stop_mask(comp_ids, stop_ids)
    L = prompt_ids.shape[0] - 1
    att = torch.cat([torch.ones(B, L + 1, dtype=torch.long, device=inp.device), valid[:, :-1].long()], 1)
    logits = model(input_ids=inp, past_key_values=c, attention_mask=att, use_cache=True).logits.float()
    lp = torch.log_softmax(logits, -1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)
    return (lp * valid).sum(1), valid.sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data", default=str(ROOT / "data" / "tripwire-v1"))
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--prompts", type=int, default=4, help="scenarios per step")
    ap.add_argument("--group", type=int, default=8, help="completions per scenario")
    ap.add_argument("--seeds", type=int, default=4, help="hidden rollouts per completion during training")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "runs" / "grpo-qwen0.5b"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--dtype", default="float32", help="float32 on GTX 16xx (no fast fp16 matmul), else bfloat16")
    ap.add_argument("--strict", action="store_true", help="an illegal object sinks the whole answer")
    ap.add_argument("--exact", action="store_true", help="gradients through the prompt too (slow, checkpointed)")
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = getattr(torch, a.dtype) if device == "cuda" else torch.float32
    amp = dtype == torch.float16
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(device)
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    for n_, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rows = load_rows(Path(a.data) / "train.jsonl")
    random.shuffle(rows)
    stop_ids = torch.tensor(sorted({tok.eos_token_id, tok.pad_token_id,
                                    tok.convert_tokens_to_ids("<|im_end|>")} - {None}), device=device)
    ev = Evaluator(workers=a.workers)
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    t_start = time.time()
    cursor = 0
    try:
        for step in range(1, a.steps + 1):
            t0 = time.time()
            batch = rows[cursor:cursor + a.prompts]
            cursor += a.prompts
            if cursor >= len(rows):
                cursor = 0
                random.shuffle(rows)
            model.eval()
            model.base_model.model.gradient_checkpointing_disable()  # checkpointing turns the KV cache off
            model.base_model.model.config.use_cache = True
            scs = [Scenario.from_json(r["scenario"]) for r in batch]
            outs = []
            for r in batch:  # one prompt (x group samples) per call: a 32-row batch spills out of 4 GB VRAM
                outs += generate(model, tok, [chat(tok, r["prompt_single"])], a.group, a.max_new, a.temperature,
                                 device)
            gens = [(sc, *o) for sc, o in zip(scs, outs)]
            t_gen = time.time() - t0
            all_texts = [t for g in gens for t in g[3]]
            all_sc = [g[0] for g in gens for _ in g[3]]
            rewards, info = score_batch(all_texts, all_sc, ev, a.seeds, lenient=not a.strict)
            t_sim = time.time() - t0 - t_gen
            R = torch.tensor(rewards, dtype=torch.float32)
            Rg = R.view(len(gens), a.group)
            adv = (Rg - Rg.mean(1, keepdim=True))
            std = adv.std()
            adv = (adv / (std + 1e-4)).view(-1) if std > 1e-6 else torch.zeros_like(R)
            # policy-gradient step (on-policy, one iteration: the PPO ratio is 1, so no clipping is needed)
            if a.exact:
                model.base_model.model.gradient_checkpointing_enable()
                model.base_model.model.config.use_cache = False
            model.train()
            opt.zero_grad(set_to_none=True)
            ntok_total = 0
            loss_sum = 0.0
            for gi, (sc, pids, cids, texts) in enumerate(gens):
                A = adv[gi * a.group:(gi + 1) * a.group].to(device)
                if torch.all(A == 0):
                    continue
                cache = None if a.exact else prefix_cache(model, pids)
                for s in range(0, a.group, a.micro):
                    with torch.autocast(device, dtype=torch.float16, enabled=amp):
                        if a.exact:
                            lps, nt = completion_logprobs(model, pids, cids[s:s + a.micro], stop_ids)
                        else:
                            lps, nt = completion_logprobs_cached(model, cache, pids, cids[s:s + a.micro], stop_ids)
                    loss = -(A[s:s + a.micro] * lps).sum() / (a.max_new * a.prompts * a.group)
                    scaler.scale(loss).backward()
                    loss_sum += float(loss.detach())
                    ntok_total += int(nt.sum())
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            ok = [i for i in info if i["status"] == "ok"]
            part = [i for i in info if i["status"] == "partial"]
            rec = {
                "step": step, "reward": float(R.mean()), "fall_rate_all": float(sum(i.get("fall_rate", 0.0) for i in info) / len(info)),
                "valid": len(ok) / len(info), "partial": len(part) / len(info), "parse_fail": sum(i["status"] == "parse" for i in info) / len(info),
                "rule_fail": sum(i["status"] == "rules" for i in info) / len(info),
                "best_group_mean": float(Rg.mean(1).max()), "adv_std": float(std), "grad_norm": float(gn),
                "loss": loss_sum, "tokens": ntok_total, "t_gen": round(t_gen, 1), "t_sim": round(t_sim, 1),
                "t_step": round(time.time() - t0, 1), "elapsed_min": round((time.time() - t_start) / 60, 1),
                "tiers": [g[0].tier for g in gens],
                "sample": all_texts[int(torch.argmax(R))][:400],
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"step {step:4d} reward {rec['reward']:+.3f} fall {rec['fall_rate_all']:.3f} valid {rec['valid']:.2f} "
                  f"gen {t_gen:.0f}s sim {t_sim:.0f}s step {rec['t_step']:.0f}s", flush=True)
            if step % a.save_every == 0 or step == a.steps:
                model.save_pretrained(out / f"adapter-step{step}")
                model.save_pretrained(out / "adapter-last")
    finally:
        ev.close()
        log.close()


if __name__ == "__main__":
    main()
