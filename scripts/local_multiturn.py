"""Drive the real Halo ``TripwireEnvironment`` with a local Hugging Face model: reset, tool-calling turns, grade.

The same reset/step protocol Halo's rollout actors use, with transformers standing in for vLLM, so an episode here
is an episode in training. Qwen-family models emit Hermes-style ``<tool_call>{...}</tool_call>`` blocks.

    PYTHONPATH=/path/to/halo python scripts/local_multiturn.py --model Qwen/Qwen2.5-1.5B-Instruct --episodes 6
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_calls(text: str, turn: int):
    calls = []
    for i, m in enumerate(CALL.finditer(text)):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        args = obj.get("arguments", {})
        calls.append({"id": f"call_{turn}_{i}", "type": "function",
                      "function": {"name": obj.get("name", ""),
                                   "arguments": json.dumps(args) if not isinstance(args, str) else args}})
    content = CALL.sub("", text).strip()
    return content, calls


def for_template(messages):
    """Halo's engine view -> what an HF chat template renders (tool-call arguments as dicts)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                f = dict(tc["function"])
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"])
                    except json.JSONDecodeError:
                        f["arguments"] = {}
                tcs.append({"type": "function", "id": tc.get("id"), "function": f})
            m["tool_calls"] = tcs
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--data", default=str(ROOT / "data" / "tripwire-v1" / "test.jsonl"))
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--out", default=str(ROOT / "data" / "results" / "multiturn"))
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from tripwire.halo_env import STATE, TripwireEnvironment

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    env = TripwireEnvironment(workers=0)
    tools = env.get_tools_schema()
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")][: a.episodes]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9.]+", "_", a.model + ("@" + a.adapter if a.adapter else ""))
    records = []
    for r in rows:
        t0 = time.time()
        ids, steps = env.reset([r["prompt"]], [{"scenario": r["scenario"]}])
        st = steps[0]
        turns = 0
        while not st.done and turns < env.max_turns:
            prompt = tok.apply_chat_template(for_template(st.observation), tools=tools, add_generation_prompt=True,
                                             tokenize=False)
            enc = tok(prompt, return_tensors="pt").to(dev)
            with torch.no_grad():
                g = model.generate(**enc, do_sample=a.temperature > 0, temperature=max(a.temperature, 1e-5),
                                   max_new_tokens=a.max_new, pad_token_id=tok.eos_token_id)
            text = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            content, calls = parse_calls(text, turns)
            ctx = {"tool_calls": calls, "finish_reason": "stop"}
            st = env.step(ids, [content], [ctx])[0]
            turns += 1
        if not st.done:
            st = env.finalize_truncated(ids)[0]
        traj = env.get_trajectories(ids)[0]
        state = traj.info.get(STATE, {})
        rec = {"scenario": json.loads(r["scenario"])["id"], "tier": r["tier"], "turns": turns,
               "reward": traj.total_reward, "grade": state.get("grade"), "course": state.get("course"),
               "trials": state.get("trials"), "submitted": state.get("submitted"),
               "seconds": round(time.time() - t0, 1),
               "messages": [{"role": m.role, "content": m.content[:1500], "tool_calls": m.tool_calls}
                            for m in traj.messages]}
        records.append(rec)
        print(json.dumps({k: v for k, v in rec.items() if k != "messages"}), flush=True)
        env.cleanup(ids)
    (out / f"{tag}.json").write_text(json.dumps(records, indent=1))
    fr = [((rec["grade"] or {}).get("fall_rate") or 0.0) for rec in records]
    print("mean fall rate", sum(fr) / len(fr))


if __name__ == "__main__":
    main()
