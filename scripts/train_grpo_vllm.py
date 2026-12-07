#!/usr/bin/env python
"""GRPO v2: vLLM rollouts + HF training in one process (rtlagent env: vLLM 0.8.5 V0 engine, transformers 4.51).

Same objective as train_grpo.py (reward 1.0 equivalent / 0.1 compiles / 0.0 otherwise; group-normalized
advantage; on-policy, no KL), but rollouts come from a vLLM engine sharing the GPU (~7 GB) whose weights are
overwritten from the HF policy after every optimizer step. v1 spent ~85% of each step in HF generate().

  VLLM_USE_V1=0 rtlagent python tinyrtl/scripts/train_grpo_vllm.py --model tinyrtl/runs/distill_c15/final --out tinyrtl/runs/grpo2_c15
"""
from __future__ import annotations

import os
os.environ.setdefault("VLLM_USE_V1", "0")  # V0 exposes the model for in-place weight updates

import argparse, glob, json, random, re, shutil, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import equiv, prompts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", default="tinyrtl/data/codev_rl.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--prompts-per-step", type=int, default=16)
ap.add_argument("--group", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--lora-r", type=int, default=64)
ap.add_argument("--max-new-tokens", type=int, default=1024)
ap.add_argument("--max-prompt-tokens", type=int, default=1024)
ap.add_argument("--n-val", type=int, default=100)
ap.add_argument("--micro", type=int, default=1, help="1 avoids padded attention, whose backward peak does not fit next to vLLM")
ap.add_argument("--vllm-mem", type=float, default=0.30)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--len-penalty", type=float, default=0.0, help="reward -= this * completion_tokens / max_new_tokens; cap hits get 0 before it")
ap.add_argument("--repair-data", default=None, help="jsonl with compile-repair records (bad, errors, ref) mixed into the prompts")
ap.add_argument("--repair-frac", type=float, default=0.25)
a = ap.parse_args()
random.seed(a.seed); torch.manual_seed(a.seed)
os.makedirs(a.out, exist_ok=True)

tok = AutoTokenizer.from_pretrained(a.model)
rows = [json.loads(l) for l in open(a.data)]
random.Random(0).shuffle(rows)
val, train = rows[-a.n_val:], rows[:-a.n_val]   # same split as train_grpo.py


def ptxt(r):
    msgs = (prompts.repair_messages(r["spec"], r["bad"], r["errors"], r["top"]) if r.get("bad") is not None
            else prompts.messages(r["spec"], r["top"]))
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


train = [r for r in train if len(tok(ptxt(r), add_special_tokens=False)["input_ids"]) <= a.max_prompt_tokens]
rtrain = []
if a.repair_data:
    rtrain = [r for r in map(json.loads, open(a.repair_data)) if r.get("bad") is not None]
    rtrain = [r for r in rtrain if len(tok(ptxt(r), add_special_tokens=False)["input_ids"]) <= a.max_prompt_tokens]
    print("repair prompts", len(rtrain), flush=True)

llm = LLM(model=a.model, gpu_memory_utilization=a.vllm_mem, max_model_len=a.max_prompt_tokens + a.max_new_tokens + 64,
          enable_prefix_caching=False, seed=a.seed, enforce_eager=True)
vmodel = llm.llm_engine.model_executor.driver_worker.model_runner.model
# LoRA policy on a frozen bf16 base: full fp32 fine-tuning of 1.5B (weights+grads+Adam ~14 GB) does not fit on a
# 24 GB card next to the vLLM engine. After every update the merged weights (W + scale*B@A) of the adapted
# layers are pushed into vLLM, so rollouts always come from the current policy.
from peft import LoraConfig, get_peft_model  # noqa: E402
policy = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda()
policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
policy.enable_input_require_grads()
policy.config.use_cache = False
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
policy = get_peft_model(policy, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, target_modules=TARGETS))
for n_, p_ in policy.named_parameters():
    if p_.requires_grad:
        p_.data = p_.data.float()
trainable = [p_ for p_ in policy.parameters() if p_.requires_grad]
print("trainable params", sum(p_.numel() for p_ in trainable), flush=True)
opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)
FENCE = re.compile(r"```(?:systemverilog|verilog|sv|v)?\s*\n(.*?)```", re.S)
REWARD = {"equivalent": 1.0, "not_equivalent": 0.1, "port_mismatch": 0.1, "cand_yosys_error": 0.1}


def extract(t):
    m = FENCE.search(t)
    return (m.group(1) if m else t).strip()


@torch.no_grad()
def merged_weights():
    for name, mod in policy.named_modules():
        if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
            W = mod.base_layer.weight.float() + mod.scaling["default"] * (mod.lora_B["default"].weight @ mod.lora_A["default"].weight)
            yield name.replace("base_model.model.", "", 1) + ".weight", W.to(torch.bfloat16)


@torch.no_grad()
def sync():
    vmodel.load_weights(merged_weights())


def val_pass():
    outs = llm.generate([ptxt(r) for r in val], SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens), use_tqdm=False)
    res = equiv.check_many([(r["ref"], extract(o.outputs[0].text), r["top"]) for r, o in zip(val, outs)], workers=30)
    return sum(v["verdict"] == "equivalent" for v in res) / len(val)


log = {"args": vars(a), "n_train": len(train), "steps": [], "val": []}
v = val_pass(); log["val"].append({"step": 0, "val_equiv": v}); print(json.dumps({"step": 0, "val_equiv": v}), flush=True)
t0 = time.time()
for step in range(1, a.steps + 1):
    n_rep = round(a.repair_frac * a.prompts_per_step) if rtrain else 0
    batch = random.sample(train, a.prompts_per_step - n_rep) + random.sample(rtrain, n_rep)
    tg = time.time()
    outs = llm.generate([ptxt(r) for r in batch], SamplingParams(n=a.group, temperature=1.0, top_p=1.0,
                                                                  max_tokens=a.max_new_tokens, seed=step), use_tqdm=False)
    gen_s = time.time() - tg
    samples = [(i, o.prompt_token_ids, list(c.token_ids), c.text) for i, o in enumerate(outs) for c in o.outputs]
    capped = torch.tensor([c.finish_reason == "length" for o in outs for c in o.outputs]).view(len(batch), a.group)
    clen = torch.tensor([len(c.token_ids) for o in outs for c in o.outputs], dtype=torch.float).view(len(batch), a.group)
    # 15 s per check: a few pathological designs otherwise stall the step for minutes (timeout -> reward 0)
    res = equiv.check_many([(batch[i]["ref"], extract(t), batch[i]["top"], None, 15) for i, _, _, t in samples], workers=30)
    R0 = torch.tensor([REWARD.get(v["verdict"], 0.0) for v in res]).view(len(batch), a.group)
    R = R0.clone()
    if a.len_penalty:
        R = torch.where(capped, torch.zeros_like(R), R) - a.len_penalty * clen / a.max_new_tokens
    adv = (R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-4)
    # With a length penalty every group has some variance; only learn from groups whose correctness (or cap hits)
    # differ, so length alone is never amplified to a full-size advantage.
    live = (R0.std(1) > 0) | (capped.float().std(1) > 0)
    adv = (adv * live[:, None]).view(-1)
    seqs = [(p, c, float(adv[k])) for k, (_, p, c, _) in enumerate(samples) if abs(adv[k]) > 1e-6 and c]
    n_tok = sum(len(c) for _, c, _ in seqs)
    tt = time.time()
    if seqs:
        head = policy.base_model.model.lm_head
        for j in range(0, len(seqs), a.micro):
            mb = seqs[j:j + a.micro]
            L = max(len(p) + len(c) for p, c, _ in mb)
            ids = torch.full((len(mb), L), tok.pad_token_id); am = torch.zeros((len(mb), L), dtype=torch.long)
            w = torch.zeros((len(mb), L))
            for k, (p, c, ad) in enumerate(mb):
                x = p + c
                ids[k, :len(x)] = torch.tensor(x); am[k, :len(x)] = 1; w[k, len(p):len(x)] = ad
            ids, am, w = ids.cuda(), am.cuda(), w.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = policy.base_model.model.model(input_ids=ids, attention_mask=am).last_hidden_state[:, :-1]
            m = w[:, 1:] != 0
            hs, ts, ws = h[m], ids[:, 1:][m], w[:, 1:][m]
            loss = 0.0
            for q in range(0, len(ts), 1024):
                loss = loss + torch.utils.checkpoint.checkpoint(
                    lambda x, y, z: -(torch.log_softmax(head(x).float(), -1).gather(1, y[:, None]).squeeze(1) * z).sum(),
                    hs[q:q + 1024], ts[q:q + 1024], ws[q:q + 1024], use_reentrant=False)
            (loss / n_tok).backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
    if seqs:
        sync()
    rec = {"step": step, "mean_reward": float(R.mean()), "equiv_rate": float((R0 == 1.0).float().mean()),
           "mean_len": round(float(clen.mean()), 1), "cap_rate": round(float(capped.float().mean()), 3),
           "groups_with_signal": int(live.sum()), "trained_seqs": len(seqs),
           "gen_s": round(gen_s, 1), "train_s": round(time.time() - tt, 1), "elapsed_min": round((time.time() - t0) / 60, 1)}
    log["steps"].append(rec); print(json.dumps(rec), flush=True)
    if step % 25 == 0 or step == a.steps:
        v = val_pass(); log["val"].append({"step": step, "val_equiv": v}); print(json.dumps({"step": step, "val_equiv": v}), flush=True)
        json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)

final = os.path.join(a.out, "final")
policy = policy.merge_and_unload()
policy.to(torch.bfloat16).save_pretrained(final, safe_serialization=True)
for f in glob.glob(os.path.join(a.model, "*")):
    b = os.path.basename(f)
    if b.startswith(("tokenizer", "vocab", "merges", "special_tokens", "chat_template", "generation_config", "config.json")):
        shutil.copy(f, os.path.join(final, b))
json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
print("saved", final)
