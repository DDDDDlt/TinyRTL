#!/usr/bin/env python
"""GRPO with a formal-equivalence reward (jevlite env, single GPU, HF generation).

Problems: tinyrtl/data/codev_rl.jsonl ({spec, ref, top}); the last --n-val problems are held out.
Per step: B prompts x G samples from the current policy (T=1.0), reward per sample
  1.0  equivalent to the reference (tinyrtl.equiv, bounded formal check)
  0.1  compiles but not equivalent
  0.0  does not compile / no module
advantage = (r - group mean) / (group std + 1e-4); loss = -mean over sampled tokens of adv * log p
(on-policy, one update per batch, no KL term). Groups with zero reward variance carry no signal and
are skipped in the backward pass.

  jevlite python tinyrtl/scripts/train_grpo.py --model tinyrtl/runs/rc_c15/final --out tinyrtl/runs/grpo_c15
"""
from __future__ import annotations

import argparse, json, os, random, re, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import equiv, prompts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", default="tinyrtl/data/codev_rl.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--prompts-per-step", type=int, default=8)
ap.add_argument("--group", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-6)
ap.add_argument("--max-new-tokens", type=int, default=1024)
ap.add_argument("--max-prompt-tokens", type=int, default=1024)
ap.add_argument("--n-val", type=int, default=100)
ap.add_argument("--micro", type=int, default=4, help="sequences per backward micro-batch")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
random.seed(a.seed); torch.manual_seed(a.seed)
os.makedirs(a.out, exist_ok=True)

tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
rows = [json.loads(l) for l in open(a.data)]
random.Random(0).shuffle(rows)
val, train = rows[-a.n_val:], rows[:-a.n_val]


def prompt_ids(r):
    p = tok.apply_chat_template(prompts.messages(r["spec"], r["top"]), tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
    return tok(p, add_special_tokens=False)["input_ids"]


train = [r for r in train if len(prompt_ids(r)) <= a.max_prompt_tokens]
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).cuda()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
import bitsandbytes as bnb  # noqa: E402
opt = bnb.optim.AdamW8bit(model.parameters(), lr=a.lr, weight_decay=0.0)
STOP = {tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id, tok.eos_token_id}
FENCE = re.compile(r"```(?:systemverilog|verilog|sv|v)?\s*\n(.*?)```", re.S)


def extract(t):
    m = FENCE.search(t)
    return (m.group(1) if m else t).strip()


def reward(v):
    return {"equivalent": 1.0, "not_equivalent": 0.1, "port_mismatch": 0.1, "cand_yosys_error": 0.1}.get(v, 0.0)


@torch.no_grad()
def generate(batch, n, temperature):
    enc = [prompt_ids(r) for r in batch]
    L = max(map(len, enc))
    ids = torch.full((len(enc), L), tok.pad_token_id); am = torch.zeros((len(enc), L), dtype=torch.long)
    for i, e in enumerate(enc):
        ids[i, L - len(e):] = torch.tensor(e); am[i, L - len(e):] = 1
    model.eval(); model.config.use_cache = True
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(input_ids=ids.cuda(), attention_mask=am.cuda(), do_sample=temperature > 0,
                             temperature=temperature if temperature > 0 else None, top_p=1.0,
                             num_return_sequences=n, max_new_tokens=a.max_new_tokens, pad_token_id=tok.pad_token_id)
    model.train(); model.config.use_cache = False
    comp = out[:, L:]
    return enc, comp


def score(batch, comp, n):
    texts = tok.batch_decode(comp, skip_special_tokens=True)
    jobs = [(batch[i // n]["ref"], extract(t), batch[i // n]["top"]) for i, t in enumerate(texts)]
    res = equiv.check_many(jobs, workers=30)
    return [reward(v["verdict"]) for v in res], [v["verdict"] for v in res]


def val_pass():
    hits = 0
    for i in range(0, len(val), 16):
        b = val[i:i + 16]
        _, comp = generate(b, 1, 0.0)
        texts = tok.batch_decode(comp, skip_special_tokens=True)
        res = equiv.check_many([(r["ref"], extract(t), r["top"]) for r, t in zip(b, texts)], workers=30)
        hits += sum(v["verdict"] == "equivalent" for v in res)
    return hits / len(val)


log = {"args": vars(a), "n_train": len(train), "steps": [], "val": []}
v0 = val_pass(); log["val"].append({"step": 0, "val_equiv": v0}); print(json.dumps({"step": 0, "val_equiv": v0}), flush=True)
t0 = time.time()
for step in range(1, a.steps + 1):
    batch = random.sample(train, a.prompts_per_step)
    enc, comp = generate(batch, a.group, 1.0)
    rew, _ = score(batch, comp, a.group)
    R = torch.tensor(rew).view(len(batch), a.group)
    adv = ((R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-4)).view(-1)
    # Build (prompt + completion) sequences for sequences in groups with signal.
    seqs = []
    for i in range(len(batch) * a.group):
        if abs(adv[i]) < 1e-6:
            continue
        c = comp[i].tolist()
        stop = [k for k, t in enumerate(c) if t in STOP]
        if stop:
            c = c[: stop[0] + 1]  # keep the end-of-turn token, drop the padding after it
        seqs.append((enc[i // a.group], c, float(adv[i])))
    n_tok = sum(len(c) for _, c, _ in seqs)
    if seqs:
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
                h = model.get_decoder()(input_ids=ids, attention_mask=am).last_hidden_state[:, :-1]
            tgt, ww = ids[:, 1:], w[:, 1:]
            m = ww != 0
            hs, ts, ws = h[m], tgt[m], ww[m]
            head = model.get_output_embeddings()
            loss = 0.0
            for q in range(0, len(ts), 1024):  # chunked, checkpointed: full-vocab fp32 logits never materialise
                loss = loss + torch.utils.checkpoint.checkpoint(
                    lambda x, y, z: -(torch.log_softmax(head(x).float(), -1).gather(1, y[:, None]).squeeze(1) * z).sum(),
                    hs[q:q + 1024], ts[q:q + 1024], ws[q:q + 1024], use_reentrant=False)
            loss = loss / n_tok
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
    rec = {"step": step, "mean_reward": float(R.mean()), "equiv_rate": float((R == 1.0).float().mean()),
           "groups_with_signal": int((R.std(1) > 0).sum()), "trained_seqs": len(seqs), "elapsed_min": (time.time() - t0) / 60}
    log["steps"].append(rec); print(json.dumps(rec), flush=True)
    if step % 25 == 0 or step == a.steps:
        v = val_pass(); log["val"].append({"step": step, "val_equiv": v}); print(json.dumps({"step": step, "val_equiv": v}), flush=True)
        json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)

final = os.path.join(a.out, "final")
model.to(torch.bfloat16).save_pretrained(final, safe_serialization=True)
import glob, shutil  # noqa: E402
src = a.model
for f in glob.glob(os.path.join(src, "*")):
    b = os.path.basename(f)
    if b.startswith(("tokenizer", "vocab", "merges", "special_tokens", "chat_template", "generation_config", "config.json")):
        shutil.copy(f, os.path.join(final, b))
json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
print("saved", final)
