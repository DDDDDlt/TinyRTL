#!/usr/bin/env python
"""Supervised fine-tuning for spec -> RTL (jevlite env: transformers 5.x, single GPU).

Each record {spec, ref, top} becomes the exact eval prompt (prompts.messages(spec, top), chat template,
non-thinking for Qwen3) followed by prompts.answer(ref) + end-of-turn. Loss is on the answer tokens only.
fp32 master weights with bf16 autocast; AdamW (or 8-bit AdamW for >1B); cosine schedule, 3% warmup;
length-sorted buckets with a token budget per micro-batch; gradient checkpointing.

  jevlite python tinyrtl/scripts/train_sft.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct \
      --train tinyrtl/data/vt_train.jsonl --val tinyrtl/data/vt_val.jsonl --out tinyrtl/runs/vt_c05
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import prompts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--train", required=True)
ap.add_argument("--val", default=None)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--effective-batch", type=int, default=32, help="sequences per optimizer step")
ap.add_argument("--micro-tokens", type=int, default=8192, help="padded tokens per micro-batch")
ap.add_argument("--max-len", type=int, default=2048)
ap.add_argument("--optim", choices=["adamw", "adamw_8bit"], default="adamw")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
random.seed(a.seed); torch.manual_seed(a.seed)
os.makedirs(a.out, exist_ok=True)

tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token


def encode(r):
    # Records with `bad` + `errors` are compile-repair examples (see build_repair_data.py).
    msgs = (prompts.repair_messages(r["spec"], r["bad"], r["errors"], r["top"]) if r.get("bad") is not None
            else prompts.messages(r["spec"], r["top"]))
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": prompts.answer(r["ref"])}],
                                   tokenize=False, enable_thinking=False)
    # The chat template may re-render the assistant turn (e.g. inject an empty think block); train on
    # exactly what generation must produce after the generation prompt.
    assert full.startswith(p), "chat template does not extend the generation prompt"
    pi = tok(p, add_special_tokens=False)["input_ids"]
    fi = tok(full.rstrip("\n"), add_special_tokens=False)["input_ids"]
    return {"ids": fi[: a.max_len], "n_prompt": len(pi)}


def load(path, limit=0):
    rows = [json.loads(l) for l in open(path)]
    if limit:
        rows = rows[:limit]
    return [e for e in map(encode, rows) if e["n_prompt"] < len(e["ids"])]


train = load(a.train, a.limit)
val = load(a.val)[:300] if a.val else []


def batches(data, shuffle):
    idx = sorted(range(len(data)), key=lambda i: len(data[i]["ids"]))
    out, cur = [], []
    for i in idx:
        L = max([len(data[j]["ids"]) for j in cur] + [len(data[i]["ids"])])
        if cur and L * (len(cur) + 1) > a.micro_tokens:
            out.append(cur); cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    if shuffle:
        random.shuffle(out)
    return out


def answer_loss(ids, am, lab):
    """Cross-entropy over answer tokens only, projecting just those hidden states through the LM head:
    full-vocab logits for a 16K-token micro-batch would need ~10 GB."""
    h = model.get_decoder()(input_ids=ids, attention_mask=am).last_hidden_state[:, :-1]
    tgt = lab[:, 1:]
    m = tgt != -100
    hs, ts = h[m], tgt[m]
    head = model.get_output_embeddings()
    tot = 0.0
    for i in range(0, len(ts), 2048):  # chunked so fp32 logits never exceed 2048 x vocab
        tot = tot + torch.utils.checkpoint.checkpoint(
            lambda x, y: torch.nn.functional.cross_entropy(head(x).float(), y, reduction="sum"),
            hs[i:i + 2048], ts[i:i + 2048], use_reentrant=False)
    return tot / len(ts), int(len(ts))


def collate(data, b):
    L = max(len(data[i]["ids"]) for i in b)
    ids = torch.full((len(b), L), tok.pad_token_id); lab = torch.full((len(b), L), -100); am = torch.zeros((len(b), L), dtype=torch.long)
    for k, i in enumerate(b):
        x = data[i]["ids"]; n = len(x)
        ids[k, :n] = torch.tensor(x); am[k, :n] = 1
        lab[k, data[i]["n_prompt"]:n] = torch.tensor(x[data[i]["n_prompt"]:])
    return ids.cuda(), am.cuda(), lab.cuda()


model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).cuda()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = False
if a.optim == "adamw_8bit":
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(model.parameters(), lr=a.lr, weight_decay=0.0)
else:
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, fused=True)

n_seq_total = int(len(train) * a.epochs)
total_steps = a.max_steps or max(1, n_seq_total // a.effective_batch)
warm = max(1, int(0.03 * total_steps))
lr_at = lambda s: a.lr * (s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))


@torch.no_grad()
def val_loss():
    if not val:
        return None
    model.eval(); tot = n = 0
    for b in batches(val, False):
        ids, am, lab = collate(val, b)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, k = answer_loss(ids, am, lab)
        tot += loss.item() * k; n += k
    model.train(); return tot / n


log = {"args": vars(a), "n_train": len(train), "n_val": len(val), "total_steps": total_steps, "steps": []}
print(f"train {len(train)} seqs, {total_steps} steps", flush=True)
model.train(); step = 0; seqs = toks = 0; t0 = time.time(); acc_loss = acc_tok = 0
done = False
while not done:
    for b in batches(train, True):
        ids, am, lab = collate(train, b)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, k = answer_loss(ids, am, lab)
        (loss * k / 4096).backward()  # token-weighted; rescaled at step time
        acc_loss += loss.item() * k; acc_tok += k; seqs += len(b); toks += int(am.sum())
        if seqs >= a.effective_batch * (step + 1):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(4096 / acc_tok)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); step += 1
            rec = {"step": step, "loss": acc_loss / acc_tok, "lr": lr_at(step - 1), "tok_per_s": toks / (time.time() - t0)}
            acc_loss = acc_tok = 0
            if step % 50 == 0 or step == total_steps:
                rec["val_loss"] = val_loss()
                rec["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
                print(json.dumps(rec), flush=True)
            log["steps"].append(rec)
            if step >= total_steps:
                done = True; break

log.update(wall_s=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2**30, final_val_loss=val_loss())
final = os.path.join(a.out, "final")
model.config.use_cache = True
model.to(torch.bfloat16).save_pretrained(final, safe_serialization=True)
# Tokenizer: copy the base model's original files; transformers 5.x re-serialises tokenizer_config.json
# in a form transformers 4.51 (vLLM 0.8.5) cannot parse.
import glob, shutil
from huggingface_hub import snapshot_download
base = a.model if os.path.isdir(a.model) else snapshot_download(a.model, allow_patterns=["*.json", "*.txt", "*.jinja", "merges*", "vocab*"])  # noqa: E501
for f in glob.glob(os.path.join(base, "*")):
    b = os.path.basename(f)
    if b.startswith(("tokenizer", "vocab", "merges", "special_tokens", "chat_template", "generation_config")):
        shutil.copy(f, os.path.join(final, b))
# config.json: use the BASE model's file. transformers 5.x writes `rope_parameters` instead of `rope_theta`;
# vLLM 0.8.5 (transformers 4.51) then silently falls back to rope_theta=10000 and generation degrades
# (e.g. "[31:0]]"). The architecture is unchanged by fine-tuning, so the base config is exact.
cfg = json.load(open(os.path.join(base, "config.json")))
cfg["torch_dtype"] = "bfloat16"
json.dump(cfg, open(os.path.join(final, "config.json"), "w"), indent=1)
json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
print(json.dumps({k: log[k] for k in ("n_train", "total_steps", "wall_s", "peak_gib", "final_val_loss")}))
