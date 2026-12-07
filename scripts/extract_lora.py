#!/usr/bin/env python
"""Turn a fully fine-tuned model into a LoRA adapter on its base, by truncated SVD of the weight delta.

For each linear layer W_ft = W_base + D, keep the top-r singular directions of D: D ~ B @ A with
B = U_r * sqrt(S_r), A = sqrt(S_r) * V_r^T. Only the 7 attention/MLP projections become LoRA weights. Deltas in
norms and embeddings cannot be expressed as LoRA and are dropped; their size is reported so the loss is visible.
Writes a PEFT adapter directory that vLLM can serve with --enable-lora.

  jevlite python tinyrtl/scripts/extract_lora.py --base Qwen/Qwen2.5-Coder-1.5B-Instruct \
      --ft tinyrtl/runs/grpo2_c15/final --rank 128 --out tinyrtl/runs/lora/gen_r128
"""
import argparse, json, os
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--ft", required=True)
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def load(path):
    d = path if os.path.isdir(path) else snapshot_download(path)
    sd = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".safetensors"):
            sd.update(load_file(os.path.join(d, f)))
    return sd


base, ft = load(a.base), load(a.ft)
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
lora, energy, dropped = {}, [], {}
for name, wb in base.items():
    if name not in ft:
        continue
    wf = ft[name]
    d = wf.float().cuda() - wb.float().cuda()
    rel = (d.norm() / wb.float().cuda().norm()).item()
    mod = name.split(".")[-2] if name.endswith(".weight") else None
    if mod in TARGETS and d.dim() == 2:
        U, S, Vh = torch.linalg.svd(d, full_matrices=False)
        r = min(a.rank, S.numel())
        energy.append((S[:r] ** 2).sum().item() / max((S ** 2).sum().item(), 1e-30))
        s = S[:r].sqrt()
        B = (U[:, :r] * s).to(torch.bfloat16).cpu().contiguous()
        A = (s[:, None] * Vh[:r]).to(torch.bfloat16).cpu().contiguous()
        pre = "base_model.model." + name[: -len(".weight")]
        lora[pre + ".lora_A.weight"] = A
        lora[pre + ".lora_B.weight"] = B
    elif rel > 0:
        key = "norm" if "norm" in name else ("embed" if "embed" in name else ("bias" if name.endswith(".bias") else "other"))
        dropped.setdefault(key, []).append(rel)

os.makedirs(a.out, exist_ok=True)
save_file(lora, os.path.join(a.out, "adapter_model.safetensors"))
# lora_alpha = r makes PEFT's scaling alpha/r = 1, so the adapter adds exactly B @ A.
json.dump({"peft_type": "LORA", "base_model_name_or_path": a.base, "r": a.rank, "lora_alpha": a.rank,
           "target_modules": TARGETS, "lora_dropout": 0.0, "bias": "none", "task_type": "CAUSAL_LM",
           "fan_in_fan_out": False, "modules_to_save": None, "use_rslora": False, "init_lora_weights": True},
          open(os.path.join(a.out, "adapter_config.json"), "w"), indent=1)
size = os.path.getsize(os.path.join(a.out, "adapter_model.safetensors"))
summary = {"rank": a.rank, "adapter_MB": round(size / 2**20, 1),
           "svd_energy_kept": {"mean": round(sum(energy) / len(energy), 4), "min": round(min(energy), 4)},
           "dropped_rel_delta_mean": {k: round(sum(v) / len(v), 5) for k, v in dropped.items()},
           "dropped_counts": {k: len(v) for k, v in dropped.items()}}
json.dump(summary, open(os.path.join(a.out, "extract_summary.json"), "w"), indent=1)
print(json.dumps(summary))
