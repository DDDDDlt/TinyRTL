#!/usr/bin/env python
"""Replace a fine-tuned checkpoint's config.json with its base model's (see train_sft.py for why)."""
import json, os, sys
from huggingface_hub import snapshot_download
final = sys.argv[1]
base = json.load(open(os.path.join(os.path.dirname(final), "train_log.json")))["args"]["model"]
cfg = json.load(open(os.path.join(snapshot_download(base, allow_patterns=["config.json"]), "config.json")))
cfg["torch_dtype"] = "bfloat16"
json.dump(cfg, open(os.path.join(final, "config.json"), "w"), indent=1)
print("fixed", final, "from", base)
