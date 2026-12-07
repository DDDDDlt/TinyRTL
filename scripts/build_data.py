#!/usr/bin/env python
"""Build TinyRTL training / validation data (CPU only). Re-runnable end to end.

Sources (tinyrtl/data/raw, plus RTLCoder under grader/benchmarks/RTL-Coder):
  VeriThoughts train set   spec + reference RTL; `verified` = Yosys-equivalence check passed
  RTLCoder Resyn27k        instruction + GPT-3.5 code, syntax-checked only (the "unfiltered" arm)
  CodeV-R1 RL set          problem + golden RTL (RL pool)
Every source goes through the same filters, each counted in stats.json:
  1 parse   a top module can be identified and the reference declares it
  2 compile reference compiles standalone under Icarus 12 with -s <top>
  3 length  prompt + answer <= 2048 tokens (Qwen2.5-Coder tokenizer, chat template applied)
  4 dedup   exact duplicate code within a source (comments/whitespace stripped)
  5 decontam >=50% of a VerilogEval-v2 / RTLLM reference's code 10-grams, or of its prompt's word
            10-grams, contained in the record -> dropped (every hit logged in decontam_hits.jsonl)

  jevlite python tinyrtl/scripts/build_data.py
"""
from __future__ import annotations

import collections, glob, hashlib, json, os, random, re, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../.."))
from tinyrtl import prompts  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, ".."))
RAW, OUT = f"{ROOT}/data/raw", f"{ROOT}/data"
R1 = os.environ.get("RTL_SYSTEM_ONE", os.path.join(ROOT, "grader"))
IVERILOG = os.path.expanduser("~/.conda/envs/rtlagent/bin/iverilog")
MAX_TOKENS, NGRAM, CONTAM = 2048, 10, 0.5

# ---------------------------------------------------------------- parsing
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_MODDECL = re.compile(r"^\s*module\s+(\w+)", re.M)


def strip_comments(code: str) -> str:
    return _COMMENT.sub("", code)


def modules(code: str) -> list[str]:
    return _MODDECL.findall(strip_comments(code))


def pick_top(spec: str, code: str) -> str | None:
    mods = modules(code)
    if not mods:
        return None
    m = re.search(r"module\s+(?:named|called)\s+`(\w+)`", spec)
    if m and m.group(1) in mods:
        return m.group(1)
    named = [x for x in mods if re.search(rf"`{x}`|\b{x}\b", spec)]
    if len(named) == 1:
        return named[0]
    body = strip_comments(code)
    uninst = [x for x in mods if not re.search(rf"^\s*{x}\s+(#\s*\(|\w+\s*\()", body, re.M)]
    if len(named) > 1:
        uninst = [x for x in uninst if x in named] or named
    return uninst[-1] if uninst else mods[-1]


def load_verithoughts():
    for i, l in enumerate(open(f"{RAW}/hf_complete_trainset.jsonl")):
        r = json.loads(l)
        yield {"id": f"vt{i}", "source": "vt" if r["verified"] else "vt_unverified",
               "spec": r["question"].strip(), "ref": r["ground_truth"].strip()}


def load_rtlcoder():
    for i, l in enumerate(open(f"{R1}/benchmarks/RTL-Coder/dataset/Resyn27k.json")):
        if l.strip():
            r = json.loads(l)
            yield {"id": f"rc{i}", "source": "rtlcoder", "spec": r["Instruction"].strip(),
                   "ref": r["Response"][0].strip()}


def load_codev_rl():
    import pandas as pd
    for split in ("train", "val"):
        df = pd.read_parquet(f"{RAW}/codev_r1_rl_{split}.parquet")
        for _, r in df.iterrows():
            spec = next(m["content"] for m in r["question"] if m["role"] == "user")
            ref = r["ground_truth"][0]["content"] if len(r["ground_truth"]) else ""
            yield {"id": f"cv{split}{r['problem_id']}", "source": "codev_rl", "spec": spec.strip(),
                   "ref": ref.strip()}


# ---------------------------------------------------------------- filters
def compiles(rec) -> bool:
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "ref.sv")
        open(f, "w").write(rec["ref"])
        try:
            p = subprocess.run([IVERILOG, "-g2012", "-s", rec["top"], "-o", os.devnull, f],
                               capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            return False
        return p.returncode == 0


_TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


def code_grams(code: str) -> set:
    t = _TOK.findall(strip_comments(code))
    return {tuple(t[i:i + NGRAM]) for i in range(len(t) - NGRAM + 1)}


def word_grams(text: str) -> set:
    t = text.lower().split()
    return {tuple(t[i:i + NGRAM]) for i in range(len(t) - NGRAM + 1)}


def norm_code(code: str) -> str:
    return hashlib.sha1(" ".join(strip_comments(code).split()).encode()).hexdigest()


def benchmarks():
    b = {}
    for f in sorted(glob.glob(f"{R1}/benchmarks/verilog-eval/dataset_spec-to-rtl/*_prompt.txt")):
        name = os.path.basename(f)[: -len("_prompt.txt")]
        b[f"verilogeval:{name}"] = (open(f).read(), open(f.replace("_prompt.txt", "_ref.sv")).read())
    for f in glob.glob(f"{R1}/benchmarks/RTLLM/**/design_description.txt", recursive=True):
        d = os.path.dirname(f)
        v = glob.glob(f"{d}/verified_*.v")
        b[f"rtllm:{os.path.basename(d)}"] = (open(f).read(), open(v[0]).read() if v else "")
    return b


def main():
    random.seed(0)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-0.5B-Instruct")
    stats = collections.defaultdict(lambda: collections.Counter())

    recs = []
    for gen in (load_verithoughts(), load_rtlcoder(), load_codev_rl()):
        for r in gen:
            stats[r["source"]]["0_raw"] += 1
            r["top"] = pick_top(r["spec"], r["ref"]) if r["ref"] else None
            if r["top"]:
                stats[r["source"]]["1_parsed"] += 1
                recs.append(r)
    print("parsed", len(recs), flush=True)

    with ProcessPoolExecutor(32) as ex:
        ok = list(ex.map(compiles, recs, chunksize=64))
    recs = [r for r, k in zip(recs, ok) if k]
    for r in recs:
        stats[r["source"]]["2_compiles"] += 1
    print("compiles", len(recs), flush=True)

    keep = []
    for r in recs:
        text = tok.apply_chat_template(prompts.messages(r["spec"], r["top"]) +
                                       [{"role": "assistant", "content": prompts.answer(r["ref"])}], tokenize=False)
        r["n_tokens"] = len(tok(text)["input_ids"])
        if r["n_tokens"] <= MAX_TOKENS:
            stats[r["source"]]["3_length"] += 1
            keep.append(r)
    recs = keep

    # Dedup WITHIN each source only: the arms are trained separately, and 9K RTLCoder solutions reappear
    # verbatim in VeriThoughts (which rewrote and verified their specs), so cross-source dedup would gut RTLCoder.
    seen, keep = set(), []
    for r in recs:
        h = (r["source"], norm_code(r["ref"]))
        if h not in seen:
            seen.add(h); keep.append(r); stats[r["source"]]["4_dedup"] += 1
    recs = keep

    bench = benchmarks()
    bcode = {k: code_grams(c) for k, (p, c) in bench.items()}
    bword = {k: word_grams(p) for k, (p, c) in bench.items()}
    idx_c, idx_w = collections.defaultdict(list), collections.defaultdict(list)
    for k, g in bcode.items():
        if len(g) >= 5:
            for x in g:
                idx_c[x].append(k)
    for k, g in bword.items():
        if len(g) >= 5:
            for x in g:
                idx_w[x].append(k)
    hits, keep = [], []
    for r in recs:
        cc, cw = collections.Counter(), collections.Counter()
        for x in code_grams(r["ref"]):
            for k in idx_c.get(x, ()):
                cc[k] += 1
        for x in word_grams(r["spec"]):
            for k in idx_w.get(x, ()):
                cw[k] += 1
        bad = [(k, "code", n / len(bcode[k])) for k, n in cc.items() if n / len(bcode[k]) >= CONTAM] + \
              [(k, "spec", n / len(bword[k])) for k, n in cw.items() if n / len(bword[k]) >= CONTAM]
        if bad:
            hits.append({"id": r["id"], "source": r["source"], "top": r["top"],
                         "matches": [{"task": k, "on": on, "containment": round(c, 3)} for k, on, c in bad]})
        else:
            keep.append(r); stats[r["source"]]["5_decontam"] += 1
    recs = keep
    print("decontam dropped", len(hits), flush=True)

    by = collections.defaultdict(list)
    for r in recs:
        by[r["source"]].append({k: r[k] for k in ("id", "source", "spec", "ref", "top", "n_tokens")})
    vt = by["vt"][:]
    random.shuffle(vt)
    vt_val, vt_train = vt[:300], vt[300:]
    rc = by["rtlcoder"][:]
    random.shuffle(rc)
    files = {"vt_train": vt_train, "vt_val": vt_val, "vt_unverified": by["vt_unverified"],
             "rtlcoder": rc, "rtlcoder_matched": rc[: len(vt_train)], "codev_rl": by["codev_rl"]}
    for name, rows in files.items():
        with open(f"{OUT}/{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    with open(f"{OUT}/decontam_hits.jsonl", "w") as f:
        for h in hits:
            f.write(json.dumps(h) + "\n")
    summary = {"filters": {s: dict(sorted(c.items())) for s, c in stats.items()},
               "files": {k: len(v) for k, v in files.items()},
               "decontam_hits_by_source": dict(collections.Counter(h["source"] for h in hits)),
               "benchmark_tasks_hit": len({m["task"] for h in hits for m in h["matches"]}),
               "tokens_median": {k: sorted(r["n_tokens"] for r in v)[len(v) // 2] for k, v in files.items() if v}}
    json.dump(summary, open(f"{OUT}/stats.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
