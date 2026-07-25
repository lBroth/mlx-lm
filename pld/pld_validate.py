"""THE validation suite for prompt_lookup.py — every gate in one place.

Gates (in dependency order; each prints PASS/FAIL):
  echo        bit-exact tail-independence of the rollback (the decisive bookkeeping gate)
  identity    PLD output == vanilla greedy, token for token (rare near-tie flips allowed
              on scratch — M5 GEMM T>1 vs GEMV T=1 drift, quality-neutral by `quality`)
  baseline    our vanilla loop == mlx-lm stream_generate tok/s (anti-inflation gate)
  bench       tok/s table on the canonical cases (verbatim/edit/scratch, small/big)
  sweep       K x ngram robustness grid (plateau check)
  adversarial long context, repetitive-file stress, boundary cases
  editbench   realistic edit tasks on real repo files, repeats, medians
  quality     HumanEval pass@1 PLD vs vanilla + divergence rate (slow; --limit)
  dist        temperature sampling: first-token distribution PLD vs vanilla

Default runs the fast core (echo, identity, baseline, bench). `--gates all` for everything.
Validated results (80B target + 35B proxy): artifacts/findings/prompt_lookup_plan.md.

  uv run python pld_validate.py --model NexVeridian/Qwen3-Coder-Next-3bit
  uv run python pld_validate.py --model ... --gates all --limit 164
"""
import argparse, json, re, statistics, time
from collections import Counter
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

from prompt_lookup import STASH, _gdu_orig, install_hooks, pld_generate

DEFAULT_MODEL = "NexVeridian/Qwen3-Coder-Next-3bit"
CHAT_KW = {"enable_thinking": False}   # the proxy thinks by default; the target doesn't.
                                       # Measuring accept on <think> output killed this
                                       # lever for a day (see findings). Never again.

SMALL_FILE = '''import os, sys, json
from typing import List

def load_config(path):
    with open(path) as f:
        return json.load(f)

def save_config(path, cfg):
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)

def merge_configs(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = v
    return out

def validate(cfg):
    if "name" not in cfg:
        raise ValueError("missing name")
    if "version" not in cfg:
        raise ValueError("missing version")
    return True

def main():
    cfg = load_config(sys.argv[1])
    validate(cfg)
    print(cfg["name"])
'''

EDIT_FILES = ["gdn_reference.py", "verify_economics.py", "topk_sweep.py",
              "gdn_chunkwise.py", "batch_scaling.py", "benchmark_humaneval.py",
              "prompt_lookup.py"]


def build_cases():
    big = Path("verify_economics.py").read_text()[:4000]
    return {
        "verbatim-small": (f"Reproduce this file EXACTLY, unchanged, in a python code "
                           f"block:\n```python\n{SMALL_FILE}\n```", 500),
        "edit-small": (f"Add a type hint `-> dict` to load_config and merge_configs only. "
                       f"Return the COMPLETE file unchanged except those two lines, in a "
                       f"code block:\n```python\n{SMALL_FILE}\n```", 500),
        "verbatim-big": (f"Reproduce this file EXACTLY, unchanged, in a python code "
                         f"block:\n```python\n{big}\n```", 1600),
        "edit-big": (f"Rename the function `step_cost` to `measure_step_cost` everywhere "
                     f"it appears. Return the COMPLETE file unchanged except for that "
                     f"rename, in a code block:\n```python\n{big}\n```", 1600),
        "scratch": ("Write a Python script that parses an nginx access log and reports "
                    "the top 10 IPs by request count.", 500),
    }


def chat_ids(tok, text):
    try:
        return list(tok.apply_chat_template([{"role": "user", "content": text}],
                                            add_generation_prompt=True, **CHAT_KW))
    except TypeError:
        return list(tok.apply_chat_template([{"role": "user", "content": text}],
                                            add_generation_prompt=True))


# ---------------------------------------------------------------- gates
def gate_echo(model, tok, prompts, args):
    """Bit-exact tail-independence: two verify chunks, same m-prefix, different tails —
    rollback-to-m must leave IDENTICAL caches and next-token logits (max diff 0.0).
    Scope note: this proves the rollback cannot LEAK THE TAIL (any off-by-one in
    trim/replay/conv-slice would). A prefix-dependent bug shared by both runs would
    pass here — that class is covered end-to-end by gate_identity/longgen, which
    compare against never-speculated generations."""
    ids = prompts["edit-big"][0]
    P = ids
    T = 16
    xs, zs, probe = P[40:40 + T], P[100:100 + T], P[7]

    def run(chunk, m):
        cache = model.make_cache()
        model(mx.array(P, mx.uint32)[None], cache=cache)
        mx.eval([c.state for c in cache])
        gdn = [(cache[i], model.layers[i].linear_attn) for i, l in enumerate(model.layers)
               if getattr(l, "is_linear", False)]
        attn = [cache[i] for i, l in enumerate(model.layers)
                if not getattr(l, "is_linear", False)]
        snaps = [(c[0], c[1]) for (c, _) in gdn]
        STASH.clear(); STASH.enabled = True
        model(mx.array(chunk, mx.uint32)[None], cache=cache)
        STASH.enabled = False
        for c in attn:
            c.trim(len(chunk) - m)
        for (c, la), (c0, S0), (q, k, v, a, b), ci in zip(gdn, snaps, STASH.qkvab, STASH.conv):
            nk = la.conv_kernel_size - 1
            _, S_m = _gdu_orig(q[:, :m], k[:, :m], v[:, :m], a[:, :m], b[:, :m],
                               la.A_log, la.dt_bias, S0, None, True)
            c[1] = S_m
            c[0] = mx.contiguous(ci[:, m:m + nk, :])
        STASH.clear()
        logits = model(mx.array([probe], mx.uint32)[None], cache=cache)
        mx.eval(logits, [c.state for c in cache])
        return cache, logits

    ok = True
    for m in (1, 5, 13, 15):
        cA, lA = run(xs, m)
        cB, lB = run(xs[:m] + zs[:T - m], m)
        worst = 0.0
        for pc, fc in zip(cA, cB):
            if hasattr(pc, "offset"):
                worst = max(worst,
                            float(mx.abs(pc.keys[..., :pc.offset, :].astype(mx.float32)
                                         - fc.keys[..., :fc.offset, :].astype(mx.float32)).max()),
                            float(mx.abs(pc.values[..., :pc.offset, :].astype(mx.float32)
                                         - fc.values[..., :fc.offset, :].astype(mx.float32)).max()))
            else:
                worst = max(worst,
                            float(mx.abs(pc[0].astype(mx.float32) - fc[0].astype(mx.float32)).max()),
                            float(mx.abs(pc[1] - fc[1]).max()))
        dlog = float(mx.abs(lA - lB).max())
        this = worst == 0.0 and dlog == 0.0
        ok = ok and this
        print(f"  m={m:>2}: max|Δstate|={worst:.1e} max|Δlogits|={dlog:.1e} "
              f"{'bit-exact' if this else 'LEAK'}")
        mx.clear_cache()
    return ok, {}


def gate_identity(model, tok, prompts, args):
    """PLD == vanilla token-for-token. A divergence is allowed ONLY on scratch and
    ONLY if it is a verified near-tie: the teacher-forced top1-top2 logit gap at the
    divergence point must lie within the MEASURED cross-shape numeric envelope for
    this hardware — batch_correctness.py measured max 0.64 accumulated logit drift
    between the GEMV (T=1) and GEMM (T>1) paths over 40 layers — plus margin: 0.8."""
    ok = True
    det = {}
    for name, (ids, n) in prompts.items():
        v, _ = pld_generate(model, tok, ids, n, 0)
        p, st = pld_generate(model, tok, ids, n, args.K, args.ng_max, args.ng_min)
        same = v == p
        gap = None
        if not same and name == "scratch":
            i = next(j for j, (a, b) in enumerate(zip(v, p)) if a != b)
            ctx = mx.array(list(ids) + v[:i], mx.uint32)[None]
            logits = model(ctx)[0, -1].astype(mx.float32)
            top2 = mx.argpartition(logits, kth=-2)[-2:].tolist()
            lv = sorted([float(logits[t]) for t in top2], reverse=True)
            gap = lv[0] - lv[1]
            mx.clear_cache()
        this = same or (name == "scratch" and gap is not None and gap < 0.8)
        ok = ok and this
        det[name] = dict(identical=same,
                         gap=None if gap is None else round(gap, 3))
        print(f"  {name}: identical={same} rollbacks={st['rollbacks']}"
              + ("" if same else
                 f" gap@div={gap:.3f} ({'near-tie ok' if this else 'FAIL'})"
                 if gap is not None else " FAIL"))
        mx.clear_cache()
    return ok, det


def gate_baseline(model, tok, prompts, args):
    """Vanilla loop within 5% of stream_generate — otherwise every ratio is inflated."""
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler
    sampler = make_sampler(temp=0.0)
    ok = True
    det = {}
    for name in ("edit-big", "scratch"):
        ids, n = prompts[name]
        last = None
        for r in stream_generate(model, tok, prompt=mx.array(ids, mx.uint32),
                                 max_tokens=n, sampler=sampler):
            last = r
        _, st = pld_generate(model, tok, ids, n, 0)
        ratio = st["tok_s"] / last.generation_tps
        det[name] = dict(stream=round(last.generation_tps, 1), vanilla=round(st["tok_s"], 1))
        this = ratio > 0.95
        ok = ok and this
        print(f"  {name}: stream_generate {last.generation_tps:.1f} vs vanilla "
              f"{st['tok_s']:.1f} tok/s ({ratio:.3f}) {'ok' if this else 'FAIL'}")
        mx.clear_cache()
    return ok, det


def gate_bench(model, tok, prompts, args):
    """Headline tok/s table. PASS = edit/verbatim >= 2x and scratch >= 0.95x."""
    ok = True
    det = {}
    for name, (ids, n) in prompts.items():
        _, sv = pld_generate(model, tok, ids, n, 0)
        mx.clear_cache()
        _, sp = pld_generate(model, tok, ids, n, args.K, args.ng_max, args.ng_min)
        mx.clear_cache()
        x = sp["tok_s"] / sv["tok_s"]
        accp = 100 * sp["accepted"] / max(sp["drafted"], 1)
        det[name] = dict(vanilla=round(sv["tok_s"], 1), pld=round(sp["tok_s"], 1),
                         x=round(x, 2), accept=round(accp, 1))
        floor = 0.95 if name == "scratch" else 2.0
        this = x >= floor
        ok = ok and this
        print(f"  {name:>16}: {sv['tok_s']:>6.1f} -> {sp['tok_s']:>6.1f} tok/s "
              f"({x:.2f}x, accept {accp:.1f}%) {'ok' if this else 'FAIL'}")
    return ok, det


def gate_sweep(model, tok, prompts, args):
    """K x ngram grid on edit-big + scratch. PASS = all edit cells >= 2x, scratch >= 0.85x."""
    CONFIGS = [(8, 10, 6), (16, 10, 6), (24, 10, 6), (16, 8, 8)]
    ok = True
    det = []
    for name in ("edit-big", "scratch"):
        ids, n = prompts[name]
        _, sv = pld_generate(model, tok, ids, n, 0)
        mx.clear_cache()
        for (k, gmax, gmin) in CONFIGS:
            _, st = pld_generate(model, tok, ids, n, k, gmax, gmin)
            x = st["tok_s"] / sv["tok_s"]
            det.append(dict(case=name, K=k, ng=f"{gmax}..{gmin}", x=round(x, 2)))
            floor = 0.85 if name == "scratch" else 2.0
            this = x >= floor
            ok = ok and this
            print(f"  {name} K{k} ng{gmax}..{gmin}: {x:.2f}x {'ok' if this else 'FAIL'}")
            mx.clear_cache()
    return ok, det


def gate_adversarial(model, tok, prompts, args):
    """Long context, repetitive-file stress, boundaries."""
    ok = True
    det = {}
    blob = "\n\n# ---- next ----\n\n".join(Path(f).read_text() for f in EDIT_FILES)
    text = blob
    ids = chat_ids(tok, f"Add a one-line module docstring at the very top. Return the "
                        f"COMPLETE first file only, otherwise unchanged, in a python "
                        f"code block:\n```python\n{text}\n```")
    while len(ids) > 16000:
        text = text[: int(len(text) * 0.93)]
        ids = chat_ids(tok, f"Add a one-line module docstring at the very top. Return the "
                            f"COMPLETE first file only, otherwise unchanged, in a python "
                            f"code block:\n```python\n{text}\n```")
    v, sv = pld_generate(model, tok, ids, 700, 0)
    mx.clear_cache()
    p, sp = pld_generate(model, tok, ids, 700, args.K)
    mx.clear_cache()
    x = sp["tok_s"] / sv["tok_s"]
    this = (v == p) and x >= 1.5
    ok = ok and this
    det["long-16k"] = dict(prompt=len(ids), x=round(x, 2), identical=v == p)
    print(f"  long-16k ({len(ids)} tok): {x:.2f}x identical={v == p} {'ok' if this else 'FAIL'}")

    rep = "\n".join(f"def process_item_{i:02d}(data):\n    result = validate(data)\n"
                    f"    if result is None:\n        return None\n"
                    f"    return transform(result, mode={i})\n" for i in range(60))
    ids = chat_ids(tok, f"Rename ONLY the function `process_item_31` to "
                        f"`process_item_31_renamed` (its definition line only). Return "
                        f"the COMPLETE file otherwise unchanged, in a python code "
                        f"block:\n```python\n{rep}\n```")
    v, sv = pld_generate(model, tok, ids, len(ids) + 200, 0)
    mx.clear_cache()
    p, sp = pld_generate(model, tok, ids, len(ids) + 200, args.K)
    mx.clear_cache()
    x = sp["tok_s"] / sv["tok_s"]
    this = (v == p) and x >= 1.0
    ok = ok and this
    det["repetitive"] = dict(x=round(x, 2), rollbacks=sp["rollbacks"], identical=v == p)
    print(f"  repetitive-60fn: {x:.2f}x rollbacks={sp['rollbacks']} identical={v == p} "
          f"{'ok' if this else 'FAIL'}")

    tiny = chat_ids(tok, "Hi")
    for nm, ids_b, mt, k in (("tiny", tiny, 40, 16), ("mt1", tiny, 1, 16)):
        try:
            v, _ = pld_generate(model, tok, ids_b, mt, 0)
            p, _ = pld_generate(model, tok, ids_b, mt, k)
            this = v == p
        except Exception as e:
            this = False
            print(f"  boundary {nm}: EXCEPTION {e!r}")
        ok = ok and this
        det[f"boundary-{nm}"] = this
        print(f"  boundary {nm}: {'ok' if this else 'FAIL'}")
        mx.clear_cache()
    return ok, det


def gate_editbench(model, tok, prompts, args):
    """Real-file edit tasks, medians of repeats. PASS = median speedup >= 2.3x."""
    combos = []
    for f in EDIT_FILES:
        src = Path(f).read_text()[:26000]
        defs = re.findall(r"^def (\w+)", src, re.M)
        if not defs:
            continue
        sym = max(defs, key=lambda d: len(re.findall(rf"\b{d}\b", src)))
        text = (f"Rename the function `{sym}` to `{sym}_v2` everywhere it appears. "
                f"Return the COMPLETE file unchanged except for that rename, in a "
                f"python code block:\n```python\n{src}\n```")
        ids = chat_ids(tok, text)
        mt = min(len(ids) + 150, 2400)
        med = {}
        for eng, k in (("vanilla", 0), ("pld", args.K)):
            runs = []
            for _ in range(args.repeats):
                _, st = pld_generate(model, tok, ids, mt, k, args.ng_max, args.ng_min)
                runs.append(st["tok_s"])
                mx.clear_cache()
            med[eng] = statistics.median(runs)
        x = med["pld"] / med["vanilla"]
        combos.append(dict(file=f, prompt=len(ids), x=round(x, 2)))
        print(f"  {f:>26} ({len(ids)} tok): {x:.2f}x")
    xs = sorted(c["x"] for c in combos)
    med = xs[len(xs) // 2]
    ok = med >= 2.3
    print(f"  median {med:.2f}x (min {xs[0]:.2f}, max {xs[-1]:.2f}) {'ok' if ok else 'FAIL'}")
    return ok, combos


def gate_quality(model, tok, prompts, args):
    """HumanEval/MBPP pass@1 comparison, gated on PER-PROBLEM flips, not just the
    aggregate (equal totals can hide offsetting regressions). PASS = flips in each
    direction <= max(2, 2.4% of n) — the measured per-problem near-tie noise floor —
    and the aggregate delta <= max(2, 1% of n)."""
    from benchmark_humaneval import (_build_chat, check_correctness, extract_code,
                                     load_problems, make_program)
    probs = load_problems(args.dataset, args.limit)
    n_pass = {"vanilla": 0, "pld": 0}
    div = 0
    flips = {"v_only": 0, "p_only": 0}   # per-problem pass/fail disagreements
    for i, prob in enumerate(probs):
        ids = tok.encode(_build_chat(tok, prob))
        outs, passed = {}, {}
        for eng, k in (("vanilla", 0), ("pld", args.K)):
            out, _ = pld_generate(model, tok, ids, 512, k, args.ng_max, args.ng_min)
            program = make_program(prob, extract_code(tok.decode(out)), args.dataset)
            okp, _ = check_correctness(program, 20.0)
            n_pass[eng] += okp
            outs[eng], passed[eng] = out, okp
            mx.clear_cache()
        div += outs["vanilla"] != outs["pld"]
        if passed["vanilla"] and not passed["pld"]:
            flips["v_only"] += 1
        elif passed["pld"] and not passed["vanilla"]:
            flips["p_only"] += 1
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(probs)}] v={n_pass['vanilla']/(i+1):.3f} "
                  f"p={n_pass['pld']/(i+1):.3f} div={div/(i+1):.3f} "
                  f"flips {flips['v_only']}/{flips['p_only']}", flush=True)
    n = len(probs)
    flip_cap = max(2, int(0.024 * n))
    ok = (max(flips.values()) <= flip_cap
          and abs(n_pass["vanilla"] - n_pass["pld"]) <= max(2, int(0.01 * n)))
    print(f"  pass@1 vanilla={n_pass['vanilla']/n:.3f} pld={n_pass['pld']/n:.3f} "
          f"divergence={div/n:.3f} flips v-only={flips['v_only']} "
          f"p-only={flips['p_only']} (cap {flip_cap}) {'ok' if ok else 'FAIL'}")
    return ok, dict(n=n, **n_pass, diverged=div, **flips)


def gate_needle(model, tok, prompts, args):
    """Anti-context-rot: multi-needle retrieval at 16K/32K (8 codes spread through
    the context; the recurrent state must carry all of them). PASS requires (a)
    vanilla itself retrieves >= 6/8 (else the setup is broken and the comparison
    meaningless) and (b) PLD within one needle of vanilla (a single near-tie flip
    may change the answer's phrasing). Reuses benchmark_needle's haystack builder."""
    from benchmark_needle import CODES, VAULTS, build_corpus_filler, build_haystack
    filler = build_corpus_filler(tok)
    k = 8
    ask = ", ".join(VAULTS[i] for i in reversed(range(k)))
    question = (f"List the access code for each of these vaults: {ask}. "
                f"For each, write one line 'VAULT: code'.")
    ok = True
    det = {}
    for L in (16384, 32768):
        content = build_haystack(tok, filler, L, k) + "\n\n" + question
        ids = chat_ids(tok, content)
        scores = {}
        for eng, kk in (("vanilla", 0), ("pld", args.K)):
            out, st = pld_generate(model, tok, ids, 250, kk, args.ng_max, args.ng_min)
            text = tok.decode(out)
            scores[eng] = sum(c in text for c in CODES)
            accp = 100 * st["accepted"] / max(st["drafted"], 1)
            print(f"  L={L} ({len(ids)} tok) {eng}: retrieved {scores[eng]}/{k} "
                  f"@ {st['tok_s']:.1f} tok/s"
                  + (f" accept {accp:.0f}% prop_rounds {st['prop_rounds']} "
                     f"plain {st['plain']} susp {st['suspensions']}"
                     if kk else ""), flush=True)
            mx.clear_cache()
        this = scores["vanilla"] >= 6 and scores["pld"] >= scores["vanilla"] - 1
        ok = ok and this
        det[f"L{L}"] = scores
        if not this:
            print(f"  L={L}: FAIL (vanilla {scores['vanilla']}/8, pld {scores['pld']}/8)")
    return ok, det


def gate_longgen(model, tok, prompts, args):
    """Long-generation state-accumulation soak: multi-thousand-token outputs with
    many rollbacks. Deep generations bifurcate under ANY numeric perturbation
    (measured: vanilla@prefill2048 vs vanilla@prefill512 diverge from EACH OTHER
    at ~2.5K tokens on this machine), so strict identity is the wrong criterion.
    PASS = (a) PLD is deterministic (two runs identical), and (b) PLD's first
    divergence from vanilla is no earlier than ~80% of where vanilla diverges
    from itself under a prefill-chunk perturbation (the endemic-noise control)."""
    big = Path("verify_economics.py").read_text()[:3000]
    cases = {
        "triple-reproduce": (f"Reproduce this file EXACTLY, three times in a row, "
                             f"in three separate python code blocks:\n```python\n{big}\n```",
                             3600),
        "big-rename": (f"Rename every function in this file by adding the suffix "
                       f"`_v2` (definitions and call sites). Return the COMPLETE "
                       f"file, in a python code block:\n```python\n"
                       f"{Path('benchmark_humaneval.py').read_text()[:10000]}\n```",
                       3600),
    }
    def firstdiv(a, b):
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return i
        return min(len(a), len(b)) if len(a) != len(b) else None  # None = identical

    ok = True
    det = {}
    for name, (text, n) in cases.items():
        ids = chat_ids(tok, text)
        v, sv = pld_generate(model, tok, ids, n, 0)
        mx.clear_cache()
        vperturb, _ = pld_generate(model, tok, ids, n, 0, prefill_step=512)
        mx.clear_cache()
        pA, sp = pld_generate(model, tok, ids, n, args.K, args.ng_max, args.ng_min)
        mx.clear_cache()
        pB, _ = pld_generate(model, tok, ids, n, args.K, args.ng_max, args.ng_min)
        mx.clear_cache()
        det_pos = firstdiv(v, pA)
        ctrl_pos = firstdiv(v, vperturb)
        deterministic = pA == pB
        # Absolute floor: even with a noisy control, an early divergence (< 100
        # tokens) is not explainable by endemic depth-noise and must fail.
        within = (det_pos is None or
                  (det_pos >= 100 and ctrl_pos is not None
                   and det_pos >= 0.8 * ctrl_pos))
        this = deterministic and within
        ok = ok and this
        det[name] = dict(tokens=len(pA), rollbacks=sp["rollbacks"],
                         x=round(sp["tok_s"] / sv["tok_s"], 2),
                         pld_divergence=det_pos, vanilla_self_divergence=ctrl_pos,
                         pld_deterministic=deterministic)
        print(f"  {name}: {len(pA)} tok, {sp['rollbacks']} rollbacks, "
              f"{det[name]['x']}x, pld-div@{det_pos} vs vanilla-self-div@{ctrl_pos}, "
              f"deterministic={deterministic} {'ok' if this else 'FAIL'}", flush=True)
    return ok, det


def gate_dist(model, tok, prompts, args):
    """Sampling-mechanism distribution check at high temp (reject path dominant):
    head token probabilities of PLD vs vanilla must agree within sampling noise."""
    from mlx_lm.sample_utils import make_sampler
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
             "iota", "kappa"]
    ids = tok.encode(" ".join(words + words + words[:8]))
    smp = make_sampler(temp=2.0)
    N = args.dist_n
    counts = {"vanilla": Counter(), "pld": Counter()}
    for eng, k in (("vanilla", 0), ("pld", 16)):
        for _ in range(N):
            out, _ = pld_generate(model, tok, ids, 1, k, sampler=smp)
            counts[eng][out[0] if out else -1] += 1
        mx.clear_cache()
    v, p = counts["vanilla"], counts["pld"]
    ok = True
    det = {}
    for t, cv in v.most_common(3):
        cp = p.get(t, 0)
        pool = (cv + cp) / (2 * N)
        sd = (pool * (1 - pool) * 2 / N) ** 0.5 or 1e-9
        z = abs(cv - cp) / N / sd
        det[str(t)] = dict(v=cv, p=cp, z=round(z, 2))
        this = z < 3.0
        ok = ok and this
        print(f"  token {t}: vanilla {cv}/{N} pld {cp}/{N} z={z:.2f} "
              f"{'ok' if this else 'FAIL'}")
    return ok, det


GATES = dict(echo=gate_echo, identity=gate_identity, baseline=gate_baseline,
             bench=gate_bench, sweep=gate_sweep, adversarial=gate_adversarial,
             editbench=gate_editbench, quality=gate_quality, needle=gate_needle,
             longgen=gate_longgen, dist=gate_dist)
FAST = ["echo", "identity", "baseline", "bench"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--gates", default=",".join(FAST),
                    help=f"comma list or 'all'; fast default = {','.join(FAST)}")
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--ng-max", type=int, default=10)
    ap.add_argument("--ng-min", type=int, default=6)
    ap.add_argument("--limit", type=int, default=164, help="quality-gate problems")
    ap.add_argument("--dataset", default="humaneval", help="quality gate: humaneval|mbpp")
    ap.add_argument("--repeats", type=int, default=3, help="editbench repeats")
    ap.add_argument("--dist-n", type=int, default=500)
    args = ap.parse_args()

    names = list(GATES) if args.gates == "all" else args.gates.split(",")
    model, tok = load(args.model)
    try:
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    except Exception:
        pass
    install_hooks(model)
    prompts = {n: (chat_ids(tok, t), mt) for n, (t, mt) in build_cases().items()}

    out_path = "results/pld_validation.json"
    # Merge with the existing record: a partial --gates run must never silently
    # destroy the evidence for gates it did not run. Each gate entry carries the
    # run's params and timestamp so staleness is visible.
    try:
        record = json.load(open(out_path))
        if record.get("model") != args.model:
            record = {"model": args.model, "gates": {}}
    except (FileNotFoundError, json.JSONDecodeError):
        record = {"model": args.model, "gates": {}}

    run_meta = dict(K=args.K, ng=[args.ng_max, args.ng_min], limit=args.limit,
                    dataset=args.dataset, repeats=args.repeats,
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"))
    all_ok = True
    for name in names:
        print(f"=== {name}")
        t0 = time.time()
        ok, det = GATES[name](model, tok, prompts, args)
        all_ok = all_ok and ok
        record["gates"][name] = dict(ok=ok, wall_s=round(time.time() - t0, 1),
                                     detail=det, **run_meta)
        print(f"=== {name}: {'PASS' if ok else 'FAIL'} "
              f"({record['gates'][name]['wall_s']}s)\n")
        json.dump(record, open(out_path, "w"), indent=1)   # save incrementally

    print(f"{len(names)}/{len(GATES)} selected gates: "
          f"{'ALL PASS' if all_ok else 'SOME FAILED'} "
          f"(record now holds {len(record['gates'])}/{len(GATES)} gates)")
    print(f"[saved {out_path}]")


if __name__ == "__main__":
    main()
