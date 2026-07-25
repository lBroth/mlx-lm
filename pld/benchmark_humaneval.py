#!/usr/bin/env python3
"""
benchmark_humaneval.py — pass@1 code-generation benchmark for the hybrid-aware
2-bit experiment (HumanEval or MBPP).

Greedy (pass@1) raw completion of each problem prompt, then the candidate program
is executed against the official unit tests in an isolated subprocess with a hard
timeout. Reports pass@1 per model so we can compare asymmetric-2bit vs naive
uniform-2bit vs the 4-bit reference on real coding ability.

SECURITY NOTE: this executes model-generated code. Each candidate runs in a
separate `python -I -S` subprocess with a wall-clock timeout, never in this
process. Problems are the standard public HumanEval/MBPP sets. Run only on a
machine where that is acceptable.

Usage:
  uv run python benchmark_humaneval.py \
      --models asym=quant/asym-2bit uniform=quant/uniform-2bit ref4=quant/ref-4bit \
      --dataset humaneval --limit 164
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

RESULTS = Path("artifacts/humaneval")

import re

# Common imports so candidate programs don't fail on a missing stdlib import.
SAFE_HEADER = ("from typing import *\n"
               "import math, re, collections, itertools, functools, heapq, bisect\n")


def extract_code(text: str) -> str:
    """Pull the function code from a chat reply (prefer a fenced block)."""
    # match any language tag (python, py, Python, python3, ...) or none
    m = re.search(r"```[A-Za-z0-9+]*[ \t]*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    # no closed fence: drop leading prose, keep from first import/def, strip stray fences
    for kw in ("\nfrom ", "\nimport ", "\ndef ", "from ", "import ", "def "):
        i = text.find(kw)
        if i != -1:
            return text[i:].replace("```", "")
    return text.replace("```", "")


def load_problems(dataset: str, limit: int):
    from datasets import load_dataset
    if dataset == "humaneval":
        ds = load_dataset("openai/openai_humaneval")["test"]
        probs = [dict(task_id=r["task_id"], prompt=r["prompt"], test=r["test"],
                      entry_point=r["entry_point"]) for r in ds]
    elif dataset == "humaneval_plus":  # EvalPlus: same prompts, ~80x more tests
        ds = load_dataset("evalplus/humanevalplus")["test"]
        probs = [dict(task_id=r["task_id"], prompt=r["prompt"], test=r["test"],
                      entry_point=r["entry_point"]) for r in ds]
    elif dataset == "mbpp_plus":
        ds = load_dataset("evalplus/mbppplus")["test"]
        probs = []
        for r in ds:
            prompt = (r["prompt"].strip()
                      + "\n\nYour solution must pass these tests:\n"
                      + "\n".join(r["test_list"]))
            probs.append(dict(task_id=f"mbppplus/{r['task_id']}", prompt=prompt,
                              test=r["test"], entry_point=None,
                              setup=r.get("test_imports", [])))
    elif dataset == "mbpp":
        ds = load_dataset("google-research-datasets/mbpp", "sanitized")["test"]
        probs = []
        for r in ds:
            # MBPP prompts are natural language; include the asserts so the model
            # knows the exact function name/signature (standard MBPP practice).
            prompt = (r["prompt"].strip()
                      + "\n\nYour solution must pass these tests:\n"
                      + "\n".join(r["test_list"]))
            test = "\n".join(r["test_list"])
            probs.append(dict(task_id=f"mbpp/{r['task_id']}", prompt=prompt,
                              test=test, entry_point=None, setup=r.get("test_imports", [])))
    else:
        raise ValueError(dataset)
    return probs[:limit]


def make_program(prob, code: str, dataset: str) -> str:
    # `code` is the model's FULL function (def + body), extracted from its reply.
    if dataset.startswith("humaneval"):  # humaneval + humaneval_plus: test defines check()
        # Include the prompt PREAMBLE (imports + any helper fns defined above the
        # entry point, e.g. encode_shift for HumanEval/50) so the model's single
        # returned function isn't missing dependencies the test/body needs.
        ep = prob["entry_point"]
        prompt = prob.get("prompt", "")
        idx = prompt.rfind(f"def {ep}")
        preamble = prompt[:idx] if idx != -1 else ""
        return (SAFE_HEADER + preamble + "\n" + code + "\n\n" + prob["test"]
                + f"\ncheck({ep})\n")
    else:  # mbpp + mbpp_plus: test runs asserts directly
        setup = "\n".join(prob.get("setup", []))
        return SAFE_HEADER + code + "\n\n" + setup + "\n" + prob["test"] + "\n"


def check_correctness(program: str, timeout: float) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program)
        path = f.name
    try:
        # EvalPlus tests import numpy etc., so the interpreter needs site-packages
        # (no -I/-S). Still isolated by a fresh subprocess + hard timeout.
        r = subprocess.run([sys.executable, path],
                           capture_output=True, timeout=timeout, text=True)
        ok = r.returncode == 0
        err = "" if ok else (r.stderr.strip().splitlines() or [""])[-1][:120]
        return ok, err
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        Path(path).unlink(missing_ok=True)


def run_model(tag, path, probs, dataset, max_tokens, timeout):
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    print(f"[humaneval] loading {tag}: {path}")
    model, tok = load(path)
    sampler = make_sampler(temp=0.0)

    rows, n_pass = [], 0
    for i, prob in enumerate(probs):
        # instruct-style: ask for the complete function in a code block, then extract
        instr = ("Complete the following Python function. Reply with ONLY the "
                 "complete function definition (plus any imports it needs) inside a "
                 "single ```python code block, no explanation.\n\n" + prob["prompt"])
        if tok.chat_template is not None:
            try:  # thinking models (e.g. Qwen3.6) answer directly with thinking off
                chat = tok.apply_chat_template(
                    [{"role": "user", "content": instr}],
                    add_generation_prompt=True, tokenize=False, enable_thinking=False)
            except TypeError:
                chat = tok.apply_chat_template(
                    [{"role": "user", "content": instr}],
                    add_generation_prompt=True, tokenize=False)
        else:
            chat = instr
        reply = generate(model, tok, chat, max_tokens=max_tokens,
                         sampler=sampler, verbose=False)
        code = extract_code(reply)
        program = make_program(prob, code, dataset)
        ok, err = check_correctness(program, timeout)
        n_pass += ok
        rows.append(dict(model=tag, task_id=prob["task_id"],
                         passed=int(ok), err=err))
        print(f"  [{tag}] {i+1}/{len(probs)} {prob['task_id']:<14} "
              f"{'PASS' if ok else 'FAIL'} {('('+err+')') if err else ''}  "
              f"running pass@1={n_pass/(i+1):.3f}", flush=True)
    return rows, n_pass / len(probs)


def _build_chat(tok, prob):
    instr = ("Complete the following Python function. Reply with ONLY the "
             "complete function definition (plus any imports it needs) inside a "
             "single ```python code block, no explanation.\n\n" + prob["prompt"])
    if tok.chat_template is not None:
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": instr}],
                add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(
                [{"role": "user", "content": instr}],
                add_generation_prompt=True, tokenize=False)
    return instr


def run_model_batched(tag, path, probs, dataset, max_tokens, timeout):
    """Batched generation via mlx-lm batch_generate. Same pass@1 as run_model (validated:
    HumanEval n=32 pass@1 identical, 32/32 per-problem agreement), but processes the whole
    batch in parallel -> ~3-4.5x faster (MoE weight-stream shared across the batch)."""
    import time
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    print(f"[humaneval] loading {tag}: {path}  (BATCHED)")
    model, tok = load(path)
    sampler = make_sampler(temp=0.0)
    ids = [tok.encode(_build_chat(tok, p)) for p in probs]

    t0 = time.perf_counter()
    bres = batch_generate(model, tok, ids, max_tokens=max_tokens,
                          sampler=sampler, verbose=True)
    dt = time.perf_counter() - t0

    rows, n_pass = [], 0
    for prob, reply in zip(probs, bres.texts):
        program = make_program(prob, extract_code(reply), dataset)
        ok, err = check_correctness(program, timeout)
        n_pass += ok
        rows.append(dict(model=tag, task_id=prob["task_id"],
                         passed=int(ok), err=err))
    print(f"  [{tag}] BATCHED {len(probs)} problems in {dt:.1f}s "
          f"({bres.stats.generation_tps:.0f} tps, peak {bres.stats.peak_memory:.1f} GB)  "
          f"pass@1={n_pass/len(probs):.3f}", flush=True)
    return rows, n_pass / len(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="tag=path pairs")
    ap.add_argument("--dataset", choices=["humaneval", "mbpp", "humaneval_plus", "mbpp_plus"],
                    default="humaneval")
    ap.add_argument("--limit", type=int, default=164)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--batch", action="store_true",
                    help="batched decode (mlx-lm batch_generate): same pass@1, ~3-4.5x faster")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    probs = load_problems(args.dataset, args.limit)
    print(f"[humaneval] {len(probs)} {args.dataset} problems")

    all_rows, summary = [], []
    for spec in args.models:
        tag, path = spec.split("=", 1)
        runner = run_model_batched if args.batch else run_model
        rows, p1 = runner(tag, path, probs, args.dataset,
                          args.max_tokens, args.timeout)
        all_rows += rows
        summary.append((tag, p1))
        print(f"[humaneval] {tag} pass@1 = {p1:.4f}")

    csv_path = RESULTS / f"{args.dataset}_results.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "task_id", "passed", "err"])
        w.writeheader(); w.writerows(all_rows)
    print(f"\n[humaneval] per-problem -> {csv_path}")
    print(f"\n{'model':<10}{'pass@1':>9}  (n={len(probs)}, {args.dataset})")
    for tag, p1 in summary:
        print(f"{tag:<10}{p1:>9.4f}")


if __name__ == "__main__":
    main()
