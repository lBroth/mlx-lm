"""Prompt-lookup speculative decoding for mlx-lm hybrid-GDN models (qwen3_5_moe / qwen3_next).

Draft-free speculation (n-gram lookup in prompt+generated history, PR #1297 / apoorvumang
style) with a custom verify loop that bypasses the upstream blocker (#980: ArraysCache not
trimmable):

  - snapshot  = per-GDN-layer refs to (conv_state, S) before the verify forward (mx arrays
    are immutable and the layer REPLACES cache entries, so holding refs is a zero-copy
    snapshot)
  - stash     = during the verify forward, hooks capture per layer the exact tensors the
    GDN kernel consumed: post-conv (q,k,v) + gates (a,b) via a gated_delta_update wrapper,
    and conv_input via a per-instance conv1d wrapper
  - rollback  = on partial accept of m of T fed tokens: KVCache.trim(T-m) for attn layers;
    for GDN layers S_m = gated_delta_update(stash[:, :m], ..., S0) (GDN-only replay, exact
    by construction) and conv_state = conv_input[:, m:m+3].

Unlike PR #1297's ArraysCache path (deepcopy snapshot + full-model re-forward of accepted
tokens), rollback here costs only 30-36 tiny GDN kernel launches and no weight streaming.

Sampling: greedy by default; with a stochastic sampler the verify uses SAMPLE-AND-MATCH
(exact for point-mass drafts — output distribution == target autoregressive distribution).

VALIDATED (all gates): pld_validate.py — bit-exact rollback (echo), output identity,
stream_generate-parity baseline, 2.5-3.1x on edit/verbatim workloads on the 80B target,
1.0x scratch floor, HumanEval pass@1 unchanged, temp 0-1.0. Full numbers + history: README.md and results/.

CLI (plain generation):
  uv run python prompt_lookup.py --prompt "..." [--prompt-file f] [--temp 0.7] [--K 16]
"""
import argparse, sys, time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.gated_delta import gated_delta_update as _gdu_orig
import mlx_lm.models.qwen3_5 as _q35
import mlx_lm.models.qwen3_next as _qnext

DEFAULT_MODEL = "NexVeridian/Qwen3-Coder-Next-3bit"


# ---------------------------------------------------------------- hooks
class _Stash:
    def __init__(self):
        self.enabled = False
        self.qkvab = []   # one (q,k,v,a,b) per GDN layer per verify forward, layer order
        self.conv = []    # one conv_input [B, 3+T, conv_dim] per GDN layer, layer order

    def clear(self):
        self.qkvab = []
        self.conv = []


STASH = _Stash()


def _wrap_gdu(orig):
    def wrapper(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, use_kernel=True):
        if STASH.enabled:
            STASH.qkvab.append((q, k, v, a, b))
        return orig(q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel)
    return wrapper


class _ConvStash:
    def __init__(self, inner):
        self.inner = inner

    def __call__(self, x):
        if STASH.enabled:
            STASH.conv.append(x)
        return self.inner(x)


def install_hooks(model):
    for mod in (_q35, _qnext):
        if not getattr(mod.gated_delta_update, "_pld_wrapped", False):
            w = _wrap_gdu(mod.gated_delta_update)
            w._pld_wrapped = True
            mod.gated_delta_update = w
    for layer in model.layers:
        la = getattr(layer, "linear_attn", None)
        if la is not None and not isinstance(la.conv1d, _ConvStash):
            la.conv1d = _ConvStash(la.conv1d)


# ---------------------------------------------------------------- proposer
def propose(history, ng_max, ng_min, K):
    """Longest-ngram-first, most-recent-match prompt lookup over full history.
    Reference implementation (O(L) scan per call) — the generation loop uses the
    indexed variant below, which is O(1) per call. Kept for tests/clarity."""
    L = len(history)
    for ng in range(ng_max, ng_min - 1, -1):
        if L < ng + 1:
            continue
        key = history[-ng:]
        for s in range(L - ng - 1, -1, -1):
            if history[s:s + ng] == key:
                return history[s + ng: s + ng + K]
    return []


class NgramIndex:
    """Incremental ng_min-gram index over the token history: gram -> continuation
    positions. propose() is O(candidates) instead of a full O(L) backward scan —
    the scan is what made the un-indexed proposer CPU-bound at 16-32K contexts
    (~5 x L slice compares per generated token when nothing matches)."""

    def __init__(self, ng_min, ng_max, max_candidates=32):
        self.ng_min = ng_min
        self.ng_max = ng_max
        self.max_candidates = max_candidates
        self.grams = {}
        self.indexed = 0

    def sync(self, history):
        """Index grams ending at positions (self.indexed, len(history)]."""
        for e in range(max(self.indexed + 1, self.ng_min), len(history) + 1):
            self.grams.setdefault(tuple(history[e - self.ng_min:e]), []).append(e)
        self.indexed = len(history)

    def find(self, history):
        """Best match: (continuation_pos, extension) or (None, -1). Extension =
        how many tokens beyond ng_min the match runs backwards (0..ng_max-ng_min)
        — the free confidence signal for adaptive draft-length scheduling."""
        L = len(history)
        if L < self.ng_min + 1:
            return None, -1
        cands = self.grams.get(tuple(history[-self.ng_min:]))
        if not cands:
            return None, -1
        best_pos, best_ext = None, -1
        max_ext = self.ng_max - self.ng_min
        for pos in reversed(cands[-self.max_candidates:]):
            if pos >= L:                       # the trailing gram itself
                continue
            ext = 0                            # longest backward extension wins,
            while (ext < max_ext               # most recent wins ties
                   and pos - self.ng_min - 1 - ext >= 0
                   and history[pos - self.ng_min - 1 - ext]
                   == history[L - self.ng_min - 1 - ext]):
                ext += 1
            if ext > best_ext:
                best_ext, best_pos = ext, pos
                if ext == max_ext:
                    break
        return best_pos, best_ext

    def propose(self, history, K):
        pos, _ = self.find(history)
        return history[pos: pos + K] if pos is not None else []


# ---------------------------------------------------------------- generation
# Adaptive draft length: index = match extension beyond ng_min (0..ng_max-ng_min),
# value = draft length K for that confidence. Calibration: measured verify cost is
# ~1 + 0.16*(T-1) plain-steps and ctx-independent (artifacts/results/cost_curve.json),
# so long blocks pay off only on high-confidence (long-extension) matches; the
# K16->K24 sweep anchor showed +32% tokens/round for +27% cost on strong matches.
K_LADDER = (8, 12, 16, 24, 32)


def pld_generate(model, tok, prompt_ids, max_tokens, K=16, ng_max=10, ng_min=6,
                 prefill_step=2048, return_cache=False, debug_invariant=False,
                 sampler=None, adaptive_k=True, draft_model=None, draft_k=4):
    """K=0 => vanilla loop (the baseline). sampler=None => greedy (argmax).

    With a stochastic sampler the verify uses SAMPLE-AND-MATCH: sample t_i ~ p_i at all
    T positions, accept while t_i == draft_i, emit t_{n+1} as correction. For a
    deterministic (point-mass) draft this equals the optimal rejection rule (accept prob
    p(d), resample-excluding-d on reject) => output distribution is EXACTLY the target's
    autoregressive distribution."""
    if sampler is None:
        sampler = lambda lp: mx.argmax(lp, axis=-1)

    def _sample_rows(logits2d):
        lp = logits2d - mx.logsumexp(logits2d, axis=-1, keepdims=True)
        return sampler(lp)

    cache = model.make_cache()
    layers = model.layers
    gdn = [(cache[i], layers[i].linear_attn) for i, l in enumerate(layers)
           if getattr(l, "is_linear", False)]
    attn_caches = [cache[i] for i, l in enumerate(layers)
                   if not getattr(l, "is_linear", False)]
    eos = set(tok.eos_token_ids) if hasattr(tok, "eos_token_ids") else {tok.eos_token_id}

    history = [int(t) for t in prompt_ids]
    fed = []                     # tokens whose contributions are in the cache
    n_proc = 0
    t_pre = time.perf_counter()
    while len(history) - n_proc > 1:
        n = min(prefill_step, len(history) - n_proc - 1)
        model(mx.array(history[n_proc:n_proc + n], mx.uint32)[None], cache=cache)
        mx.eval([c.state for c in cache])
        mx.clear_cache()
        fed.extend(history[n_proc:n_proc + n])
        n_proc += n
    cur = history[-1]
    t_pre = time.perf_counter() - t_pre

    stats = dict(rounds=0, prop_rounds=0, drafted=0, accepted=0, rollbacks=0, plain=0,
                 suspensions=0, draft_rounds=0, draft_drafted=0, draft_accepted=0)

    # Hybrid fallback drafter (lever 2): a small DENSE model proposes when the
    # n-gram index has no match. Its cache only ever holds committed history:
    # after drafting we trim the K_d generation steps away and the next call
    # catches up over whatever was committed since (cheap at 0.6B scale).
    if draft_model is not None:
        from mlx_lm.models.cache import make_prompt_cache
        draft_cache = make_prompt_cache(draft_model)
    else:
        draft_cache = None
    draft_fed = 0
    d_ema, d_seen, d_suspend = 0.5, 0, 0

    def draft_propose(cur_tok):
        nonlocal draft_fed
        gap = history[draft_fed:len(history) - 1]
        for i in range(0, len(gap), prefill_step):
            draft_model(mx.array(gap[i:i + prefill_step], mx.uint32)[None],
                        cache=draft_cache)
            mx.eval([c.state for c in draft_cache])
        draft_fed = len(history) - 1
        # GDN drafts (qwen3_5/qwen3_next): ArraysCache is only trimmable while
        # speculating (the layer records an exact rollback per forward). No-op
        # for dense drafts (base-class start/stop are do-nothing).
        for c in draft_cache:
            if hasattr(c, "start_speculation"):
                c.start_speculation()
        y = mx.array([cur_tok], mx.uint32)
        outs = []
        for _ in range(draft_k):
            logits = draft_model(y[None], cache=draft_cache)
            y = mx.argmax(logits[:, -1, :], axis=-1)
            mx.async_eval(y)
            outs.append(y)
        drafts = [int(t.item()) for t in outs]
        for c in draft_cache:                    # rewind the K_d generation steps:
            c.trim(draft_k)                      # cache keeps committed history only
        for c in draft_cache:
            if hasattr(c, "stop_speculation"):
                c.stop_speculation()
        return drafts
    out = []
    # Adaptive gate: on pathological contexts (e.g. verbatim-repeated filler) the
    # n-gram proposer fires constantly with wrong continuations and each failed
    # T=K+1 verify costs ~1.6x a plain step. Track an accept-fraction EMA and
    # suspend proposing when it collapses; retry periodically. On real edit
    # workloads (accept ~0.9) this never triggers.
    ema, prop_seen, suspend_until = 0.5, 0, 0
    ema_commit = 8.0   # EMA of tokens committed per verify round: caps adaptive K so
                       # long blocks are only spent where recent rounds actually paid
                       # (DSpark's expected-survival scheduling, calibrated online)
    index = NgramIndex(ng_min, ng_max)
    index.sync(history)
    t0 = time.perf_counter()
    nomatch_streak = 0   # draft hysteresis: engage the draft model only after a few
                         # consecutive no-match rounds (a genuinely novel region);
                         # short gaps inside copy regions stay on cheap plain steps.
    while len(out) < max_tokens:
        index.sync(history)
        drafts, source = [], None
        if K > 0 and len(out) >= suspend_until:
            pos, ext = index.find(history)
            if pos is not None:
                if adaptive_k:
                    k_round = K_LADDER[min(ext, len(K_LADDER) - 1)]
                    k_round = max(8, min(k_round, int(2.0 * ema_commit)))
                else:
                    k_round = K
                drafts = history[pos: pos + k_round]
                source = "ngram"
                nomatch_streak = 0
        if (not drafts and K > 0 and draft_model is not None
                and len(out) >= d_suspend):
            nomatch_streak += 1
            if nomatch_streak >= 3:
                drafts = draft_propose(cur)
                source = "draft" if drafts else None
        if drafts:
            T = 1 + len(drafts)
            snaps = [(c[0], c[1]) for (c, _) in gdn]
            STASH.clear()
            try:
                STASH.enabled = True
                logits = model(mx.array([cur] + drafts, mx.uint32)[None], cache=cache)
            finally:
                # STASH is a process-global singleton: leaving it enabled after an
                # exception would silently stash every future forward of any hooked
                # model in this process.
                STASH.enabled = False
            if len(STASH.qkvab) != len(gdn) or len(STASH.conv) != len(gdn):
                raise RuntimeError(
                    f"Rollback stash mismatch: {len(STASH.qkvab)}/{len(STASH.conv)} "
                    f"records for {len(gdn)} GDN layers — was install_hooks(model) "
                    "called on this model?"
                )
            g = [int(x) for x in _sample_rows(logits[0]).tolist()]  # sync point
            n_acc = 0
            for j, d in enumerate(drafts):
                if d == g[j]:
                    n_acc += 1
                else:
                    break
            emitted = drafts[:n_acc] + [g[n_acc]]
            m = n_acc + 1                      # fed tokens to keep (cur + accepted drafts)
            if debug_invariant:
                stats.setdefault("rounds_log", []).append((len(fed), T, n_acc))
            if n_acc < len(drafts):            # rollback T-m tokens (lazy; fuses into next step)
                for c in attn_caches:
                    c.trim(T - m)
                for (c, la), (c0, S0), (q, k, v, a, b), ci in zip(
                        gdn, snaps, STASH.qkvab, STASH.conv):
                    nk = la.conv_kernel_size - 1
                    _, S_m = _gdu_orig(q[:, :m], k[:, :m], v[:, :m], a[:, :m], b[:, :m],
                                       la.A_log, la.dt_bias, S0, None, True)
                    c[1] = S_m
                    c[0] = mx.contiguous(ci[:, m:m + nk, :])
                stats["rollbacks"] += 1
            STASH.clear()
            fed.extend([cur] + drafts[:n_acc])
            if source == "ngram":
                stats["prop_rounds"] += 1
                stats["drafted"] += len(drafts)
                stats["accepted"] += n_acc
                ema = 0.7 * ema + 0.3 * (n_acc / len(drafts))
                ema_commit = 0.7 * ema_commit + 0.3 * (n_acc + 1)
                prop_seen += 1
                if prop_seen >= 4 and ema < 0.35:
                    suspend_until = len(out) + 64
                    ema, prop_seen = 0.5, 0
                    stats["suspensions"] += 1
            else:                                  # draft-model round
                stats["draft_rounds"] += 1
                stats["draft_drafted"] += len(drafts)
                stats["draft_accepted"] += n_acc
                d_ema = 0.7 * d_ema + 0.3 * (n_acc / len(drafts))
                d_seen += 1
                if d_seen >= 4 and d_ema < 0.3:
                    d_suspend = len(out) + 64
                    d_ema, d_seen = 0.5, 0
        else:
            # Pipelined plain stepping (mirrors generate_step's async_eval trick): queue
            # step t+1 before syncing token t, so the GPU never idles on Python. When the
            # proposer finds a match we drain the one in-flight step (it produced a valid
            # committed token anyway) and hand off to the verify path.
            def _plain_step(tok_lazy):
                logits = model(tok_lazy[None], cache=cache)
                return _sample_rows(logits[:, -1, :])        # [1], lazy

            y_infl = _plain_step(mx.array([cur], mx.uint32))
            mx.async_eval(y_infl)
            fed.append(cur)
            handoff = False
            while True:
                y_next = _plain_step(y_infl)                 # feeds y_infl (lazy)
                mx.async_eval(y_next)
                t = int(y_infl.item())                       # sync current step
                out.append(t); history.append(t); fed.append(t)
                stats["plain"] += 1; stats["rounds"] += 1
                if t in eos or len(out) >= max_tokens:
                    break                                     # in-flight step discarded
                index.sync(history)
                if K > 0 and (
                        (len(out) >= suspend_until and index.propose(history, K))
                        or (draft_model is not None and len(out) >= d_suspend)):
                    t2 = int(y_next.item())                  # drain in-flight step (fed t,
                    out.append(t2); history.append(t2)       #  already counted); t2 unfed
                    stats["plain"] += 1; stats["rounds"] += 1
                    if t2 in eos or len(out) >= max_tokens:
                        break
                    cur = t2                                 # t2 NOT fed yet
                    handoff = True
                    break
                y_infl = y_next
            if len(out) >= max_tokens or (out and out[-1] in eos):
                if out and out[-1] in eos:
                    out = out[:-1]
                break
            if handoff:
                continue
            continue
        stats["rounds"] += 1
        if debug_invariant:
            offs = sorted({c.offset for c in attn_caches})
            if offs != [len(fed)]:
                print(f"  [invariant] round {stats['rounds']}: fed={len(fed)} "
                      f"attn offsets={offs}")
        done = False
        for t in emitted:
            out.append(t)
            history.append(t)
            if t in eos or len(out) >= max_tokens:
                done = True
                break
        if done and out[-1] in eos:
            out = out[:-1]
            break
        if done:
            break
        cur = out[-1]
    stats["decode_s"] = time.perf_counter() - t0
    stats["prefill_s"] = t_pre
    stats["tokens"] = len(out)
    stats["tok_s"] = len(out) / stats["decode_s"] if stats["decode_s"] > 0 else 0.0
    if return_cache:
        return out, stats, cache, fed
    return out, stats


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--ng-max", type=int, default=10)
    ap.add_argument("--ng-min", type=int, default=6)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--fixed-k", action="store_true",
                    help="disable adaptive draft-length scheduling (use fixed K)")
    args = ap.parse_args()

    text = (args.prompt if args.prompt is not None
            else open(args.prompt_file).read() if args.prompt_file
            else sys.stdin.read())

    model, tok = load(args.model)
    try:
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    except Exception:
        pass
    install_hooks(model)

    try:
        ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                      add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                      add_generation_prompt=True)

    sampler = None
    if args.temp > 0:
        from mlx_lm.sample_utils import make_sampler
        sampler = make_sampler(temp=args.temp)

    out, st = pld_generate(model, tok, list(ids), args.max_tokens, args.K,
                           args.ng_max, args.ng_min, sampler=sampler,
                           adaptive_k=not args.fixed_k)
    print(tok.decode(out))
    accp = 100 * st["accepted"] / max(st["drafted"], 1)
    print(f"\n[{st['tokens']} tok @ {st['tok_s']:.1f} tok/s | prefill {st['prefill_s']:.1f}s "
          f"| accept {accp:.1f}% | rollbacks {st['rollbacks']} | plain {st['plain']}]",
          file=sys.stderr)


if __name__ == "__main__":
    main()
