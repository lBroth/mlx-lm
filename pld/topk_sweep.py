"""Untested 3-4x lever: reduce MoE top-k at INFERENCE.
Qwen3.6-35B routes top-8 of 256; Coder-Next top-10 of 512 -- far more active experts than
typical MoEs. Dropping top-k cuts per-token expert weight traffic ~linearly. Measure the
speed (decode tok/s) vs quality (perplexity on fixed text) tradeoff curve."""
import time, math, mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
MODEL="lmstudio-community/Qwen3.6-35B-A3B-MLX-4bit"
model, tok = load(MODEL)

# locate MoE blocks
moes=[l.mlp for l in model.layers if hasattr(l.mlp,"top_k")]
orig_k = moes[0].top_k
print(f"{len(moes)} MoE layers, native top_k={orig_k}")

def set_k(K):
    for m in moes: m.top_k=K

# fixed text for perplexity
text=("def quicksort(arr):\n    if len(arr)<=1:\n        return arr\n    pivot=arr[len(arr)//2]\n"
      "    left=[x for x in arr if x<pivot]\n    mid=[x for x in arr if x==pivot]\n"
      "    right=[x for x in arr if x>pivot]\n    return quicksort(left)+mid+quicksort(right)\n"
      "# The quicksort algorithm partitions around a pivot and recurses on the sublists. "
      "It runs in O(n log n) average time and O(n^2) worst case when the pivot is poorly chosen.")*4
ids = mx.array(tok.encode(text))

def perplexity(K):
    set_k(K)
    c=model.make_cache()
    logits=model(ids[None,:-1], cache=c)
    tgt=ids[1:]
    lp=logits.astype(mx.float32) - mx.logsumexp(logits.astype(mx.float32),axis=-1,keepdims=True)
    nll=-mx.take_along_axis(lp[0], tgt[:,None], axis=-1).mean()
    mx.eval(nll); return math.exp(nll.item())

def decode_toks(K, n=120):
    set_k(K)
    msgs=[{"role":"user","content":"Write a Python LRU cache class with get/put. Code only."}]
    p=tok.apply_chat_template(msgs, add_generation_prompt=True)
    sampler=make_sampler(temp=0.0)
    _=generate(model,tok,p,max_tokens=8,verbose=False)  # warm
    t0=time.perf_counter()
    out=generate(model,tok,p,max_tokens=n,verbose=False,sampler=sampler)
    dt=time.perf_counter()-t0
    return n/dt

print(f"\n{'top_k':>6} {'decode tok/s':>13} {'speedup':>8} {'perplexity':>11}")
base=None
for K in [orig_k, 6, 4, 2, 1]:
    if K>orig_k: continue
    ts=decode_toks(K); pp=perplexity(K)
    if base is None: base=ts
    print(f"{K:>6} {ts:>13.1f} {ts/base:>7.2f}x {pp:>11.3f}")
