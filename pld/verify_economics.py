"""Speculative-decoding ceiling, measured without any draft model.
At decode the model is memory-bound on weights. If extending a warm cache by K tokens in ONE
forward costs ~the same as extending by 1, then verifying K draft tokens is nearly free and the
spec-decode speedup ceiling ~ E[accepted+1]. Measures cost(K)/cost(1) for the real model."""
import time, mlx.core as mx
from mlx_lm import load
MODEL="lmstudio-community/Qwen3.6-35B-A3B-MLX-4bit"
model, tok = load(MODEL)

def warm_cache(P=512):
    c = model.make_cache()
    ids = mx.array([[(i*131+7)%100000 for i in range(P)]])
    mx.eval(model(ids, cache=c)); mx.synchronize()
    return c

def step_cost(K, P=512, iters=20):
    # cost to extend a warm cache (length P) by K tokens in one forward
    costs=[]
    for _ in range(iters):
        c = warm_cache(P)
        blk = mx.array([[(j*977+3)%100000 for j in range(K)]])
        mx.eval(model(blk, cache=c)); mx.synchronize()  # warm this shape
        c = warm_cache(P)
        t0=time.perf_counter()
        out = model(blk, cache=c); mx.eval(out); mx.synchronize()
        costs.append(time.perf_counter()-t0)
    costs.sort(); return costs[len(costs)//2]  # median

print(f"{'K':>4} {'ms':>8} {'ms/tok':>8} {'cost(K)/cost(1)':>16}")
c1=None
for K in [1,2,4,6,8,12]:
    t=step_cost(K)
    if K==1: c1=t
    print(f"{K:>4} {t*1e3:>8.2f} {t*1e3/K:>8.3f} {t/c1:>16.2f}")
print("\nspec-decode ceiling ~ K+1 when cost(K+1)/cost(1) stays near 1")
print("e.g. realistic K=4, accept a=0.7 -> E[accepted]~ (1-a^5)/(1-a)-1 tokens/round / verify cost")
