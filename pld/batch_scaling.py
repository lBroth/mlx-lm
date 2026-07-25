"""Clean MoE decode batch-scaling measurement.
Per-shape warmup (avoid recompile in timed window), distinct streams, memory hygiene,
synchronize once around the timed block. Aggregate tok/s = B / per-step-latency."""
import time, mlx.core as mx
from mlx_lm import load
MODEL="lmstudio-community/Qwen3.6-35B-A3B-MLX-4bit"
model, tok = load(MODEL)
P=128

def measure(B, steps=40, warm=15):
    c=model.make_cache()
    mx.random.seed(B)
    ids=mx.random.randint(0,100000,(B,P))
    mx.eval(model(ids, cache=c)); mx.synchronize()         # prefill
    nxt=mx.random.randint(0,100000,(B,1))
    def loop(n):
        x=nxt
        for _ in range(n):
            out=model(x, cache=c)
            x=mx.argmax(out[:,-1:,:],axis=-1).astype(mx.uint32)
        mx.eval(x); return x
    loop(warm); mx.synchronize()                            # warm this shape
    t0=time.perf_counter(); loop(steps); mx.synchronize()
    dt=(time.perf_counter()-t0)/steps
    del c; mx.clear_cache()
    return dt

print(f"{'batch':>6} {'ms/step':>8} {'tok/s/stream':>13} {'agg tok/s':>10} {'agg vs B=1':>11}")
base=None
for B in [1,2,4,8,16]:
    dt=measure(B)
    agg=B/dt
    if base is None: base=agg
    print(f"{B:>6} {dt*1e3:>8.2f} {1/dt:>13.1f} {agg:>10.1f} {agg/base:>10.2f}x")
