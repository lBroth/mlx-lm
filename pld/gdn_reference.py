"""
Single-layer GDN correctness harness (item 4 bedrock).

THREE independent implementations of the Qwen3-Next Gated-DeltaNet recurrent step,
cross-checked:
  (A) mlx_lm fused Metal kernel          gated_delta_update(use_kernel=True)
  (B) mlx_lm ops reference               gated_delta_ops
  (C) an independent NumPy recurrence written straight from the math below.

Recurrence per head h, per token t  (state S_h: [Dv, Dk], matching mlx layout [Hv,Dv,Dk]):
    g_t      = exp(-exp(A_log) * softplus(a_t + dt_bias))     # scalar decay per (t,head), in (0,1)
    beta_t   = sigmoid(b_t)                                   # scalar gate per (t,head)
    S        = g_t * S                                        # (1) decay  [Dv,Dk]
    kv_mem   = S @ k_t                                        # (2) read current state w/ key   [Dv]
    delta    = (v_t - kv_mem) * beta_t                        # (3) delta-rule correction       [Dv]
    S        = S + outer(delta, k_t)                          # (4) rank-1 state update          [Dv,Dk]
    o_t      = S @ q_t                                        # (5) read-out with query          [Dv]
GVA: value head h uses key/query head  hk = h // (Hv//Hk).
q,k are RMS-normed and scaled in the layer: q=(Dk^-1)*rmsnorm(q), k=(Dk^-0.5)*rmsnorm(k)
(the conv1d+silu happens upstream; here we feed post-conv q,k,v as the kernel does).
"""
import numpy as np, mlx.core as mx
from mlx_lm.models.gated_delta import gated_delta_update, gated_delta_ops, compute_g

B, Hk, Hv, Dk, Dv, T = 1, 16, 32, 128, 128, 12
rep = Hv // Hk

mx.random.seed(7); np.random.seed(7)
q = mx.random.normal((B,T,Hk,Dk)).astype(mx.float32)
k = mx.random.normal((B,T,Hk,Dk)).astype(mx.float32)
v = mx.random.normal((B,T,Hv,Dv)).astype(mx.float32)
a = mx.random.normal((B,T,Hv)).astype(mx.float32)
b = mx.random.normal((B,T,Hv)).astype(mx.float32)
A_log = mx.log(mx.random.uniform(1e-3,16,(Hv,)))
dt_bias = mx.ones((Hv,))
S0 = mx.zeros((B,Hv,Dv,Dk), dtype=mx.float32)
mx.eval(q,k,v,a,b,A_log,dt_bias,S0)

# (A) kernel, (B) ops
yk, sk = gated_delta_update(q,k,v,a,b,A_log,dt_bias,mx.zeros_like(S0),None,use_kernel=True)
beta = mx.sigmoid(b); g = compute_g(A_log,a,dt_bias)
yo, so = gated_delta_ops(q,k,v,g,beta,mx.zeros((B,Hv,Dv,Dk),dtype=mx.float32),None)
mx.eval(yk,sk,yo,so)

# (C) independent numpy recurrence
qn=np.array(q); kn=np.array(k); vn=np.array(v)
gn=np.array(g); bn=np.array(beta)
S=np.zeros((Hv,Dv,Dk),dtype=np.float64)
yc=np.zeros((T,Hv,Dv),dtype=np.float64)
for t in range(T):
    for h in range(Hv):
        hk=h//rep
        kt=kn[0,t,hk]; qt=qn[0,t,hk]; vt=vn[0,t,h]
        S[h]*=gn[0,t,h]
        kv=S[h]@kt
        delta=(vt-kv)*bn[0,t,h]
        S[h]+=np.outer(delta,kt)
        yc[t,h]=S[h]@qt
Sc=S

def mx2np(x): return np.array(x).astype(np.float64)
yk_,sk_,yo_,so_=mx2np(yk)[0],mx2np(sk)[0],mx2np(yo)[0],mx2np(so)[0]

print("max|Δ| pairwise (output y over T, state S):")
print(f"  kernel vs ops   : y {np.abs(yk_-yo_).max():.2e}   S {np.abs(sk_-so_).max():.2e}")
print(f"  ops    vs numpy : y {np.abs(yo_-yc).max():.2e}   S {np.abs(so_-Sc).max():.2e}")
print(f"  kernel vs numpy : y {np.abs(yk_-yc).max():.2e}   S {np.abs(sk_-Sc).max():.2e}")
print(f"\ny scale ~{np.abs(yc).mean():.3f}, S scale ~{np.abs(Sc).mean():.3f}")
rel_y = np.abs(yk_-yc).max()/np.abs(yc).max()
rel_S = np.abs(sk_-Sc).max()/np.abs(Sc).max()
print(f"relative max err  kernel vs numpy:  y {rel_y:.2e}   S {rel_S:.2e}")
ok = rel_y < 2e-3 and rel_S < 2e-3
print("RECURRENCE VERIFIED (kernel == independent math, fp32-rounding tol)" if ok
      else "MISMATCH — equations wrong")
