"""
3C step 1: chunkwise-parallel GDN forward in PURE MX OPS, validated to fp32 against the
verified sequential recurrence (gdn_reference). This is the oracle for the Metal kernel.

Derivation (state S:[Dv,Dk], ref convention; scalar gate g_t; GVA key-head hk=h//(Hv//Hk)):
  per chunk, chunk-local i=1..C,  γ_i = Π_{j<=i} g_j,  logγ = cumsum(log g)
  decay[i,l] = exp(logγ_i - logγ_l)              # = γ_i/γ_l, bounded <=1 for i>=l
  M    = strict_tril( decay ⊙ (K Kᵀ) )           # state-read coupling, l<j
  Asys = I + diag(β) M                            # unit lower-tri
  P    = γ ⊙ (K @ S0ᵀ)                            # incoming-state prediction, P_j=γ_j S0 k_j
  D    = Asys^{-1} diag(β) (V - P)                # forward substitution  [C,Dv]
  O    = γ ⊙ (Q @ S0ᵀ) + incl_tril(decay ⊙ (Q Kᵀ)) @ D
  S_out= γ_C S0 + Dᵀ @ ((γ_C/γ) ⊙ K)             # [Dv,Dk]
Everything except the C-step forward-substitution is batched GEMM (the Metal-kernel targets).
"""
import numpy as np, mlx.core as mx
from mlx_lm.models.gated_delta import gated_delta_ops, compute_g

B, Hk, Hv, Dk, Dv = 1, 16, 32, 128, 128
rep = Hv // Hk

def chunkwise_gdn(q, k, v, g, beta, C=64):
    """q,k:[B,T,Hk,Dk] v:[B,T,Hv,Dv] g,beta:[B,T,Hv] -> y:[B,T,Hv,Dv], S:[B,Hv,Dv,Dk]"""
    Bn, T, _, _ = q.shape
    assert Bn == 1
    # expand GVA: key/query heads -> value heads
    qh = mx.repeat(q, rep, axis=2)[0]   # [T,Hv,Dk]
    kh = mx.repeat(k, rep, axis=2)[0]
    vh = v[0]                            # [T,Hv,Dv]
    gh = g[0]; bh = beta[0]              # [T,Hv]
    # move heads to batch: [Hv,T,*]
    qh = qh.transpose(1,0,2); kh = kh.transpose(1,0,2); vh = vh.transpose(1,0,2)
    gh = gh.transpose(1,0); bh = bh.transpose(1,0)

    S = mx.zeros((Hv, Dv, Dk), dtype=mx.float32)
    outs = []
    for c0 in range(0, T, C):
        c1 = min(c0+C, T); L = c1-c0
        qc = qh[:, c0:c1].astype(mx.float32)   # [Hv,L,Dk]
        kc = kh[:, c0:c1].astype(mx.float32)
        vc = vh[:, c0:c1].astype(mx.float32)   # [Hv,L,Dv]
        gc = gh[:, c0:c1].astype(mx.float32)   # [Hv,L]
        bc = bh[:, c0:c1].astype(mx.float32)

        logg = mx.cumsum(mx.log(gc), axis=1)            # [Hv,L]  = logγ (decreasing)
        gam  = mx.exp(logg)                              # γ_i
        # clamp exponent <=0: valid (i>=l) entries are already <=0; upper tri (masked) -> exp(0)=1, no inf
        decay = mx.exp(mx.minimum(logg[:, :, None] - logg[:, None, :], 0.0))   # [Hv,L,L] γ_i/γ_l
        Lincl = (mx.arange(L)[:, None] >= mx.arange(L)[None, :]).astype(mx.float32)
        Lstr  = (mx.arange(L)[:, None] >  mx.arange(L)[None, :]).astype(mx.float32)

        KK = kc @ kc.transpose(0,2,1)                   # [Hv,L,L]
        QK = qc @ kc.transpose(0,2,1)
        M  = (decay * KK) * Lstr                        # strict lower
        Wm = (decay * QK) * Lincl                       # inclusive lower

        KS0 = kc @ S.transpose(0,2,1)                   # [Hv,L,Dv]  rows S0 k_j
        P   = gam[:, :, None] * KS0
        RHS = bc[:, :, None] * (vc - P)                 # diag(β)(V-P)
        Asys = mx.eye(L)[None] + bc[:, :, None] * M     # unit lower-tri  [Hv,L,L]

        # forward substitution: solve Asys D = RHS  (Asys unit lower-tri)
        D = mx.zeros((Hv, L, Dv), dtype=mx.float32)
        rows = []
        for i in range(L):
            acc = RHS[:, i, :]
            if i > 0:
                # sum_{l<i} Asys[:,i,l] * D[:,l,:]
                coeff = Asys[:, i, :i]                  # [Hv,i]
                prev = mx.stack(rows, axis=1)           # [Hv,i,Dv]
                acc = acc - (coeff[:, :, None] * prev).sum(axis=1)
            rows.append(acc)
        D = mx.stack(rows, axis=1)                      # [Hv,L,Dv]

        QS0 = qc @ S.transpose(0,2,1)                   # [Hv,L,Dv]
        O = gam[:, :, None] * QS0 + Wm @ D              # [Hv,L,Dv]
        outs.append(O)

        gamC = gam[:, -1]                               # [Hv]
        decay_end = mx.exp(logg[:, -1:] - logg)         # [Hv,L]  γ_C/γ_l
        Kc = decay_end[:, :, None] * kc                 # [Hv,L,Dk]
        S = gamC[:, None, None] * S + D.transpose(0,2,1) @ Kc   # [Hv,Dv,Dk]
        mx.eval(S, O)

    y = mx.concatenate(outs, axis=1).transpose(1,0,2)[None]   # [1,T,Hv,Dv]
    return y, S[None]

# ---- validate vs sequential ops reference over a multi-chunk sequence ----
for T, C in [(8,64),(64,64),(130,64),(200,32)]:
    mx.random.seed(T)
    q = mx.random.normal((B,T,Hk,Dk)).astype(mx.float32)*0.5
    k = mx.random.normal((B,T,Hk,Dk)).astype(mx.float32)*0.5
    v = mx.random.normal((B,T,Hv,Dv)).astype(mx.float32)*0.5
    a = mx.random.normal((B,T,Hv)).astype(mx.float32)
    bb = mx.random.normal((B,T,Hv)).astype(mx.float32)
    A_log = mx.log(mx.random.uniform(1e-3,16,(Hv,)))
    dt = mx.ones((Hv,))
    g = compute_g(A_log,a,dt); beta = mx.sigmoid(bb)
    mx.eval(q,k,v,g,beta)

    yo, So = gated_delta_ops(q,k,v,g,beta,mx.zeros((B,Hv,Dv,Dk),dtype=mx.float32),None)
    yc, Sc = chunkwise_gdn(q,k,v,g,beta,C=C)
    mx.eval(yo,So,yc,Sc)
    yo_,So_,yc_,Sc_ = [np.array(x).astype(np.float64) for x in (yo,So,yc,Sc)]
    ry = np.abs(yc_-yo_).max()/(np.abs(yo_).max()+1e-9)
    rs = np.abs(Sc_-So_).max()/(np.abs(So_).max()+1e-9)
    tag = "OK" if (ry<1e-3 and rs<1e-3) else "FAIL"
    print(f"T={T:>4} C={C:>3}  rel|Δy|={ry:.2e}  rel|ΔS|={rs:.2e}  [{tag}]")
