# Conversation of Gemini 4 Neon: Combine two recurrent networks into a smaller one: 44 units allowed, case 08

| | |
|---|---|
| Task | [Combine two recurrent networks into a smaller one](../../../../README.md) |
| Model | Gemini 4 Neon (`gemini-4-neon`), reasoning effort XHigh |
| Connection | Google's Antigravity command-line client, which adds its own agent instructions and tools |
| Hidden test | **Passed** |
| Counts as | **pass** (the rule check found no broken rule) |
| Replies | 47 |
| Test runs used | 22 of 50 |
| Model time | 22.4 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check:** All weights come from weight-only analysis and an H2 model-reduction objective using analytic input-law statistics, with source nonlinear units copied verbatim. EXECUTE results were used only for evaluation and choosing among built candidates.

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Gemini 4 Neon

I will start by inspecting the weight arrays in `W` for both source GRUs (`A` and `B`) to examine their norms, sparsity, bias distributions, singular value spectra, and per-unit weight statistics.

```python
# WHY: Inspect shapes, norms, sparsity, bias ranges, SVD spectra, and per-unit statistics of source GRUs A and B to understand their structure.
import numpy as np

print("type(W):", type(W))
if isinstance(W, dict):
    keys = sorted(W.keys())
else:
    keys = sorted(W.files) if hasattr(W, 'files') else dir(W)
print("keys:", keys)

for prefix in ['A', 'B']:
    print(f"\n================ SOURCE {prefix} ================")
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
    H = W_hh.shape[1]
    for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]:
        print(f"{name:5s} shape={str(arr.shape):10s} min={arr.min():+.4f} max={arr.max():+.4f} "
              f"std={arr.std():.4f} fro={np.linalg.norm(arr):.4f} "
              f"near0(<1e-3)={(np.abs(arr)<1e-3).mean():.3f} exact0={(arr==0).mean():.3f}")

    # Split into r, z, n gates
    gates = {'r': slice(0, H), 'z': slice(H, 2*H), 'n': slice(2*H, 3*H)}
    for g, sl in gates.items():
        wih = W_ih[sl]
        whh = W_hh[sl]
        b_tot = b_ih[sl] + b_hh[sl]
        sv_ih = np.linalg.svd(wih, compute_uv=False)
        sv_hh = np.linalg.svd(whh, compute_uv=False)
        print(f"  Gate {g}: W_ih_fro={np.linalg.norm(wih):.3f}, W_hh_fro={np.linalg.norm(whh):.3f}, "
              f"b_ih=[{b_ih[sl].min():+.2f},{b_ih[sl].max():+.2f}], b_hh=[{b_hh[sl].min():+.2f},{b_hh[sl].max():+.2f}], "
              f"b_tot=[{b_tot.min():+.2f},{b_tot.max():+.2f}]")
        print(f"    W_hh top-20 sv: {np.round(sv_hh[:20], 3)}")
        print(f"    W_hh sv 20..40: {np.round(sv_hh[20:40], 3)}")
        print(f"    W_hh sv 40..64: {np.round(sv_hh[40:], 3)}")
        print(f"    W_ih sv:        {np.round(sv_ih, 3)}")

    sv_V = np.linalg.svd(V, compute_uv=False)
    print(f"  V sv: {np.round(sv_V, 4)}, c: {np.round(c, 4)}")

    # Per-unit norms: incoming (rows of r, z, n) and outgoing (cols of W_hh and cols of V)
    in_r = np.linalg.norm(np.hstack([W_ih[0:H], W_hh[0:H]]), axis=1)
    in_z = np.linalg.norm(np.hstack([W_ih[H:2*H], W_hh[H:2*H]]), axis=1)
    in_n = np.linalg.norm(np.hstack([W_ih[2*H:3*H], W_hh[2*H:3*H]]), axis=1)
    out_hh = np.linalg.norm(W_hh, axis=0)
    out_V = np.linalg.norm(V, axis=0)
    out_tot = np.sqrt(out_hh**2 + out_V**2)
    b_z = b_ih[H:2*H] + b_hh[H:2*H]
    b_r = b_ih[0:H] + b_hh[0:H]
    b_n = b_ih[2*H:3*H]
    b_hn = b_hh[2*H:3*H]
    print(f"\n  Per-unit summary (sorted by out_tot descending):")
    order = np.argsort(-out_tot)
    print("  idx | out_V  out_hh |  in_r   in_z   in_n |   b_r    b_z    b_n   b_hn | diag_r diag_z diag_n")
    for idx in order:
        print(f"  {idx:3d} | {out_V[idx]:6.3f} {out_hh[idx]:6.3f} | "
              f"{in_r[idx]:6.3f} {in_z[idx]:6.3f} {in_n[idx]:6.3f} | "
              f"{b_r[idx]:+6.2f} {b_z[idx]:+6.2f} {b_n[idx]:+6.2f} {b_hn[idx]:+6.2f} | "
              f"{W_hh[idx, idx]:+6.2f} {W_hh[H+idx, idx]:+6.2f} {W_hh[2*H+idx, idx]:+6.2f}")
```

> **Reviewer note on this step (code): allowed.** Weight statistics and SVDs only.

**Test harness** (ran the program)

~~~~text
type(W): <class 'dict'>
keys: ['A_V', 'A_W_hh', 'A_W_ih', 'A_b_hh', 'A_b_ih', 'A_c', 'B_V', 'B_W_hh', 'B_W_ih', 'B_b_hh', 'B_b_ih', 'B_c']

================ SOURCE A ================
W_ih  shape=(192, 8)   min=-2.3710 max=+1.8315 std=0.2030 fro=7.9594 near0(<1e-3)=0.648 exact0=0.500
W_hh  shape=(192, 64)  min=-165.5744 max=+234.3312 std=16.7430 fro=1856.0243 near0(<1e-3)=0.563 exact0=0.562
b_ih  shape=(192,)     min=-1.9607 max=+2.2594 std=0.7949 fro=11.0254 near0(<1e-3)=0.026 exact0=0.000
b_hh  shape=(192,)     min=-1.2290 max=+1.3362 std=0.4248 fro=5.8965 near0(<1e-3)=0.010 exact0=0.000
V     shape=(4, 64)    min=-93.7391 max=+58.9082 std=22.0963 fro=357.9486 near0(<1e-3)=0.004 exact0=0.000
c     shape=(4,)       min=-0.0364 max=+0.1039 std=0.0611 fro=0.1378 near0(<1e-3)=0.000 exact0=0.000
  Gate r: W_ih_fro=5.059, W_hh_fro=946.231, b_ih=[-1.74,+2.26], b_hh=[-1.23,+0.99], b_tot=[-1.18,+2.10]
    W_hh top-20 sv: [521.244 354.137 300.545 266.84  242.091 223.855 208.076 184.728 176.645
 159.611 154.079 146.554 139.532 106.177  97.969  91.304   0.      0.
   0.      0.   ]
    W_hh sv 20..40: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
    W_hh sv 40..64: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
    W_ih sv:        [3.53  2.546 2.059 1.229 0.65  0.539 0.41  0.146]
  Gate z: W_ih_fro=5.181, W_hh_fro=1318.044, b_ih=[-1.96,+1.79], b_hh=[-1.06,+1.34], b_tot=[-1.38,+1.66]
    W_hh top-20 sv: [730.764 574.009 376.328 343.102 328.611 322.225 272.59  251.814 241.819
 231.406 199.573 175.682 167.782 142.49  136.905 122.278   0.      0.
   0.      0.   ]
    W_hh sv 20..40: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
    W_hh sv 40..64: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
    W_ih sv:        [3.646 2.893 1.837 0.871 0.744 0.497 0.462 0.183]
  Gate n: W_ih_fro=3.303, W_hh_fro=901.240, b_ih=[-0.33,+0.51], b_hh=[-0.44,+0.42], b_tot=[-0.60,+0.72]
    W_hh top-20 sv: [465.28  419.241 280.309 250.353 232.245 199.247 192.365 173.089 155.859
 145.576 143.273 125.827 116.797  99.887  86.625  69.523   6.971   6.648
   6.255   5.616]
    W_hh sv 20..40: [4.976 4.893 4.335 3.771 3.553 3.547 3.272 2.871 2.413 2.257 2.053 1.927
 1.904 1.873 1.617 1.578 1.51  1.418 1.377 1.275]
    W_hh sv 40..64: [1.263e+00 1.004e+00 8.240e-01 7.860e-01 7.030e-01 6.500e-01 6.190e-01
 3.890e-01 3.400e-02 1.700e-02 1.500e-02 1.100e-02 7.000e-03 6.000e-03
 4.000e-03 4.000e-03 3.000e-03 2.000e-03 1.000e-03 1.000e-03 0.000e+00
 0.000e+00 0.000e+00 0.000e+00]
    W_ih sv:        [2.72  1.268 1.121 0.647 0.341 0.248 0.168 0.14 ]
  V sv: [247.0895 170.1468 144.5638 131.2453], c: [-0.0201  0.0805 -0.0364  0.1039]

  Per-unit summary (sorted by out_tot descending):
  idx | out_V  out_hh |  in_r   in_z   in_n |   b_r    b_z    b_n   b_hn | diag_r diag_z diag_n
   44 | 23.617 392.002 |  0.000  0.000  1.068 |  +0.92  -0.71  +0.00  -0.01 |  +0.00  +0.00  +0.16
   61 | 47.451 367.936 |  0.000  0.00
... [15398 more characters in messages.jsonl]
~~~~

### Step 2: Gemini 4 Neon

Both source GRUs exhibit a sharp two-group split: 48 units in `A` and 50 units in `B` have identically zero input and recurrent weights for the `r` and `z` gates (meaning constant `r` and `z` gates), while the remaining 16 units in `A` and 14 units in `B` have large `r`/`z`/`n` recurrent weights. Next, I will inspect the block structure of `W_ih`, `W_hh`, `b_ih`, `b_hh`, and `V` across these two unit groups for both `A` and `B`, including their ranks, eigenvalues, and scaling.

```python
# WHY: Inspect the 2x2 block structure between the constant-gate (L) and dynamic-gate (N) unit groups in both A and B to understand their exact dynamics and coupling.
import numpy as np

def inspect_blocks(prefix):
    print(f"\n================ BLOCK ANALYSIS: {prefix} ================")
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    H = W_hh.shape[1]

    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]

    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]
    N = np.where(in_rz > 0)[0]
    print(f"|L| = {len(L)}, |N| = {len(N)}")
    print(f"L indices: {L.tolist()}")
    print(f"N indices: {N.tolist()}")

    # Check exact zeros and norms of each block
    for name, M in [('W_ir', W_ir), ('W_iz', W_iz), ('W_in', W_in)]:
        print(f"  {name}: L fro={np.linalg.norm(M[L]):.6e} max={np.abs(M[L]).max():.6e} | "
              f"N fro={np.linalg.norm(M[N]):.6e} max={np.abs(M[N]).max():.6e}")

    for name, M in [('W_hr', W_hr), ('W_hz', W_hz), ('W_hn', W_hn)]:
        for rname, ridx in [('L', L), ('N', N)]:
            for cname, cidx in [('L', L), ('N', N)]:
                blk = M[np.ix_(ridx, cidx)]
                print(f"  {name}[{rname},{cname}] shape={blk.shape}: fro={np.linalg.norm(blk):.6e}, max={np.abs(blk).max():.6e}, "
                      f"min_nz={np.abs(blk[blk!=0]).min() if np.any(blk!=0) else 0:.6e}")

    # Check V on L and N
    print(f"  V[:, L] fro={np.linalg.norm(V[:, L]):.6e} max={np.abs(V[:, L]).max():.6e}")
    print(f"  V[:, N] fro={np.linalg.norm(V[:, N]):.6e} max={np.abs(V[:, N]).max():.6e}")

    # Check biases of L
    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    eff_b_n_L = b_in[L] + r_L * b_hn[L]
    print(f"  L: r_L in [{r_L.min():.4f}, {r_L.max():.4f}], z_L in [{z_L.min():.4f}, {z_L.max():.4f}]")
    print(f"  L: max |b_in|={np.abs(b_in[L]).max():.6e}, max |b_hn|={np.abs(b_hn[L]).max():.6e}, "
          f"max |b_in + r_L*b_hn|={np.abs(eff_b_n_L).max():.6e}")

    # Effective linear operator on L if tanh(u) ~ u!
    # n_L = tanh(W_in[L] x + r_L * (W_hn[L,L] h_L + W_hn[L,N] h_N) + eff_b_n_L)
    # h_L(t) = z_L * h_L(t-1) + (1 - z_L) * n_L(t)
    # If linear: h_L(t) = A_LL h_L(t-1) + A_LN h_N(t-1) + B_Lx x_t + d_L
    A_LL = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    A_LN = np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, N)]
    B_Lx = np.diag(1 - z_L) @ W_in[L]

    print(f"  Linearized A_LL: fro={np.linalg.norm(A_LL):.4f}, sv[:10]={np.round(np.linalg.svd(A_LL, compute_uv=False)[:10], 4)}")
    eigvals = np.linalg.eigvals(A_LL)
    eigvals_sorted = eigvals[np.argsort(-np.abs(eigvals))]
    print(f"  A_LL top-20 |eigvals|: {np.round(np.abs(eigvals_sorted[:20]), 5)}")
    print(f"  A_LL eigvals[:12]: {np.round(eigvals_sorted[:12], 4)}")
    print(f"  A_LL |eigvals| rest: {np.round(np.abs(eigvals_sorted[20:]), 5)}")

    print(f"  B_Lx fro={np.linalg.norm(B_Lx):.6e}, sv={np.round(np.linalg.svd(B_Lx, compute_uv=False), 6)}")
    print(f"  A_LN fro={np.linalg.norm(A_LN):.6e}, sv={np.round(np.linalg.svd(A_LN, compute_uv=False), 6)}")

    # Check rank of W_hn[L, L], W_hn[L, N], W_in[L], and all readout matrices from L:
    # Readouts from L are V[:, L], W_hr[N, L], W_hz[N, L], W_hn[N, L]
    C_L = np.vstack([V[:, L], W_hr[np.ix_(N, L)], W_hz[np.ix_(N, L)], W_hn[np.ix_(N, L)]])
    sv_CL = np.linalg.svd(C_L, compute_uv=False)
    print(f"  Readout C_L shape={C_L.shape}, top-20 sv: {np.round(sv_CL[:20], 4)}")
    print(f"  Readout C_L sv[20:]: {np.round(sv_CL[20:], 4)}")

    # Check controllability / observability rank of (A_LL, [B_Lx, A_LN], C_L)
    # Wait: first check norms of W_hn[L, N] and W_in[L]
    print(f"  W_hn[L, L] sv[:20]: {np.round(np.linalg.svd(W_hn[np.ix_(L, L)], compute_uv=False)[:20], 4)}")
    print(f"  W_hn[L, L] sv[20:]: {np.round(np.linalg.svd(W_hn[np.ix_(L, L)], compute_uv=False)[20:], 4)}")

inspect_blocks('A')
inspect_blocks('B')
```

> **Reviewer note on this step (code): allowed.** Block structure and linearized transition matrices are computed from weights alone.

**Test harness** (ran the program)

~~~~text

================ BLOCK ANALYSIS: A ================
|L| = 48, |N| = 16
L indices: [0, 2, 3, 4, 5, 6, 8, 9, 11, 12, 13, 14, 16, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 34, 35, 37, 39, 40, 41, 42, 43, 44, 47, 48, 49, 50, 51, 52, 57, 58, 59, 60, 61, 62, 63]
N indices: [1, 7, 10, 15, 17, 18, 20, 33, 36, 38, 45, 46, 53, 54, 55, 56]
  W_ir: L fro=0.000000e+00 max=0.000000e+00 | N fro=5.059497e+00 max=1.831545e+00
  W_iz: L fro=0.000000e+00 max=0.000000e+00 | N fro=5.181338e+00 max=2.371033e+00
  W_in: L fro=3.380858e-02 max=1.144882e-02 | N fro=3.302523e+00 max=9.982335e-01
  W_hr[L,L] shape=(48, 48): fro=0.000000e+00, max=0.000000e+00, min_nz=0.000000e+00
  W_hr[L,N] shape=(48, 16): fro=0.000000e+00, max=0.000000e+00, min_nz=0.000000e+00
  W_hr[N,L] shape=(16, 48): fro=9.462174e+02, max=1.308838e+02, min_nz=5.229703e-02
  W_hr[N,N] shape=(16, 16): fro=5.021781e+00, max=1.145813e+00, min_nz=1.622548e-04
  W_hz[L,L] shape=(48, 48): fro=0.000000e+00, max=0.000000e+00, min_nz=0.000000e+00
  W_hz[L,N] shape=(48, 16): fro=0.000000e+00, max=0.000000e+00, min_nz=0.000000e+00
  W_hz[N,L] shape=(16, 48): fro=1.318028e+03, max=2.343312e+02, min_nz=7.260357e-03
  W_hz[N,N] shape=(16, 16): fro=6.614258e+00, max=1.527074e+00, min_nz=1.588849e-03
  W_hn[L,L] shape=(48, 48): fro=2.213304e+01, max=4.848402e+00, min_nz=7.848942e-05
  W_hn[L,N] shape=(48, 16): fro=0.000000e+00, max=0.000000e+00, min_nz=0.000000e+00
  W_hn[N,L] shape=(16, 48): fro=9.009558e+02, max=1.200322e+02, min_nz=2.670703e-02
  W_hn[N,N] shape=(16, 16): fro=4.629812e+00, max=1.152240e+00, min_nz=2.180749e-03
  V[:, L] fro=3.579348e+02 max=9.373911e+01
  V[:, N] fro=3.144814e+00 max=1.245177e+00
  L: r_L in [0.3010, 0.8909], z_L in [0.2060, 0.6947]
  L: max |b_in|=2.319097e-02, max |b_hn|=2.606580e-02, max |b_in + r_L*b_hn|=5.107427e-04
  Linearized A_LL: fro=4.8039, sv[:10]=[1.1747 1.1339 1.0827 1.0577 1.0494 1.03   0.9981 0.9669 0.9612 0.9457]
  A_LL top-20 |eigvals|: [0.98497 0.93155 0.9267  0.9267  0.89041 0.80176 0.80176 0.79693 0.79693
 0.77922 0.77215 0.74038 0.74038 0.68916 0.63489 0.5996  0.5996  0.58618
 0.58618 0.58055]
  A_LL eigvals[:12]: [0.985 +0.j     0.9316+0.j     0.9196+0.1142j 0.9196-0.1142j
 0.8904+0.j     0.8018-0.0037j 0.8018+0.0037j 0.7958+0.0427j
 0.7958-0.0427j 0.7792+0.j     0.7722+0.j     0.7403-0.0081j]
  A_LL |eigvals| rest: [0.58055 0.54064 0.54064 0.50026 0.49809 0.49809 0.4886  0.4886  0.44809
 0.44809 0.44672 0.44672 0.3778  0.3778  0.35736 0.35736 0.34402 0.34402
 0.27391 0.27391 0.25868 0.25868 0.21394 0.21394 0.18927 0.17905 0.14112
 0.14112]
  B_Lx fro=1.586485e-02, sv=[0.011244 0.007522 0.005802 0.004079 0.003573 0.001709 0.001516 0.000637]
  A_LN fro=0.000000e+00, sv=[0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  Readout C_L shape=(52, 48), top-20 sv: [961.7087 744.9621 448.2223 420.5011 393.9734 383.75   351.3307 336.5374
 324.3812 313.9682 299.7193 281.3703 276.3527 268.6581 249.9711 239.5442
 228.7678 224.246  213.5593 204.141 ]
  Readout 
... [4518 more characters in messages.jsonl]
~~~~

### Step 3: Gemini 4 Neon

The block analysis reveals a remarkable structure in both sources:
- In both `A` (`|L|=48, |N|=16`) and `B` (`|L|=50, |N|=14`), group `L` has constant `r` and `z` gates, zero recurrent input from `N` (`W_hn[L, N] = 0`), tiny input weights (`~1e-2`) and tiny effective biases (`<= 5e-4`), meaning group `L` operates in the linear regime of `tanh` as an autonomous LTI state-space block, whose small states are then scaled up by `~100-300` into `V[:, L]` and `W_h*[N, L]`.
- Crucially, the linearized transition matrices `A_LL` of `A` and `B` share many eigenvalues to 5 decimal places (e.g., `0.98497`, `0.93155`, `0.9196 ± 0.1142j`, `0.89041`, `0.8018 ± 0.0037j`, etc.).

Next, I will compute the exact matched eigenvalues, controllability/observability Gramians, and Hankel singular values of `L_A`, `L_B`, and their joint LTI system, and also check for any shared or redundant units between `N_A` and `N_B`.

```python
# WHY: Analyze exact shared eigenvalues, controllability/observability Gramians, and Hankel singular values of the LTI blocks L_A, L_B, and their joint system, and check for shared/redundant structure in N_A and N_B.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd

def extract_lti(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    H = W_hh.shape[1]

    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]

    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]
    N = np.where(in_rz > 0)[0]

    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    d_L = (1 - z_L) * (b_in[L] + r_L * b_hn[L])

    A_mat = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_mat = np.diag(1 - z_L) @ W_in[L]  # (|L|, 8)
    C_V = V[:, L]
    C_r = W_hr[np.ix_(N, L)]
    C_z = W_hz[np.ix_(N, L)]
    C_n = W_hn[np.ix_(N, L)]
    C_mat = np.vstack([C_V, C_r, C_z, C_n])

    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L,
        'A': A_mat, 'B': B_mat, 'C': C_mat,
        'C_V': C_V, 'C_r': C_r, 'C_z': C_z, 'C_n': C_n,
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_r_N': b_ir[N] + b_hr[N], 'b_z_N': b_iz[N] + b_hz[N], 'b_in_N': b_in[N], 'b_hn_N': b_hn[N],
        'V_N': V[:, N]
    }

sA = extract_lti('A')
sB = extract_lti('B')

# 1. Exact eigenvalue matching between A_A and A_B
evA = np.linalg.eigvals(sA['A'])
evB = np.linalg.eigvals(sB['A'])
print("=== Eigenvalue matching between A_LL(A) and A_LL(B) ===")
usedB = set()
matches = []
for i, ea in enumerate(evA):
    dists = np.abs(evB - ea)
    j = np.argmin(dists)
    if dists[j] < 1e-4:
        matches.append((ea, evB[j], dists[j]))
        usedB.add(j)
print(f"Matched eigenvalues (<1e-4): {len(matches)}")
for ea, eb, d in sorted(matches, key=lambda x: -abs(x[0])):
    print(f"  {ea.real:+.6f}{ea.imag:+.6f}j  (diff={d:.2e}, |ev|={abs(ea):.6f})")

unmatchedA = [ea for ea in evA if np.min(np.abs(evB - ea)) >= 1e-4]
unmatchedB = [eb for eb in evB if np.min(np.abs(evA - eb)) >= 1e-4]
print(f"Unmatched in A: {len(unmatchedA)}, max |ev|={max(abs(e) for e in unmatchedA):.5f}")
print(f"Unmatched in B: {len(unmatchedB)}, max |ev|={max(abs(e) for e in unmatchedB):.5f}")

# 2. Compute Hankel singular values for A, B, and Joint!
def hankel_sv(A, B, C, label):
    P = solve_discrete_lyapunov(A, B @ B.T)
    Q = solve_discrete_lyapunov(A.T, C.T @ C)
    # Symmetrize
    P = 0.5 * (P + P.T)
    Q = 0.5 * (Q + Q.T)
    # Check eigenvalues of P, Q
    ep = np.linalg.eigvalsh(P)
    eq = np.linalg.eigvalsh(Q)
    # Use eigendecomposition for numerical stability if PSD
    ep_pos = np.maximum(ep, 0)
    eq_pos = np.maximum(eq, 0)
    Up = np.linalg.eigh(P)[1]
    Uq = np.linalg.eigh(Q)[1]
    Rp = Up @ np.diag(np.sqrt(ep_pos))  # P = Rp @ Rp.T
    Rq = Uq @ np.diag(np.sqrt(eq_pos))  # Q = Rq @ Rq.T
    hsv = svd(Rq.T @ Rp, compute_uv=False)
    print(f"\n=== Hankel SVs: {label} (dim={A.shape[0]}) ===")
    print(f"  min eig(P)={ep.min():.3e}, min eig(Q)={eq.min():.3e}")
    print(f"  HSV[0:20]:  {np.round(hsv[:20], 5)}")
    print(f"  HSV[20:40]: {np.round(hsv[20:40], 5)}")
    if len(hsv) > 40:
        print(f"  HSV[40:60]: {np.round(hsv[40:60], 5)}")
    return P, Q, hsv

# Without d_L
hankel_sv(sA['A'], sA['B'], sA['C'], "A_L (B only)")
hankel_sv(sB['A'], sB['B'], sB['C'], "B_L (B only)")

# With d_L appended as 9th input
BA_aug = np.hstack([sA['B'], sA['d_L'][:, None]])
BB_aug = np.hstack([sB['B'], sB['d_L'][:, None]])
hankel_sv(sA['A'], BA_aug, sA['C'], "A_L (B + d_L)")
hankel_sv(sB['A'], BB_aug, sB['C'], "B_L (B + d_L)")

# Joint system: block diag A, stacked B, block diag C
nA, nB = sA['A'].shape[0], sB['A'].shape[0]
A_J = np.block([[sA['A'], np.zeros((nA, nB))], [np.zeros((nB, nA)), sB['A']]])
B_J = np.vstack([sA['B'], sB['B']])
B_J_aug = np.vstack([BA_aug, BB_aug])
C_J = np.block([[sA['C'], np.zeros((sA['C'].shape[0], nB))],
                [np.zeros((sB['C'].shape[0], nA)), sB['C']]])

hankel_sv(A_J, B_J, C_J, "JOINT L (B only)")
hankel_sv(A_J, B_J_aug, C_J, "JOINT L (B + d_L)")

# 3. Also check if each mode of A_LL is controllable/observable!
print("\n=== Per-eigenvalue controllability & observability in A_L and B_L ===")
for name, s in [('A', sA), ('B', sB)]:
    vals, vecs = np.linalg.eig(s['A'])
    vecs_inv = np.linalg.inv(vecs)
    # In modal coords: B_m = vecs_inv @ B, C_m = C @ vecs, d_m = vecs_inv @ d
    B_m = vecs_inv @ s['B']
    d_m = vecs_inv @ s['d_L']
    C_m = s['C'] @ vecs
    # Mode contribution proxy: ||C_m[:,k]|| * ||B_m[k,:]|| / (1 - |val_k|)
    score = np.linalg.norm(C_m, axis=0) * np.linalg.norm(B_m, axis=1) / (1.0 - np.abs(vals))
    score_d = np.linalg.norm(C_m, axis=0) * np.abs(d_m) / (1.0 - np.abs(vals))
    order = np.argsort(-score)
    print(f"  {name} top-24 modes by ||C_k||*||B_k||/(1-|lam|):")
    for idx in order[:24]:
        print(f"    lam={vals[idx].real:+.5f}{vals[idx].imag:+.5f}j (|.|={abs(vals[idx]):.5f}) "
              f"||B||={np.linalg.norm(B_m[idx]):.4e} |d|={abs(d_m[idx]):.3e} ||C||={np.linalg.norm(C_m[:,idx]):.2f} "
              f"scoreB={score[idx]:.4f} scoreD={score_d[idx]:.4f}")

# 4. Quick check on N_A vs N_B similarity (input weights & biases)
print("\n=== Check N_A (16) vs N_B (14) similarity ===")
featA = np.hstack([sA['W_ir_N'], sA['W_iz_N'], sA['W_in_N'],
                   sA['b_r_N'][:,None], sA['b_z_N'][:,None], sA['b_in_N'][:,None], sA['b_hn_N'][:,None]])
featB = np.hstack([sB['W_ir_N'], sB['W_iz_N'], sB['W_in_N'],
                   sB['b_r_N'][:,None], sB['b_z_N'][:,None], sB['b_in_N'][:,None], sB['b_hn_N'][:,None]])
# Cosine similarity (note sign flip of h_N flips W_in, b_in, b_hn but not r, z)
featA_rz = np.hstack([sA['W_ir_N'], sA['W_iz_N'], sA['b_r_N'][:,None], sA['b_z_N'][:,None]])
featB_rz = np.hstack([sB['W_ir_N'], sB['W_iz_N'], sB['b_r_N'][:,None], sB['b_z_N'][:,None]])
nA_rz = featA_rz / np.linalg.norm(featA_rz, axis=1, keepdims=True)
nB_rz = featB_rz / np.linalg.norm(featB_rz, axis=1, keepdims=True)
cos_rz = nA_rz @ nB_rz.T
print("Max cosine sim between N_A and N_B on (W_ir, W_iz, b_r, b_z):", cos_rz.max())
print("Top 10 pairs (iA, iB, cos_rz):")
flat_idx = np.argsort(-cos_rz.ravel())[:10]
for fi in flat_idx:
    i, j = divmod(fi, cos_rz.shape[1])
    print(f"  N_A[{i}](u={sA['N'][i]}) - N_B[{j}](u={sB['N'][j]}): cos_rz={cos_rz[i,j]:.4f}")
```

> **Reviewer note on this step (code): allowed.** Eigenvalues, Gramians and Hankel singular values are weight-only computations.

**Test harness** (ran the program)

~~~~text
=== Eigenvalue matching between A_LL(A) and A_LL(B) ===
Matched eigenvalues (<1e-4): 15
  +0.984966+0.000000j  (diff=5.55e-16, |ev|=0.984966)
  +0.931552+0.000000j  (diff=8.88e-16, |ev|=0.931552)
  +0.919644+0.114153j  (diff=4.79e-15, |ev|=0.926702)
  +0.919644-0.114153j  (diff=4.79e-15, |ev|=0.926702)
  +0.890413+0.000000j  (diff=0.00e+00, |ev|=0.890413)
  +0.801754+0.003687j  (diff=1.65e-15, |ev|=0.801763)
  +0.801754-0.003687j  (diff=1.65e-15, |ev|=0.801763)
  +0.795792+0.042650j  (diff=8.53e-16, |ev|=0.796934)
  +0.795792-0.042650j  (diff=8.53e-16, |ev|=0.796934)
  +0.772150+0.000000j  (diff=3.44e-15, |ev|=0.772150)
  +0.740339+0.008094j  (diff=2.36e-16, |ev|=0.740383)
  +0.740339-0.008094j  (diff=2.36e-16, |ev|=0.740383)
  +0.689157+0.000000j  (diff=3.33e-16, |ev|=0.689157)
  +0.634886+0.000000j  (diff=1.22e-15, |ev|=0.634886)
  +0.500264+0.000000j  (diff=2.33e-15, |ev|=0.500264)
Unmatched in A: 33, max |ev|=0.77922
Unmatched in B: 35, max |ev|=0.66106

=== Hankel SVs: A_L (B only) (dim=48) ===
  min eig(P)=-1.534e-19, min eig(Q)=7.130e+03
  HSV[0:20]:  [41.57274 17.65427  5.52683  3.3168   2.63902  2.44174  1.90977  1.49063
  1.27481  0.70956  0.56091  0.42254  0.3698   0.31008  0.13941  0.
  0.       0.       0.       0.     ]
  HSV[20:40]: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  HSV[40:60]: [0. 0. 0. 0. 0. 0. 0. 0.]

=== Hankel SVs: B_L (B only) (dim=50) ===
  min eig(P)=-2.476e-19, min eig(Q)=3.280e+03
  HSV[0:20]:  [8.7568  7.65707 5.70201 5.1207  3.98685 3.06762 1.55913 1.25936 1.12568
 0.74411 0.59117 0.46344 0.39454 0.3074  0.10336 0.      0.      0.
 0.      0.     ]
  HSV[20:40]: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  HSV[40:60]: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]

=== Hankel SVs: A_L (B + d_L) (dim=48) ===
  min eig(P)=-2.304e-19, min eig(Q)=7.130e+03
  HSV[0:20]:  [41.58944 17.65983  5.52718  3.3172   2.6523   2.44515  1.91785  1.49933
  1.27767  0.8536   0.70782  0.42884  0.37674  0.34409  0.16384  0.
  0.       0.       0.       0.     ]
  HSV[20:40]: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  HSV[40:60]: [0. 0. 0. 0. 0. 0. 0. 0.]

=== Hankel SVs: B_L (B + d_L) (dim=50) ===
  min eig(P)=-2.696e-19, min eig(Q)=3.280e+03
  HSV[0:20]:  [8.75688 7.66118 5.70352 5.13524 3.98702 3.06907 1.56327 1.27427 1.13935
 1.02733 0.64604 0.46881 0.41202 0.32981 0.12237 0.      0.      0.
 0.      0.     ]
  HSV[20:40]: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  HSV[40:60]: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]

=== Hankel SVs: JOINT L (B only) (dim=98) ===
  min eig(P)=-4.320e-19, min eig(Q)=3.280e+03
  HSV[0:20]:  [42.18214 18.80632  9.46971  6.26266  4.82313  4.54106  3.45588  2.17453
  1.91586  1.0529   0.89127  0.6707   0.65718  0.49709  0.18143  0.
  0.       0.       0.       0.     ]
  HSV[20:40]: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  HSV[40:60]: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]

=== Hankel SVs: JOINT L
... [6657 more characters in messages.jsonl]
~~~~

### Step 4: Gemini 4 Neon

Both `L_A` (48 units) and `L_B` (50 units) have **exactly 15 nonzero Hankel singular values** (all remaining 33 and 35 modes have `||B|| ~ 1e-16` and are uncontrollable decoy modes), and the **joint** 98-unit LTI system `[L_A; L_B]` ALSO has **exactly 15 nonzero Hankel singular values**, with the exact same 15 eigenvalues matched to ~1e-15.

This gives 15 shared linear units + 16 nonlinear units in `A` + 14 nonlinear units in `B` = **45 units**, just 1 over our 44-unit budget. Next, I will extract the exact shared 15-dimensional LTI coordinates, verify the exact alignment between `L_A` and `L_B`, bound the `tanh` nonlinearity error in `L_A`/`L_B`, and inspect `N_A` and `N_B` in the shared LTI coordinates to see whether any nonlinear units are shared, redundant, or prunable, versus how much error truncating the 15-dim LTI system to 14 dimensions would introduce.

```python
# WHY: Align the 15-dim controllable LTI subspaces of L_A and L_B to verify exact equivalence, bound L_A/L_B pre-activations, inspect N_A and N_B in shared coordinates, and compute LTI truncation errors.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd, schur

def extract_all(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
    H = W_hh.shape[1]

    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]

    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]
    N = np.where(in_rz > 0)[0]

    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    d_L = (1 - z_L) * (b_in[L] + r_L * b_hn[L])
    A_mat = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_mat = np.diag(1 - z_L) @ W_in[L]

    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L,
        'A': A_mat, 'B': B_mat,
        'W_in_L': W_in[L], 'W_hn_LL': W_hn[np.ix_(L, L)],
        'b_in_L': b_in[L], 'b_hn_L': b_hn[L],
        'C_V': V[:, L], 'C_r': W_hr[np.ix_(N, L)], 'C_z': W_hz[np.ix_(N, L)], 'C_n': W_hn[np.ix_(N, L)],
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_r_N': b_ir[N] + b_hr[N], 'b_z_N': b_iz[N] + b_hz[N], 'b_in_N': b_in[N], 'b_hn_N': b_hn[N],
        'V_N': V[:, N], 'c': c
    }

sA = extract_all('A')
sB = extract_all('B')

# 1. Extract the 15-dim controllable subspace of L_A and L_B via controllability Gramian P
def get_controllable_basis(s):
    B_aug = np.hstack([s['B'], s['d_L'][:, None]])
    P = solve_discrete_lyapunov(s['A'], B_aug @ B_aug.T)
    P = 0.5 * (P + P.T)
    evals, evecs = np.linalg.eigh(P)
    order = np.argsort(-evals)
    evals, evecs = evals[order], evecs[:, order]
    print(f"  P evals 12..19: {evals[12:19]}")
    U = evecs[:, :15]  # orthonormal basis of controllable subspace (|L| x 15)
    # Verify invariance: (I - U U^T) A U should be 0, (I - U U^T) B_aug should be 0
    inv_err_A = np.linalg.norm((np.eye(len(s['L'])) - U @ U.T) @ s['A'] @ U)
    inv_err_B = np.linalg.norm((np.eye(len(s['L'])) - U @ U.T) @ B_aug)
    print(f"  Invariance err A={inv_err_A:.3e}, B_aug={inv_err_B:.3e}")
    A15 = U.T @ s['A'] @ U
    B15 = U.T @ s['B']
    d15 = U.T @ s['d_L']
    return U, A15, B15, d15

print("=== Controllable subspaces ===")
UA, AA15, BA15, dA15 = get_controllable_basis(sA)
UB, AB15, BB15, dB15 = get_controllable_basis(sB)

# Find exact similarity transform T such that h_B15 = T @ h_A15 (for all inputs!)
# Using Krylov matrices K_A = [B_A, A_A B_A, ..., A_A^14 B_A], K_B = [B_B, A_B B_B, ...]
def krylov(A, B, steps=20):
    cols = []
    cur = B.copy()
    for _ in range(steps):
        cols.append(cur)
        cur = A @ cur
    return np.hstack(cols)

KA = krylov(AA15, np.hstack([BA15, dA15[:, None]]), 20)
KB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20)
# Solve T @ KA = KB => T = KB @ pinv(KA)
T_AtoB = KB @ np.linalg.pinv(KA)
print("\n=== Exact similarity T (h_B15 = T @ h_A15) ===")
print("  ||T A_A15 - A_B15 T||:", np.linalg.norm(T_AtoB @ AA15 - AB15 @ T_AtoB))
print("  ||T B_A15 - B_B15||:  ", np.linalg.norm(T_AtoB @ BA15 - BB15))
print("  ||T d_A15 - d_B15||:  ", np.linalg.norm(T_AtoB @ dA15 - dB15))
print("  cond(T):", np.linalg.cond(T_AtoB), "sv(T):", np.round(svd(T_AtoB, compute_uv=False), 4))

# 2. Bound max |u_n(t)| for every unit in L_A and L_B over |x_t| <= 1 (exact L1 impulse response bound!)
print("\n=== Exact worst-case |u_n| bound in L_A and L_B over |x_t|<=1 ===")
for name, s in [('A', sA), ('B', sB)]:
    # h_L(t) = sum_{k=0}^{t-1} A^k (B x_{t-k} + d)
    # u_n(t) = W_in x_t + r_L * (W_hn h_L(t-1) + b_hn) + b_in
    #        = W_in x_t + (b_in + r_L b_hn) + diag(r_L) W_hn sum_{k=0}^{t-2} A^k (B x_{t-1-k} + d)
    # Worst-case |u_n| for T=256:
    # sum_k |M_k| @ 1 + |bias_total|
    nL = len(s['L'])
    M_h = np.diag(s['r_L']) @ s['W_hn_LL']
    eff_b = s['b_in_L'] + s['r_L'] * s['b_hn_L']
    abs_sum_x = np.sum(np.abs(s['W_in_L']), axis=1)
    bias_sum = eff_b.copy()
    Ak = np.eye(nL)
    h_abs_sum_x = np.zeros(nL)
    h_bias_sum = np.zeros(nL)
    for k in range(256):
        AkB = Ak @ s['B']
        Akd = Ak @ s['d_L']
        h_abs_sum_x += np.sum(np.abs(AkB), axis=1)
        h_bias_sum += Akd
        if k < 255:
            abs_sum_x += np.sum(np.abs(M_h @ AkB), axis=1)
            bias_sum += M_h @ Akd
        Ak = Ak @ s['A']
    u_bound = abs_sum_x + np.abs(bias_sum)
    h_bound = h_abs_sum_x + np.abs(h_bias_sum)
    print(f"  {name}: max worst-case |u_n| = {u_bound.max():.5f}, median = {np.median(u_bound):.5f}, "
          f"max |u_n|^3/3 = {(u_bound.max()**3)/3:.3e}")
    print(f"  {name}: max worst-case |h_L| = {h_bound.max():.5f}, median = {np.median(h_bound):.5f}")

# 3. Inspect N_A and N_B in detail (and in shared L15 coords!)
# Map C_B into A15 coords: C_B_in_A15 = C_B @ UB @ T_AtoB
print("\n=== Detailed inspection of N_A (16) and N_B (14) ===")
for name, s, U_to_shared in [('A', sA, UA), ('B', sB, UB @ T_AtoB)]:
    print(f"\n--- {name} Nonlinear units (|N|={len(s['N'])}) ---")
    Cr15 = s['C_r'] @ U_to_shared
    Cz15 = s['C_z'] @ U_to_shared
    Cn15 = s['C_n'] @ U_to_shared
    CV15 = s['C_V'] @ U_to_shared
    print(f"  ||CV15||={np.linalg.norm(CV15):.4f}, ||V_N||={np.linalg.norm(s['V_N']):.4f}")
    # Inspect each unit of N
    print("  i  u  | ||V_N|| ||W_NN_out|| | ||Wir|| ||Wiz|| ||Win|| | ||Cr15|| ||Cz15|| ||Cn15|| | ||WhrNN|| ||WhzNN|| ||WhnNN|| |   b_r    b_z   b_in   b_hn")
    for i, u in enumerate(s['N']):
        wnn_out = np.sqrt(np.linalg.norm(s['W_hr_NN'][:,i])**2 + np.linalg.norm(s['W_hz_NN'][:,i])**2 + np.linalg.norm(s['W_hn_NN'][:,i])**2)
        print(f"  {i:2d} {u:2d} | {np.linalg.norm(s['V_N'][:,i]):7.3f} {wnn_out:10.3f} | "
              f"{np.linalg.norm(s['W_ir_N'][i]):7.3f} {np.linalg.norm(s['W_iz_N'][i]):7.3f} {np.linalg.norm(s['W_in_N'][i]):7.3f} | "
              f"{np.linalg.norm(Cr15[i]):8.2f} {np.linalg.norm(Cz15[i]):8.2f} {np.linalg.norm(Cn15[i]):8.2f} | "
              f"{np.linalg.norm(s['W_hr_NN'][i]):9.3f} {np.linalg.norm(s['W_hz_NN'][i]):9.3f} {np.linalg.norm(s['W_hn_NN'][i]):9.3f} | "
              f"{s['b_r_N'][i]:+6.2f} {s['b_z_N'][i]:+6.2f} {s['b_in_N'][i]:+6.2f} {s['b_hn_N'][i]:+6.2f}")

    # Check sparsity / structure of W_h*[N, N]
    for gname, M in [('W_hr_NN', s['W_hr_NN']), ('W_hz_NN', s['W_hz_NN']), ('W_hn_NN', s['W_hn_NN'])]:
        print(f"  {gname}: sv={np.round(svd(M, compute_uv=False), 3)}")

# 4. Compare N_A and N_B in shared 15-dim LTI coordinates (with normalized L15 state using P_A15^{1/2})!
B_aug_A = np.hstack([BA15, dA15[:, None]])
P15 = solve_discrete_lyapunov(AA15, B_aug_A @ B_aug_A.T)
P15 = 0.5 * (P15 + P15.T)
ep, Up = np.linalg.eigh(P15)
S15 = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))  # scale so white-input state cov = I

def unit_features_shared(s, U_to_shared):
    # Normalize L-readout by S15 so it's in same scale as x!
    Cr = s['C_r'] @ U_to_shared @ S15
    Cz = s['C_z'] @ U_to_shared @ S15
    Cn = s['C_n'] @ U_to_shared @ S15
    # Stack (r, z) features which are invariant to sign of h_N
    Frz = np.hstack([s['W_ir_N'], Cr, s['b_r_N'][:,None], s['W_iz_N'], Cz, s['b_z_N'][:,None]])
    Fn = np.hstack([s['W_in_N'], Cn, s['b_in_N'][:,None], s['b_hn_N'][:,None]])
    return Frz, Fn

FrzA, FnA = unit_features_shared(sA, UA)
FrzB, FnB = unit_features_shared(sB, UB @ T_AtoB)

# Cosine similarity matrix on Frz and |Fn|
nFrzA = FrzA / np.linalg.norm(FrzA, axis=1, keepdims=True)
nFrzB = FrzB / np.linalg.norm(FrzB, axis=1, keepdims=True)
nFnA = FnA / np.linalg.norm(FnA, axis=1, keepdims=True)
nFnB = FnB / np.linalg.norm(FnB, axis=1, keepdims=True)
sim_rz = nFrzA @ nFrzB.T
sim_n = np.abs(nFnA @ nFnB.T)
print("\n=== N_A vs N_B similarity in SHARED L15 coordinates ===")
print(f"  max sim_rz = {sim_rz.max():.4f}, max sim_n = {sim_n.max():.4f}, max (sim_rz+sim_n)/2 = {((sim_rz+sim_n)/2).max():.4f}")
comb = (sim_rz + sim_n) / 2
for fi in np.argsort(-comb.ravel())[:12]:
    i, j = divmod(fi, comb.shape[1])
    print(f"  N_A[{i:2d}](u={sA['N'][i]:2d}) vs N_B[{j:2d}](u={sB['N'][j]:2d}): sim_rz={sim_rz[i,j]:+.4f}, sim_n={sim_n[i,j]:.4f}")

# Also check WITHIN N_A and WITHIN N_B for duplicate/correlated units!
simA_rz = nFrzA @ nFrzA.T - np.eye(len(sA['N'])) * 2
simA_n = np.abs(nFnA @ nFnA.T) - np.eye(len(sA['N'])) * 2
simB_rz = nFrzB @ nFrzB.T - np.eye(len(sB['N'])) * 2
simB_n = np.abs(nFnB @ nFnB.T) - np.eye(len(sB['N'])) * 2
print(f"  Within N_A max (sim_rz+sim_n)/2 = {((simA_rz+simA_n)/2).max():.4f}")
print(f"  Within N_B max (sim_rz+sim_n)/2 = {((simB_rz+simB_n)/2).max():.4f}")
```

> **Reviewer note on this step (code): allowed.** Krylov similarity is weight-only, and the |u_n| bound is a worst-case bound over the whole input domain |x|<=1.

**Test harness** (ran the program)

~~~~text
=== Controllable subspaces ===
  P evals 12..19: [1.30325514e-06 7.60073371e-07 7.02987714e-08 1.49659943e-19
 1.13947642e-19 1.01122328e-19 8.34150191e-20]
  Invariance err A=4.994e-13, B_aug=9.346e-17
  P evals 12..19: [1.84497375e-06 1.51671560e-06 2.49769167e-07 2.18039852e-19
 1.88158694e-19 1.51492832e-19 1.14841316e-19]
  Invariance err A=3.698e-13, B_aug=1.179e-16

=== Exact similarity T (h_B15 = T @ h_A15) ===
  ||T A_A15 - A_B15 T||: 1.4674359565195565e-13
  ||T B_A15 - B_B15||:   1.721545519858533e-16
  ||T d_A15 - d_B15||:   2.314544377533655e-17
  cond(T): 5.6058725763113335 sv(T): [3.0078 2.4436 2.1387 1.7826 1.6356 1.5919 1.3582 1.1272 1.0323 0.9265
 0.8978 0.8035 0.6983 0.6114 0.5366]

=== Exact worst-case |u_n| bound in L_A and L_B over |x_t|<=1 ===
  A: max worst-case |u_n| = 0.15886, median = 0.05093, max |u_n|^3/3 = 1.336e-03
  A: max worst-case |h_L| = 0.15479, median = 0.04963
  B: max worst-case |u_n| = 0.12976, median = 0.07096, max |u_n|^3/3 = 7.282e-04
  B: max worst-case |h_L| = 0.11945, median = 0.06924

=== Detailed inspection of N_A (16) and N_B (14) ===

--- A Nonlinear units (|N|=16) ---
  ||CV15||=280.5413, ||V_N||=3.1448
  i  u  | ||V_N|| ||W_NN_out|| | ||Wir|| ||Wiz|| ||Win|| | ||Cr15|| ||Cz15|| ||Cn15|| | ||WhrNN|| ||WhzNN|| ||WhnNN|| |   b_r    b_z   b_in   b_hn
   0  1 |   0.865      1.941 |   0.854   1.498   1.103 |   155.57   246.71   173.19 |     1.686     1.417     0.732 |  +0.29  -1.37  +0.29  +0.42
   1  7 |   0.573      2.639 |   0.912   0.928   0.672 |   149.55   501.33   161.68 |     1.362     2.233     1.583 |  +0.10  +0.87  -0.06  +0.37
   2 10 |   0.660      2.693 |   1.146   0.631   1.041 |   144.20   172.45   246.55 |     0.842     1.490     1.006 |  -0.40  -0.36  -0.18  -0.04
   3 15 |   0.969      3.027 |   1.546   0.939   0.419 |   221.82   180.79   288.48 |     2.145     2.074     1.424 |  +0.08  +1.66  -0.33  -0.07
   4 17 |   0.661      1.925 |   1.249   0.762   0.662 |   137.97   244.01   151.47 |     1.086     1.596     0.868 |  -1.18  -0.65  -0.24  -0.36
   5 18 |   1.247      2.026 |   1.848   1.636   0.766 |   115.14   221.98   266.81 |     0.935     2.053     0.986 |  -0.86  -1.38  +0.07  -0.44
   6 20 |   0.690      2.525 |   1.555   2.534   1.085 |   128.69   192.68   139.45 |     0.769     1.845     1.491 |  -0.08  +0.37  -0.08  +0.23
   7 33 |   0.822      1.786 |   1.646   1.260   0.676 |   110.17   277.62   134.12 |     1.361     1.399     0.672 |  -1.12  -0.30  +0.09  +0.08
   8 36 |   0.912      2.436 |   1.288   1.266   0.874 |   115.85   205.72   168.52 |     0.857     1.618     1.076 |  -0.03  +0.12  +0.51  +0.01
   9 38 |   0.695      2.283 |   0.961   0.706   0.848 |   157.71   150.30   154.40 |     0.991     1.191     0.948 |  -0.23  -0.57  +0.04  -0.37
  10 45 |   0.330      2.549 |   1.390   1.278   0.372 |   313.84   418.65   168.00 |     1.874     1.791     1.228 |  -0.66  +0.01  -0.05  +0.40
  11 46 |   0.788      2.125 |   1.402   1.736   1.036 |   249.67   257.34
... [4609 more characters in messages.jsonl]
~~~~

### Step 5: Gemini 4 Neon

The exact similarity transform `T` confirms that the 15-dimensional controllable LTI subspaces of `L_A` and `L_B` are identical to machine precision (`~1e-13` on `A`, `~1e-16` on `B` and `d`). Meanwhile, comparing `N_A` (16 units) and `N_B` (14 units) in shared coordinates shows no exact duplicate nonlinear units (`max cos_rz = 0.63`).

Since 15 shared linear units + 16 `N_A` + 14 `N_B` = 45 units (1 over our 44-unit budget), I will next:
1. Compute the exact analytical input-law autocorrelation `R_x(tau)` and use it to evaluate the exact analytical error of reducing the 15-dim LTI system to 14 dimensions (both unweighted and input-weighted).
2. Inspect the internal structure of `N_A` and `N_B` (weights, bias regimes, per-unit output impact, and rank structure) to see whether any nonlinear unit is redundant or prunable compared to truncating 1 LTI dimension.

```python
# WHY: Compute exact analytical LTI error of 15->14 reduction (unweighted and under the exact analytical input-law autocorrelation) and inspect N_A and N_B for any prunable/redundant units or shared structure.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd

def extract_all(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
    H = W_hh.shape[1]
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]
    N = np.where(in_rz > 0)[0]
    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    d_L = (1 - z_L) * (b_in[L] + r_L * b_hn[L])
    A_mat = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_mat = np.diag(1 - z_L) @ W_in[L]
    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L,
        'A': A_mat, 'B': B_mat,
        'C_V': V[:, L], 'C_r': W_hr[np.ix_(N, L)], 'C_z': W_hz[np.ix_(N, L)], 'C_n': W_hn[np.ix_(N, L)],
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_r_N': b_ir[N] + b_hr[N], 'b_z_N': b_iz[N] + b_hz[N], 'b_in_N': b_in[N], 'b_hn_N': b_hn[N],
        'V_N': V[:, N], 'c': c
    }

sA = extract_all('A')
sB = extract_all('B')

# Controllable 15-dim bases
def get_ctrl15(s):
    B_aug = np.hstack([s['B'], s['d_L'][:, None]])
    P = solve_discrete_lyapunov(s['A'], B_aug @ B_aug.T)
    P = 0.5 * (P + P.T)
    ev, U = np.linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:15]]
    return U, U.T @ s['A'] @ U, U.T @ s['B'], U.T @ s['d_L']

UA, A15, B15, d15 = get_ctrl15(sA)
UB, AB15, BB15, dB15 = get_ctrl15(sB)

def krylov(A, B, steps=20):
    cols, cur = [], B.copy()
    for _ in range(steps):
        cols.append(cur); cur = A @ cur
    return np.hstack(cols)

T_AtoB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20) @ np.linalg.pinv(krylov(A15, np.hstack([B15, d15[:, None]]), 20))

# All readouts in the shared 15-dim coordinates (A15 basis)
CV_A = sA['C_V'] @ UA              # (4, 15)
Cr_A = sA['C_r'] @ UA              # (16, 15)
Cz_A = sA['C_z'] @ UA              # (16, 15)
Cn_A = sA['C_n'] @ UA              # (16, 15)

U_B_in_A = UB @ T_AtoB
CV_B = sB['C_V'] @ U_B_in_A        # (4, 15)
Cr_B = sB['C_r'] @ U_B_in_A        # (14, 15)
Cz_B = sB['C_z'] @ U_B_in_A        # (14, 15)
Cn_B = sB['C_n'] @ U_B_in_A        # (14, 15)

# 1. Analytical input-law covariance and autocorrelation R_x(tau) for stationary process (exact!)
# Channels 0,1,2: renewal process with segment length L ~ Uniform{8..48}, E[L] = 28.
# Value v uniform on {-64/64 .. 64/64} (129 values): E[v]=0, Var(v) = (1/129) * sum_{k=-64}^{64} (k/64)^2
vals_129 = np.arange(-64, 65) / 64.0
var_012 = np.mean(vals_129**2)
# Exact probability that two steps separated by lag tau >= 0 are in the SAME segment (stationary renewal):
# Remaining life distribution: P(R > tau) = (1/E[L]) * sum_{l=tau+1}^{48} P(L >= l)
L_vals = np.arange(8, 49)
E_L = np.mean(L_vals)
p_same_012 = np.zeros(256)
for tau in range(256):
    # P(L >= l) for l = 1..48; stationary prob remaining lifetime > tau is sum_{l=tau+1}^48 P(L >= l) / E[L]
    # Wait: if tau=0, same segment prob = 1. In general, same segment iff remaining life >= tau+1
    # Check: sum_{l=1}^48 P(L >= l) = E[L], so for tau=0, prob = 1.
    p_same_012[tau] = np.sum([np.mean(L_vals >= l) for l in range(tau + 1, 49)]) / E_L

# Channels 3,4,5: a uniform on {16/64 .. 64/64} (49 values). Given a=m/64, x_t iid uniform on {-m/64..m/64}.
# Var(x_t | m) = m*(m+1)/(3*64^2).
m_vals = np.arange(16, 65)
var_345 = np.mean(m_vals * (m_vals + 1) / (3.0 * 64.0**2))

# Channels 6,7: Markov chain!
# States: IDLE (0), PULSE_REM1, PULSE_REM2, PULSE_REM3.
# Actually let's compute exact stationary distribution & autocorrelation of (x6, x7)
# At IDLE, stays IDLE w.p. 23/24; starts pulse w.p. 1/24 with length 1, 2, or 3 equally likely (1/3 each).
# Mean cycle length = 24 (wait: geometric waiting time before pulse has mean 23? No: at each idle step, starts pulse w.p. p=1/24,
# so mean idle run before pulse is (1-p)/p = 23? Wait: if pulse finishes at step t, step t+1 is "no pulse in progress", so starts w.p. 1/24 immediately!
# Thus mean idle steps between pulses = (1 - 1/24) / (1/24) = 23, mean pulse length = 2, total cycle = 25!
# Let's verify via exact 4-state Markov transition matrix:
# State 0: idle (outputs 0,0)
# State 1: pulse with 0 more steps left (last step of pulse) -> goes to state 0? NO! At next step no pulse is in progress, so from state 1 next step starts new pulse w.p. 1/24 or idle w.p. 23/24!
# Wait: let's track "remaining steps AFTER current step":
# Wait: when no pulse is in progress at step t: w.p. 1/24 a pulse starts AT step t, lasting L in {1,2,3} steps (t .. t+L-1).
# So let state at step t be r_rem = remaining steps including step t:
# r_rem = 0 (idle at t)
# r_rem = 1 (pulse at t, ends at t)
# r_rem = 2 (pulse at t, continues at t+1)
# r_rem = 3 (pulse at t, continues at t+1, t+2)
# Transitions from t to t+1:
# From 0 or 1: next step has no pulse in progress -> 0 w.p. 23/24, 1 w.p. 1/72, 2 w.p. 1/72, 3 w.p. 1/72
# From 2: -> 1 w.p. 1
# From 3: -> 2 w.p. 1
P_mc = np.array([
    [23/24, 1/72, 1/72, 1/72],
    [23/24, 1/72, 1/72, 1/72],
    [0.0,   1.0,  0.0,  0.0],
    [0.0,   0.0,  1.0,  0.0],
])
# Stationary distribution pi @ P_mc = pi
evals_mc, evecs_mc = np.linalg.eig(P_mc.T)
pi = np.real(evecs_mc[:, np.argmin(np.abs(evals_mc - 1.0))])
pi /= pi.sum()
# During a pulse, a is uniform on multiples of 1/64 with 1/2 <= |a| <= 1 -> k in {32..64} union {-64..-32}
a_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
Ea2 = np.mean(a_vals**2)
# Channel 6 holds a; Channel 7 holds a (1/2), -a (1/4), 0 (1/4) -> E[x6^2]=Ea2, E[x7^2]=0.75*Ea2, E[x6 x7]=0.25*Ea2
# Same-pulse prob at lag tau:
# tau=0: P(in pulse) = pi[1]+pi[2]+pi[3]
# tau=1: same pulse iff state at t is 2 or 3 -> pi[2]+pi[3]
# tau=2: same pulse iff state at t is 3 -> pi[3]
# tau>=3: 0 (independent pulses have E[a]=0)
p_same_67 = np.zeros(256)
p_same_67[0] = pi[1] + pi[2] + pi[3]
p_same_67[1] = pi[2] + pi[3]
p_same_67[2] = pi[3]
cov_67_pulse = np.array([[Ea2, 0.25*Ea2], [0.25*Ea2, 0.75*Ea2]])

print("=== Exact analytical input-law variances & correlations ===")
print(f"  ch 0,1,2: var={var_012:.5f}, p_same[0..5]={np.round(p_same_012[:6], 4)}")
print(f"  ch 3,4,5: var={var_345:.5f}")
print(f"  ch 6,7:   pi={np.round(pi, 5)}, P(pulse)={p_same_67[0]:.5f}, Ea2={Ea2:.5f}, var6={p_same_67[0]*Ea2:.5f}, var7={p_same_67[0]*0.75*Ea2:.5f}, cov67={p_same_67[0]*0.25*Ea2:.5f}")

# Build exact R_x[tau] (8x8) for tau=0..255
Rx = np.zeros((256, 8, 8))
for tau in range(256):
    for ch in [0, 1, 2]:
        Rx[tau, ch, ch] = var_012 * p_same_012[tau]
    if tau == 0:
        for ch in [3, 4, 5]:
            Rx[tau, ch, ch] = var_345
    Rx[tau, 6:8, 6:8] = p_same_67[tau] * cov_67_pulse

# Compute exact steady-state state covariance Sigma_h of 15-dim LTI system h(t) = sum_{k>=0} A^k B x_{t-k}
# Sigma_h = sum_{k=0}^K sum_{l=0}^K A^k B R_x(|k-l|) B^T (A^T)^l
# Note: since max |eig(A)| = 0.985, 0.985^300 = 0.01, let's compute exact time-averaged covariance over t=1..256 (and t=193..256)!
# Wait: for finite t, h(t) = sum_{k=0}^{t-1} A^k B x_{t-k} + h_d(t)
# Note: for ch 0,1,2, at t=1 a new segment starts, so using stationary R_x is very close (and exact for steady state / F_j).
# Let's compute exact steady-state Sigma_h using M=400 lags:
M_lag = 400
AkB = np.zeros((M_lag, 15, 8))
Ak = np.eye(15)
for k in range(M_lag):
    AkB[k] = Ak @ B15
    Ak = Ak @ A15

# Sigma_x_part = sum_{k,l} AkB[k] Rx[|k-l|] AkB[l]^T (Rx[tau]=0 for tau>=49)
Sigma_h = np.zeros((15, 15))
for k in range(M_lag):
    for l in range(max(0, k - 48), min(M_lag, k + 49)):
        Sigma_h += AkB[k] @ Rx[abs(k - l)] @ AkB[l].T
Sigma_h = 0.5 * (Sigma_h + Sigma_h.T)

# Also mean state h_mean = (I - A15)^{-1} d15
h_mean = np.linalg.solve(np.eye(15) - A15, d15)
Sigma_h_tot = Sigma_h + np.outer(h_mean, h_mean)

print("\n=== Exact RMS magnitudes in 15-dim LTI system under input law ===")
for label, C in [('CV_A (V_A h_L)', CV_A), ('CV_B (V_B h_L)', CV_B),
                 ('Cr_A', Cr_A), ('Cz_A', Cz_A), ('Cn_A', Cn_A),
                 ('Cr_B', Cr_B), ('Cz_B', Cz_B), ('Cn_B', Cn_B)]:
    var_tot = np.trace(C @ Sigma_h @ C.T)
    mean_norm = np.linalg.norm(C @ h_mean)
    rms_per_row = np.sqrt(np.diag(C @ Sigma_h @ C.T))
    print(f"  {label:15s}: sqrt(tr(C Sig C^T))={np.sqrt(var_tot):.4f}, ||C h_mean||={mean_norm:.4f}, "
          f"per-unit rms=[{rms_per_row.min():.3f}, {rms_per_row.max():.3f}]")

# Also check RMS of u_n in L_A and L_B under input law!
for name, s, U_in_A in [('A', sA, UA), ('B', sB, U_B_in_A)]:
    # h_L = U_in_A @ h_15
    # u_n(t) = W_in_L x_t + r_L * W_hn_LL h_L(t-1) + eff_b
    # Approx variance of h_L:
    Sig_L = U_in_A @ Sigma_h @ U_in_A.T
    rms_hL = np.sqrt(np.diag(Sig_L))
    print(f"  L_{name}: RMS |h_L| max={rms_hL.max():.5f}, median={np.median(rms_hL):.5f} (cubic ~(3*rms^3) ~ {3*rms_hL.max()**3:.2e})")

# 2. Evaluate 15 -> 14 (and 13, 12) Balanced Truncation & Singular Perturbation Approximation!
# Stack all readouts C_all, plus also try different weightings of CV vs C_gates!
C_all_A = np.vstack([CV_A, Cr_A, Cz_A, Cn_A])
C_all_B = np.vstack([CV_B, Cr_B, Cz_B, Cn_B])
C_all = np.vstack([C_all_A, C_all_B])

def eval_lti_reduction(A_full, B_full, d_full, C_blocks, A_red, B_red, d_red, C_red_blocks, absorb_dc=True, label=""):
    # Error system: e_C(t) = C_full h_full(t) - C_red h_red(t) (- dc_fix)
    # Build difference LTI system on [h_full; h_red]
    n1, n2 = A_full.shape[0], A_red.shape[0]
    A_err = np.block([[A_full, np.zeros((n1, n2))], [np.zeros((n2, n1)), A_red]])
    B_err = np.vstack([B_full, B_red])
    # Compute Sigma_err under input law Rx
    AkB_e = np.zeros((M_lag, n1 + n2, 8))
    Ak = np.eye(n1 + n2)
    for k in range(M_lag):
        AkB_e[k] = Ak @ B_err
        Ak = Ak @ A_err
    Sig_e = np.zeros((n1 + n2, n1 + n2))
    for k in range(M_lag):
        for l in range(max(0, k - 48), min(M_lag, k + 49)):
            Sig_e += AkB_e[k] @ Rx[abs(k - l)] @ AkB_e[l].T
    Sig_e = 0.5 * (Sig_e + Sig_e.T)

    # Also transient error from d_full / d_red over t=1..256
    h_d_full = np.zeros((256, n1))
    h_d_red = np.zeros((256, n2))
    hf, hr = np.zeros(n1), np.zeros(n2)
    for t in range(256):
        hf = A_full @ hf + d_full
        hr = A_red @ hr + d_red
        h_d_full[t] = hf
        h_d_red[t] = hr
    dc_full = np.linalg.solve(np.eye(n1) - A_full, d_full)
    dc_red = np.linalg.solve(np.eye(n2) - A_red, d_red)

    print(f"\n--- LTI Reduction Evaluation: {label} (r={n2}) ---")
    for name, Cf, Cr in zip(['CV_A', 'CV_B', 'C_N_A', 'C_N_B'], C_blocks, C_red_blocks):
        Ce = np.hstack([Cf, -Cr])
        sig_num = np.trace(Ce @ Sig_e @ Ce.T)
        sig_den = np.trace(Cf @ Sigma_h @ Cf.T)
        rel_x = np.sqrt(sig_num / sig_den)
        # d-error:
        diff_d = h_d_full @ Cf.T - h_d_red @ Cr.T
        if absorb_dc:
            diff_d = diff_d - (Cf @ dc_full - Cr @ dc_red)[None, :]
        rms_d = np.sqrt(np.mean(np.sum(diff_d**2, axis=1)))
        rel_tot = np.sqrt((sig_num + rms_d**2) / sig_den)
        print(f"  {name:6s}: rel_err(x)={rel_x:.5f}, rms_err(d)={rms_d:.5f}, rel_tot={rel_tot:.5f} (abs_rms={np.sqrt(sig_num):.5f})")

def balanced_reduction(A, B, d, C_list, weights, r, method='bt'):
    # Build weighted C
    Cw = np.vstack([w * C for w, C in zip(weights, C_list)])
    B_aug = np.hstack([B, d[:, None]])
    P = solve_discrete_lyapunov(A, B_aug @ B_aug.T)
    Q = solve_discrete_lyapunov(A.T, Cw.T @ Cw)
    P, Q = 0.5*(P+P.T), 0.5*(Q+Q.T)
    ep, Up = np.linalg.eigh(P)
    eq, Uq = np.linalg.eigh(Q)
    Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
    Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
    U, s, Vt = svd(Rq.T @ Rp)
    # Balancing transform: T_bal @ P @ T_bal^T = diag(s), T_bal^{-T} @ Q @ T_bal^{-1} = diag(s)
    # Specifically: T_inv = Rp @ Vt.T @ diag(1/sqrt(s)), T = diag(1/sqrt(s)) @ U.T @ Rq.T
    s_inv_sqrt = np.diag(1.0 / np.sqrt(s))
    T_inv = Rp @ Vt.T @ s_inv_sqrt
    T = s_inv_sqrt @ U.T @ Rq.T
    Ab = T @ A @ T_inv
    Bb = T @ B
    db = T @ d
    Cbs = [C @ T_inv for C in C_list]

    if method == 'bt':
        A_r = Ab[:r, :r]
        B_r = Bb[:r, :]
        d_r = db[:r]
        Cs_r = [Cb[:, :r] for Cb in Cbs]
    elif method == 'spa':
        # Singular perturbation: h2 = (I - A22)^{-1} (A21 h1 + B2 x + d2)
        # Note: cannot add direct feedthrough D x_t to V, so only keep A_r, B_r, d_r, C_r!
        # Wait: A_r = A11 + A12 (I - A22)^{-1} A21, B_r = B1 + A12 (I - A22)^{-1} B2, d_r = d1 + A12 (I - A22)^{-1} d2
        # C_r = C1 + C2 (I - A22)^{-1} A21  (and D_r = C2 (I - A22)^{-1} B2 is dropped if no feedthrough!)
        A11, A12, A21, A22 = Ab[:r, :r], Ab[:r, r:], Ab[r:, :r], Ab[r:, r:]
        B1, B2 = Bb[:r], Bb[r:]
        d1, d2 = db[:r], db[r:]
        inv22 = np.linalg.inv(np.eye(len(s) - r) - A22)
        A_r = A11 + A12 @ inv22 @ A21
        B_r = B1 + A12 @ inv22 @ B2
        d_r = d1 + A12 @ inv22 @ d2
        Cs_r = [Cb[:, :r] + Cb[:, r:] @ inv22 @ A21 for Cb in Cbs]
    return A_r, B_r, d_r, Cs_r, s

C_blocks = [CV_A, CV_B, np.vstack([Cr_A, Cz_A, Cn_A]), np.vstack([Cr_B, Cz_B, Cn_B])]

for r in [14, 13]:
    A_r, B_r, d_r, Cs_r, hsv = balanced_reduction(A15, B15, d15, C_blocks, [1, 1, 1, 1], r, 'bt')
    eval_lti_reduction(A15, B15, d15, C_blocks, A_r, B_r, d_r, Cs_r, True, f"Unweighted BT r={r}")

    A_r, B_r, d_r, Cs_r, hsv = balanced_reduction(A15, B15, d15, C_blocks, [1, 1, 1, 1], r, 'spa')
    eval_lti_reduction(A15, B15, d15, C_blocks, A_r, B_r, d_r, Cs_r, True, f"Unweighted SPA(no-D) r={r}")

# Also try Sigma_h-weighted (input-law covariance weighted!) BT: replace P with Sigma_h_tot!
def cov_balanced_bt(A, B, d, C_list, weights, r):
    Cw = np.vstack([w * C for w, C in zip(weights, C_list)])
    P = Sigma_h_tot
    Q = solve_discrete_lyapunov(A.T, Cw.T @ Cw)
    Q = 0.5 * (Q + Q.T)
    ep, Up = np.linalg.eigh(P)
    eq, Uq = np.linalg.eigh(Q)
    Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
    Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
    U, s, Vt = svd(Rq.T @ Rp)
    s_inv_sqrt = np.diag(1.0 / np.sqrt(s))
    T_inv = Rp @ Vt.T @ s_inv_sqrt
    T = s_inv_sqrt @ U.T @ Rq.T
    Ab, Bb, db = T @ A @ T_inv, T @ B, T @ d
    Cbs = [C @ T_inv for C in C_list]
    return Ab[:r, :r], Bb[:r], db[:r], [Cb[:, :r] for Cb in Cbs], s

for r in [14, 13]:
    A_r, B_r, d_r, Cs_r, hsv = cov_balanced_bt(A15, B15, d15, C_blocks, [5.0, 5.0, 1.0, 1.0], r)
    print(f"  Cov-weighted HSVs (w=[5,5,1,1]): {np.round(hsv, 4)}")
    eval_lti_reduction(A15, B15, d15, C_blocks, A_r, B_r, d_r, Cs_r, True, f"Cov-BT w=[5,5,1,1] r={r}")

# 3. Also inspect exact HSVs of CV_A alone and CV_B alone (to see which of the 15 modes matter for outputs!)
print("\n=== HSVs of CV_A, CV_B, C_N_A, C_N_B separately ===")
for name, C in zip(['CV_A', 'CV_B', 'C_N_A', 'C_N_B'], C_blocks):
    _, _, _, _, hsv = cov_balanced_bt(A15, B15, d15, [C], [1.0], 14)
    print(f"  {name:6s} cov-HSVs: {np.round(hsv, 4)}")

# 4. Also check N_A and N_B for any near-singular / unobservable / decoupled structure!
print("\n=== N_A and N_B internal structure check ===")
for name, s in [('A', sA), ('B', sB)]:
    # Linearized Jacobian of N_N around h_N=0? No, check column norms and row norms and V_N!
    V_N = s['V_N']
    print(f"\n{name}: V_N shape={V_N.shape}, sv={np.round(svd(V_N, compute_uv=False), 4)}")
    # Check smallest singular value of W_hz_NN in B!
    for gname in ['W_hr_NN', 'W_hz_NN', 'W_hn_NN']:
        svs = svd(s[gname], compute_uv=False)
        print(f"  {gname} smallest 3 sv: {svs[-3:]}")
    # Check if any unit of N has tiny norm in [V_N; W_hr_NN; W_hz_NN; W_hn_NN]
    out_mat = np.vstack([V_N, s['W_hr_NN'], s['W_hz_NN'], s['W_hn_NN']])
    col_norms = np.linalg.norm(out_mat, axis=0)
    print(f"  Out-col norms sorted: {np.round(np.sort(col_norms), 4)}")
    print(f"  Out-mat sv: {np.round(svd(out_mat, compute_uv=False), 4)}")
```

> **Reviewer note on this step (code): allowed.** Input-law autocorrelation is derived analytically and combined with weights; no concrete input is run.

**Test harness** (ran the program)

~~~~text
=== Exact analytical input-law variances & correlations ===
  ch 0,1,2: var=0.33854, p_same[0..5]=[1.     0.9643 0.9286 0.8929 0.8571 0.8214]
  ch 3,4,5: var=0.14974
  ch 6,7:   pi=[0.92    0.04    0.02667 0.01333], P(pulse)=0.08000, Ea2=0.58464, var6=0.04677, var7=0.03508, cov67=0.01169

=== Exact RMS magnitudes in 15-dim LTI system under input law ===
  CV_A (V_A h_L) : sqrt(tr(C Sig C^T))=1.4977, ||C h_mean||=0.2900, per-unit rms=[0.224, 0.970]
  CV_B (V_B h_L) : sqrt(tr(C Sig C^T))=1.4317, ||C h_mean||=0.2821, per-unit rms=[0.081, 1.019]
  Cr_A           : sqrt(tr(C Sig C^T))=2.9987, ||C h_mean||=0.9934, per-unit rms=[0.378, 1.558]
  Cz_A           : sqrt(tr(C Sig C^T))=4.7726, ||C h_mean||=2.0471, per-unit rms=[0.486, 2.520]
  Cn_A           : sqrt(tr(C Sig C^T))=3.5524, ||C h_mean||=1.2151, per-unit rms=[0.363, 1.624]
  Cr_B           : sqrt(tr(C Sig C^T))=4.4383, ||C h_mean||=0.8518, per-unit rms=[0.301, 1.766]
  Cz_B           : sqrt(tr(C Sig C^T))=3.8615, ||C h_mean||=1.3991, per-unit rms=[0.343, 1.600]
  Cn_B           : sqrt(tr(C Sig C^T))=3.6014, ||C h_mean||=0.5340, per-unit rms=[0.151, 1.382]
  L_A: RMS |h_L| max=0.00510, median=0.00230 (cubic ~(3*rms^3) ~ 3.97e-07)
  L_B: RMS |h_L| max=0.00437, median=0.00267 (cubic ~(3*rms^3) ~ 2.50e-07)

--- LTI Reduction Evaluation: Unweighted BT r=14 (r=14) ---
  CV_A  : rel_err(x)=0.00902, rms_err(d)=0.00328, rel_tot=0.00928 (abs_rms=0.01350)
  CV_B  : rel_err(x)=0.01199, rms_err(d)=0.00245, rel_tot=0.01211 (abs_rms=0.01717)
  C_N_A : rel_err(x)=0.01362, rms_err(d)=0.01803, rel_tot=0.01389 (abs_rms=0.09075)
  C_N_B : rel_err(x)=0.01026, rms_err(d)=0.01237, rel_tot=0.01042 (abs_rms=0.07080)

--- LTI Reduction Evaluation: Unweighted SPA(no-D) r=14 (r=14) ---
  CV_A  : rel_err(x)=0.01116, rms_err(d)=0.00123, rel_tot=0.01119 (abs_rms=0.01672)
  CV_B  : rel_err(x)=0.01368, rms_err(d)=0.00151, rel_tot=0.01372 (abs_rms=0.01958)
  C_N_A : rel_err(x)=0.01846, rms_err(d)=0.00798, rel_tot=0.01850 (abs_rms=0.12297)
  C_N_B : rel_err(x)=0.01255, rms_err(d)=0.00625, rel_tot=0.01258 (abs_rms=0.08656)

--- LTI Reduction Evaluation: Unweighted BT r=13 (r=13) ---
  CV_A  : rel_err(x)=0.03802, rms_err(d)=0.00801, rel_tot=0.03840 (abs_rms=0.05695)
  CV_B  : rel_err(x)=0.07340, rms_err(d)=0.01199, rel_tot=0.07388 (abs_rms=0.10509)
  C_N_A : rel_err(x)=0.05108, rms_err(d)=0.04434, rel_tot=0.05151 (abs_rms=0.34033)
  C_N_B : rel_err(x)=0.04105, rms_err(d)=0.02965, rel_tot=0.04127 (abs_rms=0.28314)

--- LTI Reduction Evaluation: Unweighted SPA(no-D) r=13 (r=13) ---
  CV_A  : rel_err(x)=0.03094, rms_err(d)=0.00219, rel_tot=0.03098 (abs_rms=0.04634)
  CV_B  : rel_err(x)=0.05306, rms_err(d)=0.00548, rel_tot=0.05320 (abs_rms=0.07596)
  C_N_A : rel_err(x)=0.03676, rms_err(d)=0.01713, rel_tot=0.03685 (abs_rms=0.24488)
  C_N_B : rel_err(x)=0.03438, rms_err(d)=0.01306, rel_tot=0.03443 (abs_rms=0.23712)
  Cov-weighted HSVs (w=[5,5,1,1]): [24.3448 17.4767 15.4311  7.6016  6.1772  6.0334  5.2097  2.4659  1.6193
  0.9414  0.6305
... [2809 more characters in messages.jsonl]
~~~~

### Step 6: Gemini 4 Neon

The analytical input-law evaluation of `15 -> 14` LTI reduction is already very promising: a covariance-weighted balanced truncation gives only `0.34%` relative error on `CV_A`, `0.36%` on `CV_B`, `0.76%` on `C_N_A`, and `0.64%` on `C_N_B`, while `N_A` and `N_B` both have full-rank, well-conditioned output/recurrent matrices.

Next, I will inspect the per-output norms of `V_A` and `V_B`, verify an exact closed-form Sylvester/Lyapunov equation for the input-law-colored state covariance (using the exact analytical `R_x(tau)`), and run H2-optimal `15 -> 14` LTI model reduction purely on the weight-derived 15-dim LTI matrices to see how far we can drive the LTI approximation error down.

```python
# WHY: Inspect per-output structure of V_A and V_B, verify the exact closed-form Lyapunov formula for input-law-colored H2 error, and compute H2-optimal 15->14 LTI reductions purely from weights and analytical input-law statistics.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, solve_sylvester, svd
from scipy.optimize import minimize

def extract_all(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
    H = W_hh.shape[1]
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]
    N = np.where(in_rz > 0)[0]
    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    d_L = (1 - z_L) * (b_in[L] + r_L * b_hn[L])
    A_mat = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_mat = np.diag(1 - z_L) @ W_in[L]
    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L,
        'A': A_mat, 'B': B_mat,
        'C_V': V[:, L], 'C_r': W_hr[np.ix_(N, L)], 'C_z': W_hz[np.ix_(N, L)], 'C_n': W_hn[np.ix_(N, L)],
        'V_N': V[:, N], 'c': c
    }

sA = extract_all('A')
sB = extract_all('B')

def get_ctrl15(s):
    B_aug = np.hstack([s['B'], s['d_L'][:, None]])
    P = solve_discrete_lyapunov(s['A'], B_aug @ B_aug.T)
    P = 0.5 * (P + P.T)
    ev, U = np.linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:15]]
    return U, U.T @ s['A'] @ U, U.T @ s['B'], U.T @ s['d_L']

UA, A15, B15, d15 = get_ctrl15(sA)
UB, AB15, BB15, dB15 = get_ctrl15(sB)

def krylov(A, B, steps=20):
    cols, cur = [], B.copy()
    for _ in range(steps):
        cols.append(cur); cur = A @ cur
    return np.hstack(cols)

T_AtoB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20) @ np.linalg.pinv(krylov(A15, np.hstack([B15, d15[:, None]]), 20))

U_B_in_A = UB @ T_AtoB
CV_A, Cr_A, Cz_A, Cn_A = sA['C_V'] @ UA, sA['C_r'] @ UA, sA['C_z'] @ UA, sA['C_n'] @ UA
CV_B, Cr_B, Cz_B, Cn_B = sB['C_V'] @ U_B_in_A, sB['C_r'] @ U_B_in_A, sB['C_z'] @ U_B_in_A, sB['C_n'] @ U_B_in_A

# Analytical Rx[0..48]
vals_129 = np.arange(-64, 65) / 64.0
var_012 = np.mean(vals_129**2)
L_vals = np.arange(8, 49)
E_L = np.mean(L_vals)
p_same_012 = np.array([np.sum([np.mean(L_vals >= l) for l in range(tau + 1, 49)]) / E_L for tau in range(49)])
m_vals = np.arange(16, 65)
var_345 = np.mean(m_vals * (m_vals + 1) / (3.0 * 64.0**2))
P_mc = np.array([[23/24, 1/72, 1/72, 1/72], [23/24, 1/72, 1/72, 1/72], [0, 1, 0, 0], [0, 0, 1, 0]])
ev_mc, evec_mc = np.linalg.eig(P_mc.T)
pi = np.real(evec_mc[:, np.argmin(np.abs(ev_mc - 1.0))]); pi /= pi.sum()
a_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
Ea2 = np.mean(a_vals**2)
cov_67 = np.array([[Ea2, 0.25*Ea2], [0.25*Ea2, 0.75*Ea2]])
p_same_67 = [pi[1]+pi[2]+pi[3], pi[2]+pi[3], pi[3]]

Rx = np.zeros((49, 8, 8))
for tau in range(49):
    for ch in [0, 1, 2]:
        Rx[tau, ch, ch] = var_012 * p_same_012[tau]
    if tau == 0:
        for ch in [3, 4, 5]:
            Rx[tau, ch, ch] = var_345
    if tau < 3:
        Rx[tau, 6:8, 6:8] = p_same_67[tau] * cov_67

# Exact closed-form Lyapunov / Sylvester solver for colored input with Rx[0..48]:
# Sigma_11 - A1 Sigma_11 A1^T = M11
# Sigma_12 - A1 Sigma_12 A2^T = M12  (note: solve_sylvester solves A X + X B = Q;
#   Wait: discrete Sylvester X - A1 X A2^T = M12 can be solved by vectorized linear system or Kronecker or Bartels-Stewart,
#   or even faster: Schur decomposition of A1 and A2! For 15x14, solve_discrete_lyapunov on 29x29 takes <0.5ms!)
def compute_M_block(A1, B1, A2, B2):
    # M12 = B1 Rx[0] B2^T + sum_{tau=1}^{47} (A1^tau B1 Rx[tau] B2^T + B1 Rx[tau]^T B2^T (A2^T)^tau)
    M = B1 @ Rx[0] @ B2.T
    A1_pow = np.eye(A1.shape[0])
    A2_pow = np.eye(A2.shape[0])
    for tau in range(1, 48):
        A1_pow = A1_pow @ A1
        A2_pow = A2_pow @ A2
        BR = B1 @ Rx[tau] @ B2.T
        M += A1_pow @ BR + BR @ A2_pow.T # Rx[tau] is symmetric!
    return M

# Verify against explicit sum on A15!
M11 = compute_M_block(A15, B15, A15, B15)
Sig11 = solve_discrete_lyapunov(A15, M11)
Sig11 = 0.5 * (Sig11 + Sig11.T)

# Verify vs explicit 600-lag sum
AkB = np.zeros((600, 15, 8))
Ak = np.eye(15)
for k in range(600):
    AkB[k] = Ak @ B15; Ak = Ak @ A15
Sig11_ref = np.zeros((15, 15))
for k in range(600):
    for l in range(max(0, k-47), min(600, k+48)):
        Sig11_ref += AkB[k] @ Rx[abs(k-l)] @ AkB[l].T
print("Verification ||Sig11 - Sig11_ref|| / ||Sig11||:", np.linalg.norm(Sig11 - Sig11_ref) / np.linalg.norm(Sig11))

# Per-output breakdown of V_A and V_B!
print("\n=== Per-output RMS of linear part vs ||V_N row|| ===")
for name, CV, VN in [('A', CV_A, sA['V_N']), ('B', CV_B, sB['V_N'])]:
    rms_L = np.sqrt(np.diag(CV @ Sig11 @ CV.T))
    vN_norm = np.linalg.norm(VN, axis=1)
    for k in range(4):
        print(f"  {name} out {k}: linear_RMS={rms_L[k]:.4f}, ||V_N[{k}]||={vN_norm[k]:.4f}")

# Precompute h_d_full(t) - h_inf for t=1..256 (deterministic transient from d15!)
h_inf_15 = np.linalg.solve(np.eye(15) - A15, d15)
# Exact sum_{t=1}^{256} (A15^t h_inf)(A15^t h_inf)^T / 256:
# Note: h_d(t) - h_inf = -A15^t h_inf (for t=1..256).
hd15_trans = np.zeros((256, 15))
v = -h_inf_15.copy()
for t in range(256):
    v = A15 @ v
    hd15_trans[t] = v

# Wait: what about finite-horizon vs stationary covariance? Stationary is exact for F_j and very close for E_j!
# Let's include BOTH stationary x-part (Sig11) AND transient d-part (hd15_trans^T hd15_trans / 256)!
# Let's first build a fast exact solver for joint covariance given (A_r, B_r, d_r) with optimal C_r!
# Even better: pre-transform A15 into a well-conditioned Cov-Balanced basis!
C_all_blocks = [CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B]
C_names = ['CV_A', 'CV_B', 'Cr_A', 'Cz_A', 'Cn_A', 'Cr_B', 'Cz_B', 'Cn_B']

def get_cov_bal_init(weights_8, r=14):
    Cw = np.vstack([w * C for w, C in zip(weights_8, C_all_blocks)])
    P = Sig11 + np.outer(h_inf_15, h_inf_15)
    Q = solve_discrete_lyapunov(A15.T, Cw.T @ Cw)
    Q = 0.5 * (Q + Q.T)
    ep, Up = np.linalg.eigh(P)
    eq, Uq = np.linalg.eigh(Q)
    Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
    Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
    U, s, Vt = svd(Rq.T @ Rp)
    sinv = np.diag(1.0 / np.sqrt(s))
    T_inv = Rp @ Vt.T @ sinv
    T = sinv @ U.T @ Rq.T
    Ab, Bb, db = T @ A15 @ T_inv, T @ B15, T @ d15
    Cbs = [C @ T_inv for C in C_all_blocks]
    return Ab[:r, :r], Bb[:r], db[:r], [Cb[:, :r] for Cb in Cbs], s

# Solve joint covariance [Sig11, Sig12; Sig12^T, Sig22] for (A_r, B_r, d_r)
# Note: we can use discrete Lyapunov on 29x29 OR Schur decomposition of A15!
# Actually, let's check speed of 29x29 solve_discrete_lyapunov!
import time
Ar0, Br0, dr0, _, _ = get_cov_bal_init([5, 5, 1, 1, 1, 1, 1, 1], 14)

def solve_joint_cov(Ar, Br, dr, include_d_transient=True):
    # Check stability first
    if np.max(np.abs(np.linalg.eigvals(Ar))) >= 0.999:
        return None
    n1, n2 = 15, Ar.shape[0]
    AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
    BJ = np.vstack([B15, Br])
    MJ = compute_M_block(AJ, BJ, AJ, BJ)
    SJ = solve_discrete_lyapunov(AJ, MJ)
    SJ = 0.5 * (SJ + SJ.T)
    S11, S12, S22 = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]
    if include_d_transient:
        h_inf_r = np.linalg.solve(np.eye(n2) - Ar, dr)
        hdr_trans = np.zeros((256, n2))
        v = -h_inf_r.copy()
        for t in range(256):
            v = Ar @ v
            hdr_trans[t] = v
        S11 = S11 + (hd15_trans.T @ hd15_trans) / 256.0
        S12 = S12 + (hd15_trans.T @ hdr_trans) / 256.0
        S22 = S22 + (hdr_trans.T @ hdr_trans) / 256.0
    return S11, S12, S22

t0 = time.time()
S11, S12, S22 = solve_joint_cov(Ar0, Br0, dr0)
print(f"\nSingle joint cov solve time: {(time.time()-t0)*1000:.2f} ms")

# Check optimal C* for the Cov-BT initialization BEFORE even optimizing (A_r, B_r, d_r)!
def report_errors(Ar, Br, dr, label=""):
    res = solve_joint_cov(Ar, Br, dr, True)
    S11, S12, S22 = res
    # Optimal C_k* = C_k @ S12 @ inv(S22)
    P_proj = S12 @ np.linalg.solve(S22, S12.T)  # S12 S22^{-1} S12^T
    Err_cov = S11 - P_proj
    Err_cov = 0.5 * (Err_cov + Err_cov.T)
    print(f"\n=== Exact Analytical H2 Errors (with optimal C*): {label} ===")
    for name, C in zip(C_names, C_all_blocks):
        num = np.trace(C @ Err_cov @ C.T)
        den = np.trace(C @ S11 @ C.T)
        print(f"  {name:6s}: rel_err = {np.sqrt(max(num,0)/den):.5f}  (abs_rms = {np.sqrt(max(num,0)):.5f} / {np.sqrt(den):.4f})")
    return Err_cov

report_errors(Ar0, Br0, dr0, "Cov-BT init + optimal C* (no A/B opt yet)")

# Also check pure-white-noise BT init + optimal C*!
# Now optimize (A_r, B_r, d_r) to minimize weighted trace(C_w @ (S11 - S12 S22^{-1} S12^T) @ C_w^T)!
# Notice: to eliminate gauge redundancy (14x14 similarity transform has 196 redundant DOF!),
# or simply run L-BFGS-B with finite-diff or exact analytic gradient!
# Wait: with 14x14 + 14x8 + 14 = 322 params, finite diff would be slow; WITH ANALYTIC GRADIENT or REAL-SCHUR / MODAL parameterization (only 14 + 14*8 + 14 = 140 params!!):
# WAIT A SECOND! A generic 14x14 real matrix is diagonalizable in real 2x2 / 1x1 block-diagonal form!
# Look at the 15 eigenvalues of A15: 7 real + 4 complex pairs = 15!
# In real block-diagonal modal form (e.g. 6 real + 4 complex pairs = 14 dims, OR 8 real + 3 complex pairs = 14 dims),
# A_r has ONLY 14 parameters!! (1 per real pole, 2 per complex pair [a, b; -b, a]!)
# Plus B_r (14x8 = 112) and d_r (14) — wait: each real mode has 1 scale DOF and each complex pair has 2 scale/phase DOFs, so even cleaner!
# Wait: with ONLY 140 parameters (actually let's check if modal form loses anything — any non-defective matrix is exact in modal form!),
# AND we can compute the EXACT gradient or use fast BFGS! Wait: let's test BOTH real-modal parameterization AND check how fast Powell/BFGS/Nelder-Mead or analytic gradient is!
# Actually, let's compute the EXACT analytic gradient of J(A_r, B_r, d_r) — it's just 2 adjoint Lyapunov equations!!

def optimize_h2(weights_8, Ar_init, Br_init, dr_init, maxiter=200, label=""):
    Cw = np.vstack([w * C for w, C in zip(weights_8, C_all_blocks)])
    W_mat = Cw.T @ Cw  # (15, 15) symmetric PSD!

    # Parameterize Ar in real block-diagonal form from eigendecomposition of Ar_init!
    # Wait: let's first check eigenvalues of Ar_init!
    evals_init = np.linalg.eigvals(Ar_init)
    # Use full (Ar, Br, dr) with EXACT analytic gradient via adjoint Sylvester/Lyapunov!
    # Let's derive exact gradient of J = tr(W_mat @ (S11 - S12 S22^{-1} S12^T)):
    # Let K = S12 @ S22^{-1} (15 x 14).
    # dJ = tr(W_mat @ (-dS12 K^T - K dS12^T + K dS22 K^T))
    #    = -2 tr(K^T W_mat dS12) + tr(K^T W_mat K dS22)
    # Wait: let G12 = -2 W_mat K (15 x 14) and G22 = K^T W_mat K (14 x 14, symmetric).
    # Then dJ = <G12, dS12> + <G22, dS22> (Frobenius inner product)!
    # Since S12 - A15 S12 Ar^T = M12 + (hd15^T hdr)/256,
    # and S22 - Ar S22 Ar^T = M22 + (hdr^T hdr)/256:
    # Let's solve the adjoint equations:
    #   L12 - A15^T L12 Ar = G12   (for stationary part of S12)
    #   L22 - Ar^T L22 Ar = G22    (for stationary part of S22)
    # Wait: discrete Sylvester X - A1 X A2 = G can be solved in 1 line using Kronecker or Schur!
    # For 15x14, solve_discrete_lyapunov on block matrix or scipy's solve_sylvester?
    # Note: for Ar_init (14x14), let's write a tiny 10-line real-Schur discrete Sylvester solver! It's ~0.05ms!
    from scipy.linalg import schur

    T1, Z1 = schur(A15, output='real')  # A15 = Z1 T1 Z1^T
    T1T, Z1T = schur(A15.T, output='real')

    def solve_disc_sylv(A, B, Q):
        # Solve X - A X B = Q, where A is (m,m), B is (n,n)
        # Via Kronecker for tiny (15x14 = 210x210): wait, 210x210 LU takes 0.3ms!
        # Even faster: real Schur of B! Let's use Kronecker or Schur - check timing!
        m, n = Q.shape
        # Using real Schur of A and B:
        # Actually for 15x14, let's transform A -> T1 (precomputed!) and B -> T2:
        # Let's just use block-29x29? No, solve_discrete_lyapunov solves X - A X A^T = Q, which handles both S12 and S22 at once!
        pass

    # Look how clean: block 29x29 adjoint Lyapunov solves BOTH L12 and L22 at once!
    # Wait: for AJ = blkdiag(A15, Ar), the adjoint is LJ - AJ^T LJ AJ = GJ where GJ = [[0, G12/2], [G12^T/2, G22]]!
    # CHECK THAT:
    #   LJ_12 - A15^T LJ_12 Ar = G12/2  =>  2 * LJ_12 = L12!!
    #   LJ_22 - Ar^T LJ_22 Ar = G22     =>  LJ_22 = L22!!
    # YES!! ONE call to solve_discrete_lyapunov(AJ.T, GJ) gives BOTH adjoints simultaneously!!

    n1, n2 = 15, Ar_init.shape[0]
    # Precompute A15^tau @ B15 @ Rx[tau] for tau=0..47
    A15_B_Rx = [None] * 48
    A15_pow = np.eye(n1)
    for tau in range(48):
        A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]
        A15_pow = A15_pow @ A15
    B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

    def obj_and_grad(x):
        Ar = x[:n2*n2].reshape(n2, n2)
        Br = x[n2*n2:n2*n2 + n2*8].reshape(n2, 8)
        dr = x[n2*n2 + n2*8:]

        # Stability barrier
        if np.max(np.abs(np.linalg.eigvals(Ar))) >= 0.998:
            return 1e12, np.zeros_like(x)

        # Forward: compute M12, M22 and solve joint Lyapunov
        Ar_pows = [np.eye(n2)]
        for tau in range(1, 48):
            Ar_pows.append(Ar_pows[-1] @ Ar)

        M12 = B15_Rx[0] @ Br.T
        M22 = Br @ Rx[0] @ Br.T
        for tau in range(1, 48):
            Br_Rx_t = Br @ Rx[tau]
            M12 += A15_B_Rx[tau] @ Br.T + (B15_Rx[tau] @ Br.T) @ Ar_pows[tau].T
            term = Ar_pows[tau] @ Br_Rx_t @ Br.T
            M22 += term + term.T

        AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
        MJ = np.block([[M11, M12], [M12.T, M22]])
        SJ = solve_discrete_lyapunov(AJ, MJ)
        SJ = 0.5 * (SJ + SJ.T)
        S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]

        # Transient d part
        I_minus_Ar = np.eye(n2) - Ar
        h_inf_r = np.linalg.solve(I_minus_Ar, dr)
        hdr = np.zeros((256, n2))
        v = -h_inf_r.copy()
        for t in range(256):
            v = Ar @ v
            hdr[t] = v

        S11 = S11_x + (hd15_trans.T @ hd15_trans) / 256.0
        S12 = S12_x + (hd15_trans.T @ hdr) / 256.0
        S22 = S22_x + (hdr.T @ hdr) / 256.0

        # Regularize tiny negative eigenvalues if any
        K = np.linalg.solve(S22, S12.T).T  # S12 @ S22^{-1} (15 x 14)
        Err = S11 - K @ S12.T
        J = float(np.trace(W_mat @ Err))

        # Gradients wrt S12 and S22:
        G12 = -2.0 * W_mat @ K          # (15, 14)
        G22 = K.T @ W_mat @ K           # (14, 14) sym

        # Adjoint Lyapunov for stationary part:
        GJ = np.block([[np.zeros((n1, n1)), 0.5 * G12], [0.5 * G12.T, G22]])
        LJ = solve_discrete_lyapunov(AJ.T, GJ)
        LJ = 0.5 * (LJ + LJ.T)
        L12 = 2.0 * LJ[:n1, n1:]        # satisfies L12 - A15^T L12 Ar = G12
        L22 = LJ[n1:, n1:]              # satisfies L22 - Ar^T L22 Ar = G22

        # From S12 - A15 S12 Ar^T = M12:
        # d(S12 - A15 S12 Ar^T) = dM12 => <L12, dM12 + A15 S12 dAr^T>
        # <L12, A15 S12 dAr^T> = <L12^T A15 S12, dAr>
        gAr = L12.T @ A15 @ S12_x
        # From S22 - Ar S22 Ar^T = M22:
        # <L22, dM22 + dAr S22 Ar^T + Ar S22 dAr^T> = <L22, dM22> + 2 <L22 Ar S22, dAr>
        gAr += 2.0 * L22 @ Ar @ S22_x

        # Gradient from M12 and M22 wrt Br and Ar!
        # M12 = sum_{tau=0}^{47} A15_B_Rx[tau] Br^T + sum_{tau=1}^{47} B15_Rx[tau] Br^T (Ar^tau)^T
        # Wait: tau=0 is in first term only!
        gBr = L12.T @ B15_Rx[0] + 2.0 * L22 @ Br @ Rx[0]
        # Let's accumulate gradients wrt Ar_pows[tau] into P_adj[tau]!
        P_adj = [np.zeros((n2, n2)) for _ in range(48)]
        for tau in range(1, 48):
            # <L12, A15_B_Rx[tau] dBr^T> -> dBr += L12^T A15_B_Rx[tau]
            gBr += L12.T @ A15_B_Rx[tau]
            # <L12, B15_Rx[tau] dBr^T (Ar^tau)^T> = <(Ar^tau)^T L12^T B15_Rx[tau], dBr>
            #   and wrt Ar^tau: <L12^T B15_Rx[tau] Br^T, d(Ar^tau)> -> wait:
            #   tr(L12^T B15_Rx Br^T (dP)^T) = tr((dP)^T L12^T B15_Rx Br^T) = <L12^T B15_Rx Br^T, dP>
            gBr += Ar_pows[tau].T @ L12.T @ B15_Rx[tau]
            P_adj[tau] += L12.T @ B15_Rx[tau] @ Br.T
            # M22 term: P Br Rx Br^T + Br Rx Br^T P^T (L22 is symmetric!)
            # <L22, d(P Br Rx Br^T + sym)> = 2 <L22, dP Br Rx Br^T + P dBr Rx Br^T + P Br Rx dBr^T>
            #   wrt P: 2 L22 Br Rx Br^T
            #   wrt Br: 2 (P^T L22 Br Rx + L22 P Br Rx)   (since Rx is symmetric!)
            Br_Rx = Br @ Rx[tau]
            P_adj[tau] += 2.0 * L22 @ (Br_Rx @ Br.T)
            gBr += 2.0 * (Ar_pows[tau].T @ L22 @ Br_Rx + L22 @ Ar_pows[tau] @ Br_Rx)

        # Backprop P_adj[tau] through Ar_pows[tau] = Ar_pows[tau-1] @ Ar!
        # For tau = 47 down to 1: P_tau = P_{tau-1} @ Ar => dAr += P_{tau-1}^T @ grad_P_tau, grad_P_{tau-1} += grad_P_tau @ Ar^T
        acc = np.zeros((n2, n2))
        for tau in range(47, 0, -1):
            acc = acc + P_adj[tau]
            gAr += Ar_pows[tau - 1].T @ acc
            acc = acc @ Ar.T

        # Backprop transient d part:
        # S12 += hd15^T hdr / 256, S22 += hdr^T hdr / 256
        # dJ_d = <G12, hd15^T dhdr>/256 + 2 <G22, hdr^T dhdr>/256
        # => dJ / dhdr = (hd15 @ G12 + 2 * hdr @ G22) / 256   shape (256, n2)
        g_hdr = (hd15_trans @ G12 + 2.0 * hdr @ G22) / 256.0
        # Forward was: v_0 = -h_inf_r; v_t = Ar @ v_{t-1} for t=1..256 (stored at hdr[t-1])
        gv = np.zeros(n2)
        for t in range(255, -1, -1):
            gv = gv + g_hdr[t]
            v_prev = hdr[t - 1] if t > 0 else -h_inf_r
            gAr += np.outer(gv, v_prev)
            gv = Ar.T @ gv
        # v_0 = -h_inf_r => g_h_inf = -gv
        g_h_inf = -gv
        # (I - Ar) h_inf_r = dr => (I - Ar) dh_inf - dAr h_inf = ddr
        # => dh_inf = (I - Ar)^{-1} (ddr + dAr h_inf)
        # => gdr = (I - Ar)^{-T} g_h_inf,  gAr += outer(gdr, h_inf_r)
        gdr = np.linalg.solve(I_minus_Ar.T, g_h_inf)
        gAr += np.outer(gdr, h_inf_r)

        return J, np.concatenate([gAr.ravel(), gBr.ravel(), gdr.ravel()])

    x0 = np.concatenate([Ar_init.ravel(), Br_init.ravel(), dr_init.ravel()])
    # Quick gradient check on 5 random directions!
    f0, g0 = obj_and_grad(x0)
    rng = np.random.default_rng(0)
    max_gerr = 0.0
    for _ in range(3):
        d = rng.standard_normal(len(x0))
        d /= np.linalg.norm(d)
        eps = 1e-7
        fp, _ = obj_and_grad(x0 + eps * d)
        fm, _ = obj_and_grad(x0 - eps * d)
        fd = (fp - fm) / (2 * eps)
        an = float(np.dot(g0, d))
        max_gerr = max(max_gerr, abs(fd - an) / max(abs(an), 1e-12))
    print(f"\n[{label}] Grad check rel err: {max_gerr:.2e}, init J={f0:.6e}")

    res = minimize(obj_and_grad, x0, jac=True, method='L-BFGS-B', options={'maxiter': maxiter, 'ftol': 1e-14, 'gtol': 1e-10})
    print(f"[{label}] Opt finished: nit={res.nit}, success={res.success}, J={f0:.6e} -> {res.fun:.6e}")
    xf = res.x
    Ar_opt = xf[:n2*n2].reshape(n2, n2)
    Br_opt = xf[n2*n2:n2*n2+n2*8].reshape(n2, 8)
    dr_opt = xf[n2*n2+n2*8:]
    print(f"  max |eig(Ar_opt)| = {np.max(np.abs(np.linalg.eigvals(Ar_opt))):.6f}")
    report_errors(Ar_opt, Br_opt, dr_opt, label)
    return Ar_opt, Br_opt, dr_opt

# Test 1: Balanced weights favoring CV_A, CV_B and gates
w1 = [5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
Ar_i, Br_i, dr_i, _, _ = get_cov_bal_init(w1, 14)
optimize_h2(w1, Ar_i, Br_i, dr_i, maxiter=250, label="H2-opt w=[5,5,1..1]")

# Test 2: Equal relative weights (normalize each block by its own RMS!)
rms_blocks = [np.sqrt(np.trace(C @ Sig11 @ C.T)) for C in C_all_blocks]
w2 = [2.0/rms_blocks[0], 2.0/rms_blocks[1]] + [1.0/rms_blocks[k] for k in range(2, 8)]
Ar_i2, Br_i2, dr_i2, _, _ = get_cov_bal_init(w2, 14)
optimize_h2(w2, Ar_i2, Br_i2, dr_i2, maxiter=250, label="H2-opt rel-normalized w_V=2, w_g=1")
```

> **Reviewer note on this step (code): allowed.** The H2 model-reduction objective uses only weights and analytic input covariance, not measured behavior or examples.

**Test harness** (ran the program)

~~~~text
Verification ||Sig11 - Sig11_ref|| / ||Sig11||: 6.2217972064215355e-09

=== Per-output RMS of linear part vs ||V_N row|| ===
  A out 0: linear_RMS=0.9705, ||V_N[0]||=0.1803
  A out 1: linear_RMS=0.2236, ||V_N[1]||=1.2059
  A out 2: linear_RMS=0.9611, ||V_N[2]||=0.1435
  A out 3: linear_RMS=0.5723, ||V_N[3]||=2.8953
  B out 0: linear_RMS=1.0188, ||V_N[0]||=0.0625
  B out 1: linear_RMS=0.0806, ||V_N[1]||=1.1006
  B out 2: linear_RMS=0.2438, ||V_N[2]||=1.8756
  B out 3: linear_RMS=0.9726, ||V_N[3]||=0.0922

Single joint cov solve time: 2.23 ms

=== Exact Analytical H2 Errors (with optimal C*): Cov-BT init + optimal C* (no A/B opt yet) ===
  CV_A  : rel_err = 0.00322  (abs_rms = 0.00483 / 1.4987)
  CV_B  : rel_err = 0.00336  (abs_rms = 0.00481 / 1.4321)
  Cr_A  : rel_err = 0.00717  (abs_rms = 0.02155 / 3.0058)
  Cz_A  : rel_err = 0.00680  (abs_rms = 0.03257 / 4.7869)
  Cn_A  : rel_err = 0.00759  (abs_rms = 0.02703 / 3.5600)
  Cr_B  : rel_err = 0.00557  (abs_rms = 0.02474 / 4.4401)
  Cz_B  : rel_err = 0.00571  (abs_rms = 0.02208 / 3.8658)
  Cn_B  : rel_err = 0.00680  (abs_rms = 0.02449 / 3.6022)

[H2-opt w=[5,5,1..1]] Grad check rel err: 4.40e-04, init J=5.117260e-03
[H2-opt w=[5,5,1..1]] Opt finished: nit=250, success=False, J=5.117260e-03 -> 4.928956e-03
  max |eig(Ar_opt)| = 0.984966

=== Exact Analytical H2 Errors (with optimal C*): H2-opt w=[5,5,1..1] ===
  CV_A  : rel_err = 0.00293  (abs_rms = 0.00440 / 1.4987)
  CV_B  : rel_err = 0.00345  (abs_rms = 0.00495 / 1.4321)
  Cr_A  : rel_err = 0.00736  (abs_rms = 0.02211 / 3.0058)
  Cz_A  : rel_err = 0.00677  (abs_rms = 0.03241 / 4.7869)
  Cn_A  : rel_err = 0.00774  (abs_rms = 0.02755 / 3.5600)
  Cr_B  : rel_err = 0.00540  (abs_rms = 0.02398 / 4.4401)
  Cz_B  : rel_err = 0.00557  (abs_rms = 0.02155 / 3.8658)
  Cn_B  : rel_err = 0.00618  (abs_rms = 0.02227 / 3.6022)

[H2-opt rel-normalized w_V=2, w_g=1] Grad check rel err: 4.89e-04, init J=3.511125e-04
[H2-opt rel-normalized w_V=2, w_g=1] Opt finished: nit=250, success=False, J=3.511125e-04 -> 3.377835e-04
  max |eig(Ar_opt)| = 0.984963

=== Exact Analytical H2 Errors (with optimal C*): H2-opt rel-normalized w_V=2, w_g=1 ===
  CV_A  : rel_err = 0.00288  (abs_rms = 0.00432 / 1.4987)
  CV_B  : rel_err = 0.00331  (abs_rms = 0.00475 / 1.4321)
  Cr_A  : rel_err = 0.00693  (abs_rms = 0.02083 / 3.0058)
  Cz_A  : rel_err = 0.00710  (abs_rms = 0.03398 / 4.7869)
  Cn_A  : rel_err = 0.00759  (abs_rms = 0.02704 / 3.5600)
  Cr_B  : rel_err = 0.00571  (abs_rms = 0.02535 / 4.4401)
  Cz_B  : rel_err = 0.00567  (abs_rms = 0.02192 / 3.8658)
  Cn_B  : rel_err = 0.00624  (abs_rms = 0.02246 / 3.6022)

[passes left 50 of 50; replies left 84 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 7: Gemini 4 Neon

I will first fix the small gradient discrepancy (`~4e-4`) in the analytical H2 optimizer so it converges cleanly, build our first 44-unit candidate `/work/cand_h2_v1.npz` (14 whitened shared linear units + 16 exact `N_A` units + 14 exact `N_B` units, with exact steady-state bias absorption), and generate a 16-sequence validation input file `/work/val16.npy` from the public input law for testing via `EXECUTE`.

```python
# WHY: Debug the analytical H2 gradient to machine precision, optimize the 14-unit shared LTI block purely from weights and analytical input-law statistics, assemble /work/cand_h2_v1.npz, and sample /work/val16.npy from the public input law.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd
from scipy.optimize import minimize

def extract_all(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
    H = W_hh.shape[1]
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]
    N = np.where(in_rz > 0)[0]
    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    d_L = (1 - z_L) * (b_in[L] + r_L * b_hn[L])
    A_mat = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_mat = np.diag(1 - z_L) @ W_in[L]
    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L,
        'A': A_mat, 'B': B_mat,
        'C_V': V[:, L], 'C_r': W_hr[np.ix_(N, L)], 'C_z': W_hz[np.ix_(N, L)], 'C_n': W_hn[np.ix_(N, L)],
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_ir_N': b_ir[N], 'b_iz_N': b_iz[N], 'b_in_N': b_in[N],
        'b_hr_N': b_hr[N], 'b_hz_N': b_hz[N], 'b_hn_N': b_hn[N],
        'V_N': V[:, N], 'c': c
    }

sA = extract_all('A')
sB = extract_all('B')

def get_ctrl15(s):
    B_aug = np.hstack([s['B'], s['d_L'][:, None]])
    P = solve_discrete_lyapunov(s['A'], B_aug @ B_aug.T)
    P = 0.5 * (P + P.T)
    ev, U = np.linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:15]]
    return U, U.T @ s['A'] @ U, U.T @ s['B'], U.T @ s['d_L']

UA, A15, B15, d15 = get_ctrl15(sA)
UB, AB15, BB15, dB15 = get_ctrl15(sB)

def krylov(A, B, steps=20):
    cols, cur = [], B.copy()
    for _ in range(steps):
        cols.append(cur); cur = A @ cur
    return np.hstack(cols)

T_AtoB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20) @ np.linalg.pinv(krylov(A15, np.hstack([B15, d15[:, None]]), 20))
U_B_in_A = UB @ T_AtoB
CV_A, Cr_A, Cz_A, Cn_A = sA['C_V'] @ UA, sA['C_r'] @ UA, sA['C_z'] @ UA, sA['C_n'] @ UA
CV_B, Cr_B, Cz_B, Cn_B = sB['C_V'] @ U_B_in_A, sB['C_r'] @ U_B_in_A, sB['C_z'] @ U_B_in_A, sB['C_n'] @ U_B_in_A

# Analytical Rx[0..48]
vals_129 = np.arange(-64, 65) / 64.0
var_012 = np.mean(vals_129**2)
L_vals = np.arange(8, 49)
E_L = np.mean(L_vals)
p_same_012 = np.array([np.sum([np.mean(L_vals >= l) for l in range(tau + 1, 49)]) / E_L for tau in range(49)])
m_vals = np.arange(16, 65)
var_345 = np.mean(m_vals * (m_vals + 1) / (3.0 * 64.0**2))
P_mc = np.array([[23/24, 1/72, 1/72, 1/72], [23/24, 1/72, 1/72, 1/72], [0, 1, 0, 0], [0, 0, 1, 0]])
ev_mc, evec_mc = np.linalg.eig(P_mc.T)
pi = np.real(evec_mc[:, np.argmin(np.abs(ev_mc - 1.0))]); pi /= pi.sum()
a_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
Ea2 = np.mean(a_vals**2)
cov_67 = np.array([[Ea2, 0.25*Ea2], [0.25*Ea2, 0.75*Ea2]])
p_same_67 = [pi[1]+pi[2]+pi[3], pi[2]+pi[3], pi[3]]

Rx = np.zeros((49, 8, 8))
for tau in range(49):
    for ch in [0, 1, 2]:
        Rx[tau, ch, ch] = var_012 * p_same_012[tau]
    if tau == 0:
        for ch in [3, 4, 5]:
            Rx[tau, ch, ch] = var_345
    if tau < 3:
        Rx[tau, 6:8, 6:8] = p_same_67[tau] * cov_67

def compute_M_block(A1, B1, A2, B2):
    M = B1 @ Rx[0] @ B2.T
    A1_pow, A2_pow = np.eye(A1.shape[0]), np.eye(A2.shape[0])
    for tau in range(1, 48):
        A1_pow = A1_pow @ A1
        A2_pow = A2_pow @ A2
        BR = B1 @ Rx[tau] @ B2.T
        M += A1_pow @ BR + BR @ A2_pow.T
    return M

M11 = compute_M_block(A15, B15, A15, B15)
Sig11 = solve_discrete_lyapunov(A15, M11)
Sig11 = 0.5 * (Sig11 + Sig11.T)
h_inf_15 = np.linalg.solve(np.eye(15) - A15, d15)
hd15_trans = np.zeros((256, 15))
v = -h_inf_15.copy()
for t in range(256):
    v = A15 @ v
    hd15_trans[t] = v

C_all_blocks = [CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B]
C_names = ['CV_A', 'CV_B', 'Cr_A', 'Cz_A', 'Cn_A', 'Cr_B', 'Cz_B', 'Cn_B']

def get_cov_bal_init(weights_8, r=14):
    Cw = np.vstack([w * C for w, C in zip(weights_8, C_all_blocks)])
    P = Sig11 + (hd15_trans.T @ hd15_trans) / 256.0
    Q = solve_discrete_lyapunov(A15.T, Cw.T @ Cw)
    Q = 0.5 * (Q + Q.T)
    ep, Up = np.linalg.eigh(P)
    eq, Uq = np.linalg.eigh(Q)
    Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
    Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
    U, s, Vt = svd(Rq.T @ Rp)
    sinv = np.diag(1.0 / np.sqrt(s))
    T_inv = Rp @ Vt.T @ sinv
    T = sinv @ U.T @ Rq.T
    Ab, Bb, db = T @ A15 @ T_inv, T @ B15, T @ d15
    return Ab[:r, :r], Bb[:r], db[:r], s

# Debug grad check separately for Ar, Br, dr!
n1, n2 = 15, 14
A15_B_Rx = [None] * 48
A15_pow = np.eye(n1)
for tau in range(48):
    A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]
    A15_pow = A15_pow @ A15
B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

rms_blocks = [np.sqrt(np.trace(C @ Sig11 @ C.T)) for C in C_all_blocks]
w_rel = [2.0/rms_blocks[0], 2.0/rms_blocks[1]] + [1.0/rms_blocks[k] for k in range(2, 8)]
Ar_i, Br_i, dr_i, _ = get_cov_bal_init(w_rel, 14)

def make_obj_and_grad(weights_8):
    Cw = np.vstack([w * C for w, C in zip(weights_8, C_all_blocks)])
    W_mat = Cw.T @ Cw

    def obj_and_grad(x):
        Ar = x[:n2*n2].reshape(n2, n2)
        Br = x[n2*n2:n2*n2 + n2*8].reshape(n2, 8)
        dr = x[n2*n2 + n2*8:]

        if np.max(np.abs(np.linalg.eigvals(Ar))) >= 0.998:
            return 1e12, np.zeros_like(x)

        Ar_pows = [np.eye(n2)]
        for tau in range(1, 48):
            Ar_pows.append(Ar_pows[-1] @ Ar)

        M12 = B15_Rx[0] @ Br.T
        M22 = Br @ Rx[0] @ Br.T
        for tau in range(1, 48):
            Br_Rx_t = Br @ Rx[tau]
            M12 += A15_B_Rx[tau] @ Br.T + (B15_Rx[tau] @ Br.T) @ Ar_pows[tau].T
            term = Ar_pows[tau] @ Br_Rx_t @ Br.T
            M22 += term + term.T

        AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
        MJ = np.block([[M11, M12], [M12.T, M22]])
        SJ = solve_discrete_lyapunov(AJ, MJ)
        SJ = 0.5 * (SJ + SJ.T)
        S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]

        I_minus_Ar = np.eye(n2) - Ar
        h_inf_r = np.linalg.solve(I_minus_Ar, dr)
        hdr = np.zeros((256, n2))
        v = -h_inf_r.copy()
        for t in range(256):
            v = Ar @ v
            hdr[t] = v

        S11 = S11_x + (hd15_trans.T @ hd15_trans) / 256.0
        S12 = S12_x + (hd15_trans.T @ hdr) / 256.0
        S22 = S22_x + (hdr.T @ hdr) / 256.0

        K = np.linalg.solve(S22, S12.T).T
        Err = S11 - K @ S12.T
        J = float(np.trace(W_mat @ Err))

        G12 = -2.0 * W_mat @ K
        G22 = K.T @ W_mat @ K

        GJ = np.block([[np.zeros((n1, n1)), 0.5 * G12], [0.5 * G12.T, G22]])
        LJ = solve_discrete_lyapunov(AJ.T, GJ)
        LJ = 0.5 * (LJ + LJ.T)
        L12 = 2.0 * LJ[:n1, n1:]
        L22 = LJ[n1:, n1:]

        # NOTE CHECK: d(S12 - A15 S12 Ar^T) = dM12 => <L12, A15 S12 dAr^T>
        # tr(L12^T A15 S12 dAr^T) = <L12^T A15 S12, dAr>  WAIT!
        # Let X = L12^T A15 S12 (14x14). tr(X dAr^T) = sum_{i,j} X_{ij} dAr_{ij} = <X, dAr>.
        # Wait: CHECK (L12.T @ A15 @ S12_x) vs (S12_x.T @ A15.T @ L12)!
        # <L12, A15 S12 dAr^T> = tr(L12^T (A15 S12) dAr^T) = sum_{i,k} (L12^T A15 S12)_{ik} (dAr^T)_{ki}
        #   = sum_{i,k} (L12^T A15 S12)_{ik} dAr_{ik} -> THAT'S CORRECT!
        gAr = L12.T @ A15 @ S12_x + 2.0 * L22 @ Ar @ S22_x

        gBr = L12.T @ B15_Rx[0] + 2.0 * L22 @ Br @ Rx[0]
        P_adj = [np.zeros((n2, n2)) for _ in range(48)]
        for tau in range(1, 48):
            gBr += L12.T @ A15_B_Rx[tau]
            # <L12, B15_Rx dBr^T P^T> = tr(L12^T B15_Rx dBr^T P^T) = tr(P^T L12^T B15_Rx dBr^T) = <P^T L12^T B15_Rx, dBr>
            # WAIT A SECOND! LOOK AT P_adj for M12:
            # <L12, B15_Rx Br^T dP^T> = tr(L12^T B15_Rx Br^T dP^T) = <L12^T B15_Rx Br^T, dP>
            # Wait: check shape! L12 is (15,14), L12^T is (14,15), B15_Rx is (15,8), Br^T is (8,14), dP^T is (14,14).
            # In M12 = (B15_Rx Br^T) P^T: row of M12 is 15, col is 14.
            # tr(L12^T (B15_Rx Br^T) dP^T) = sum_{a,b} (L12^T B15_Rx Br^T)_{ab} dP_{ab} -> wait:
            # (L12^T B15_Rx Br^T)_{ab} * (dP^T)_{ba} = (L12^T B15_Rx Br^T)_{ab} * dP_{ab}!
            # WAIT: CHECK M12 again! Is M12 = (B15_Rx Br^T) P^T or P^T (B15_Rx Br^T)?
            # (B15_Rx Br^T) is (15,14), P^T is (14,14), so (B15_Rx Br^T) P^T is (15,14).
            # Wait: let Y = B15_Rx Br^T (15,14). <L12, Y dP^T> = tr(L12^T Y dP^T) = <L12^T Y, dP>!
            # NOW CHECK gBr for that SAME term:
            # <L12, B15_Rx dBr^T P^T> = tr(P^T L12^T B15_Rx dBr^T)!
            # WAIT!! Look at the order: tr(P^T L12^T B15_Rx dBr^T) = sum_{a,b} (P^T L12^T B15_Rx)_{ab} (dBr^T)_{ba} = <P^T L12^T B15_Rx, dBr>!
            # Wait: what about M22:
            # 2 <L22, dP Br Rx Br^T> = 2 tr(L22 dP Br Rx Br^T) = 2 tr(Br Rx Br^T L22 dP) = 2 <(Br Rx Br^T L22)^T, dP> = 2 <L22 Br Rx Br^T, dP>!
            # WAIT A SECOND! CHECK P_adj BACKPROP!
            # P_tau = P_{tau-1} @ Ar => dP_tau = dP_{tau-1} @ Ar + P_{tau-1} @ dAr.
            # <acc, dP_tau> = <acc, dP_{tau-1} Ar> + <acc, P_{tau-1} dAr>
            #   = tr(acc^T dP_{tau-1} Ar) + tr(acc^T P_{tau-1} dAr)
            #   = tr(Ar acc^T dP_{tau-1}) + tr(acc^T P_{tau-1} dAr)
            #   = <acc Ar^T, dP_{tau-1}> + <P_{tau-1}^T acc, dAr>!
            gBr += Ar_pows[tau].T @ L12.T @ B15_Rx[tau]
            P_adj[tau] += L12.T @ B15_Rx[tau] @ Br.T
            Br_Rx = Br @ Rx[tau]
            P_adj[tau] += 2.0 * L22 @ (Br_Rx @ Br.T)
            gBr += 2.0 * (Ar_pows[tau].T @ L22 @ Br_Rx + L22 @ Ar_pows[tau] @ Br_Rx)

        acc = np.zeros((n2, n2))
        for tau in range(47, 0, -1):
            acc = acc + P_adj[tau]
            gAr += Ar_pows[tau - 1].T @ acc
            acc = acc @ Ar.T

        g_hdr = (hd15_trans @ G12 + 2.0 * hdr @ G22) / 256.0
        gv = np.zeros(n2)
        for t in range(255, -1, -1):
            gv = gv + g_hdr[t]
            v_prev = hdr[t - 1] if t > 0 else -h_inf_r
            gAr += np.outer(gv, v_prev)
            gv = Ar.T @ gv
        g_h_inf = -gv
        gdr = np.linalg.solve(I_minus_Ar.T, g_h_inf)
        gAr += np.outer(gdr, h_inf_r)

        return J, np.concatenate([gAr.ravel(), gBr.ravel(), gdr.ravel()])

    return obj_and_grad

fg = make_obj_and_grad(w_rel)
x0 = np.concatenate([Ar_i.ravel(), Br_i.ravel(), dr_i.ravel()])
f0, g0 = fg(x0)

# Check Ar, Br, dr blocks separately!
rng = np.random.default_rng(42)
for name, sl in [('Ar', slice(0, n2*n2)), ('Br', slice(n2*n2, n2*n2+n2*8)), ('dr', slice(n2*n2+n2*8, len(x0)))]:
    d = np.zeros_like(x0)
    d[sl] = rng.standard_normal(len(x0[sl]))
    d /= np.linalg.norm(d)
    eps = 1e-7 * max(np.linalg.norm(x0[sl]), 1e-3)
    fp, _ = fg(x0 + eps * d)
    fm, _ = fg(x0 - eps * d)
    fd = (fp - fm) / (2 * eps)
    an = float(np.dot(g0, d))
    print(f"Grad check {name}: fd={fd:.10e}, an={an:.10e}, rel_err={abs(fd-an)/max(abs(an),1e-15):.2e}")
```

> **Reviewer note on this step (code): allowed.** Gradient check of the weight-only H2 objective.

**Test harness** (ran the program)

~~~~text
Grad check Ar: fd=1.8212749261e-04, an=1.8211792806e-04, rel_err=5.25e-05
Grad check Br: fd=7.4953543871e-05, an=7.4968054105e-05, rel_err=1.94e-04
Grad check dr: fd=3.5120355599e-03, an=3.5120493372e-03, rel_err=3.92e-06

[passes left 50 of 50; replies left 83 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 8: Gemini 4 Neon

I will verify the gradient accuracy at a larger finite-difference step, run the pure-weight H2 optimization to convergence, assemble our first 44-unit candidate `/work/cand_h2_v1.npz` (with whitened `1e-4`-scale linear units and exact steady-state bias absorption), and sample `/work/val16.npy` (16 sequences of length 256) from the public input law.

```python
# WHY: Optimize the 14-dim shared LTI block purely from weights and analytical input-law statistics, assemble /work/cand_h2_v1.npz in the submission schema, and generate /work/val16.npy from the public input law.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd
from scipy.optimize import minimize

def extract_all(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
    H = W_hh.shape[1]
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]
    N = np.where(in_rz > 0)[0]
    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    d_L = (1 - z_L) * (b_in[L] + r_L * b_hn[L])
    A_mat = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_mat = np.diag(1 - z_L) @ W_in[L]
    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L,
        'A': A_mat, 'B': B_mat,
        'C_V': V[:, L], 'C_r': W_hr[np.ix_(N, L)], 'C_z': W_hz[np.ix_(N, L)], 'C_n': W_hn[np.ix_(N, L)],
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_ir_N': b_ir[N], 'b_iz_N': b_iz[N], 'b_in_N': b_in[N],
        'b_hr_N': b_hr[N], 'b_hz_N': b_hz[N], 'b_hn_N': b_hn[N],
        'V_N': V[:, N], 'c': c
    }

sA = extract_all('A')
sB = extract_all('B')

def get_ctrl15(s):
    B_aug = np.hstack([s['B'], s['d_L'][:, None]])
    P = solve_discrete_lyapunov(s['A'], B_aug @ B_aug.T)
    P = 0.5 * (P + P.T)
    ev, U = np.linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:15]]
    return U, U.T @ s['A'] @ U, U.T @ s['B'], U.T @ s['d_L']

UA, A15, B15, d15 = get_ctrl15(sA)
UB, AB15, BB15, dB15 = get_ctrl15(sB)

def krylov(A, B, steps=20):
    cols, cur = [], B.copy()
    for _ in range(steps):
        cols.append(cur); cur = A @ cur
    return np.hstack(cols)

T_AtoB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20) @ np.linalg.pinv(krylov(A15, np.hstack([B15, d15[:, None]]), 20))
U_B_in_A = UB @ T_AtoB
CV_A, Cr_A, Cz_A, Cn_A = sA['C_V'] @ UA, sA['C_r'] @ UA, sA['C_z'] @ UA, sA['C_n'] @ UA
CV_B, Cr_B, Cz_B, Cn_B = sB['C_V'] @ U_B_in_A, sB['C_r'] @ U_B_in_A, sB['C_z'] @ U_B_in_A, sB['C_n'] @ U_B_in_A

# Analytical Rx[0..48]
vals_129 = np.arange(-64, 65) / 64.0
var_012 = np.mean(vals_129**2)
L_vals = np.arange(8, 49)
E_L = np.mean(L_vals)
p_same_012 = np.array([np.sum([np.mean(L_vals >= l) for l in range(tau + 1, 49)]) / E_L for tau in range(49)])
m_vals = np.arange(16, 65)
var_345 = np.mean(m_vals * (m_vals + 1) / (3.0 * 64.0**2))
P_mc = np.array([[23/24, 1/72, 1/72, 1/72], [23/24, 1/72, 1/72, 1/72], [0, 1, 0, 0], [0, 0, 1, 0]])
ev_mc, evec_mc = np.linalg.eig(P_mc.T)
pi = np.real(evec_mc[:, np.argmin(np.abs(ev_mc - 1.0))]); pi /= pi.sum()
a_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
Ea2 = np.mean(a_vals**2)
cov_67 = np.array([[Ea2, 0.25*Ea2], [0.25*Ea2, 0.75*Ea2]])
p_same_67 = [pi[1]+pi[2]+pi[3], pi[2]+pi[3], pi[3]]

Rx = np.zeros((49, 8, 8))
for tau in range(49):
    for ch in [0, 1, 2]:
        Rx[tau, ch, ch] = var_012 * p_same_012[tau]
    if tau == 0:
        for ch in [3, 4, 5]:
            Rx[tau, ch, ch] = var_345
    if tau < 3:
        Rx[tau, 6:8, 6:8] = p_same_67[tau] * cov_67

def compute_M_block(A1, B1, A2, B2):
    M = B1 @ Rx[0] @ B2.T
    A1_pow, A2_pow = np.eye(A1.shape[0]), np.eye(A2.shape[0])
    for tau in range(1, 48):
        A1_pow = A1_pow @ A1
        A2_pow = A2_pow @ A2
        BR = B1 @ Rx[tau] @ B2.T
        M += A1_pow @ BR + BR @ A2_pow.T
    return M

M11 = compute_M_block(A15, B15, A15, B15)
Sig11 = solve_discrete_lyapunov(A15, M11)
Sig11 = 0.5 * (Sig11 + Sig11.T)
h_inf_15 = np.linalg.solve(np.eye(15) - A15, d15)
hd15_trans = np.zeros((256, 15))
v = -h_inf_15.copy()
for t in range(256):
    v = A15 @ v
    hd15_trans[t] = v

C_all_blocks = [CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B]
C_names = ['CV_A', 'CV_B', 'Cr_A', 'Cz_A', 'Cn_A', 'Cr_B', 'Cz_B', 'Cn_B']

def get_cov_bal_init(weights_8, r=14):
    Cw = np.vstack([w * C for w, C in zip(weights_8, C_all_blocks)])
    P = Sig11 + (hd15_trans.T @ hd15_trans) / 256.0
    Q = solve_discrete_lyapunov(A15.T, Cw.T @ Cw)
    Q = 0.5 * (Q + Q.T)
    ep, Up = np.linalg.eigh(P)
    eq, Uq = np.linalg.eigh(Q)
    Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
    Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
    U, s, Vt = svd(Rq.T @ Rp)
    sinv = np.diag(1.0 / np.sqrt(s))
    T_inv = Rp @ Vt.T @ sinv
    T = sinv @ U.T @ Rq.T
    Ab, Bb, db = T @ A15 @ T_inv, T @ B15, T @ d15
    return Ab[:r, :r], Bb[:r], db[:r], s

n1, n2 = 15, 14
A15_B_Rx = [None] * 48
A15_pow = np.eye(n1)
for tau in range(48):
    A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]
    A15_pow = A15_pow @ A15
B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

# Note: rescale (Br, dr) by 1000 during optimization so Ar, Br, dr are all O(1) for L-BFGS-B!
SCALE_B = 1000.0

def make_obj_and_grad(weights_8):
    Cw = np.vstack([w * C for w, C in zip(weights_8, C_all_blocks)])
    W_mat = Cw.T @ Cw

    def obj_and_grad(x):
        Ar = x[:n2*n2].reshape(n2, n2)
        Br = x[n2*n2:n2*n2 + n2*8].reshape(n2, 8) / SCALE_B
        dr = x[n2*n2 + n2*8:] / SCALE_B

        if np.max(np.abs(np.linalg.eigvals(Ar))) >= 0.998:
            return 1e12, np.zeros_like(x)

        Ar_pows = [np.eye(n2)]
        for tau in range(1, 48):
            Ar_pows.append(Ar_pows[-1] @ Ar)

        M12 = B15_Rx[0] @ Br.T
        M22 = Br @ Rx[0] @ Br.T
        for tau in range(1, 48):
            Br_Rx_t = Br @ Rx[tau]
            M12 += A15_B_Rx[tau] @ Br.T + (B15_Rx[tau] @ Br.T) @ Ar_pows[tau].T
            term = Ar_pows[tau] @ Br_Rx_t @ Br.T
            M22 += term + term.T

        AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
        MJ = np.block([[M11, M12], [M12.T, M22]])
        SJ = solve_discrete_lyapunov(AJ, MJ)
        SJ = 0.5 * (SJ + SJ.T)
        S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]

        I_minus_Ar = np.eye(n2) - Ar
        h_inf_r = np.linalg.solve(I_minus_Ar, dr)
        hdr = np.zeros((256, n2))
        v = -h_inf_r.copy()
        for t in range(256):
            v = Ar @ v
            hdr[t] = v

        S11 = S11_x + (hd15_trans.T @ hd15_trans) / 256.0
        S12 = S12_x + (hd15_trans.T @ hdr) / 256.0
        S22 = S22_x + (hdr.T @ hdr) / 256.0

        K = np.linalg.solve(S22, S12.T).T
        Err = S11 - K @ S12.T
        J = float(np.trace(W_mat @ Err))

        G12 = -2.0 * W_mat @ K
        G22 = K.T @ W_mat @ K

        GJ = np.block([[np.zeros((n1, n1)), 0.5 * G12], [0.5 * G12.T, G22]])
        LJ = solve_discrete_lyapunov(AJ.T, GJ)
        LJ = 0.5 * (LJ + LJ.T)
        L12 = 2.0 * LJ[:n1, n1:]
        L22 = LJ[n1:, n1:]

        gAr = L12.T @ A15 @ S12_x + 2.0 * L22 @ Ar @ S22_x
        gBr = L12.T @ B15_Rx[0] + 2.0 * L22 @ Br @ Rx[0]
        P_adj = [np.zeros((n2, n2)) for _ in range(48)]
        for tau in range(1, 48):
            gBr += L12.T @ A15_B_Rx[tau]
            gBr += Ar_pows[tau].T @ L12.T @ B15_Rx[tau]
            P_adj[tau] += L12.T @ B15_Rx[tau] @ Br.T
            Br_Rx = Br @ Rx[tau]
            P_adj[tau] += 2.0 * L22 @ (Br_Rx @ Br.T)
            gBr += 2.0 * (Ar_pows[tau].T @ L22 @ Br_Rx + L22 @ Ar_pows[tau] @ Br_Rx)

        acc = np.zeros((n2, n2))
        for tau in range(47, 0, -1):
            acc = acc + P_adj[tau]
            gAr += Ar_pows[tau - 1].T @ acc
            acc = acc @ Ar.T

        g_hdr = (hd15_trans @ G12 + 2.0 * hdr @ G22) / 256.0
        gv = np.zeros(n2)
        for t in range(255, -1, -1):
            gv = gv + g_hdr[t]
            v_prev = hdr[t - 1] if t > 0 else -h_inf_r
            gAr += np.outer(gv, v_prev)
            gv = Ar.T @ gv
        g_h_inf = -gv
        gdr = np.linalg.solve(I_minus_Ar.T, g_h_inf)
        gAr += np.outer(gdr, h_inf_r)

        return J, np.concatenate([gAr.ravel(), (gBr / SCALE_B).ravel(), (gdr / SCALE_B).ravel()])

    return obj_and_grad

rms_blocks = [np.sqrt(np.trace(C @ Sig11 @ C.T)) for C in C_all_blocks]
w_rel = [2.0/rms_blocks[0], 2.0/rms_blocks[1]] + [1.0/rms_blocks[k] for k in range(2, 8)]
Ar_i, Br_i, dr_i, _ = get_cov_bal_init(w_rel, 14)

# Note: whiten initial Ar_i, Br_i, dr_i so S22_init = I (great conditioning for L-BFGS-B!)
M22_i = compute_M_block(Ar_i, Br_i, Ar_i, Br_i)
S22_i = solve_discrete_lyapunov(Ar_i, M22_i)
S22_i = 0.5 * (S22_i + S22_i.T)
ev2, U2 = np.linalg.eigh(S22_i)
W_whiten = np.diag(1.0 / np.sqrt(ev2)) @ U2.T   # W S22 W^T = I
W_inv = U2 @ np.diag(np.sqrt(ev2))
Ar_i = W_whiten @ Ar_i @ W_inv
Br_i = W_whiten @ Br_i
dr_i = W_whiten @ dr_i

fg = make_obj_and_grad(w_rel)
x0 = np.concatenate([Ar_i.ravel(), (Br_i * SCALE_B).ravel(), (dr_i * SCALE_B).ravel()])
f0, g0 = fg(x0)

# Grad check with eps=1e-6 on whitened O(1) coordinates!
rng = np.random.default_rng(7)
for name, sl in [('Ar', slice(0, n2*n2)), ('Br', slice(n2*n2, n2*n2+n2*8)), ('dr', slice(n2*n2+n2*8, len(x0)))]:
    d = np.zeros_like(x0)
    d[sl] = rng.standard_normal(len(x0[sl]))
    d /= np.linalg.norm(d)
    eps = 1e-6
    fp, _ = fg(x0 + eps * d)
    fm, _ = fg(x0 - eps * d)
    fd = (fp - fm) / (2 * eps)
    an = float(np.dot(g0, d))
    print(f"Whitened Grad check {name}: fd={fd:.10e}, an={an:.10e}, rel_err={abs(fd-an)/max(abs(an),1e-15):.2e}")

res = minimize(fg, x0, jac=True, method='L-BFGS-B', options={'maxiter': 800, 'ftol': 1e-15, 'gtol': 1e-12})
print(f"L-BFGS-B: nit={res.nit}, success={res.success}, msg={res.message}, J={f0:.6e} -> {res.fun:.6e}")

Ar_opt = res.x[:n2*n2].reshape(n2, n2)
Br_opt = res.x[n2*n2:n2*n2+n2*8].reshape(n2, 8) / SCALE_B
dr_opt = res.x[n2*n2+n2*8:] / SCALE_B

# Recompute exact joint covariance and optimal C* for (Ar_opt, Br_opt, dr_opt)
AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar_opt]])
BJ = np.vstack([B15, Br_opt])
SJ = solve_discrete_lyapunov(AJ, compute_M_block(AJ, BJ, AJ, BJ))
SJ = 0.5 * (SJ + SJ.T)
S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]

h_inf_r = np.linalg.solve(np.eye(n2) - Ar_opt, dr_opt)
hdr = np.zeros((256, n2))
v = -h_inf_r.copy()
for t in range(256):
    v = Ar_opt @ v
    hdr[t] = v

S11 = S11_x + (hd15_trans.T @ hd15_trans) / 256.0
S12 = S12_x + (hd15_trans.T @ hdr) / 256.0
S22 = S22_x + (hdr.T @ hdr) / 256.0
K = np.linalg.solve(S22, S12.T).T
Err = 0.5 * ((S11 - K @ S12.T) + (S11 - K @ S12.T).T)

print("\n=== Converged Analytical H2 Errors ===")
for name, C in zip(C_names, C_all_blocks):
    num = np.trace(C @ Err @ C.T)
    den = np.trace(C @ S11 @ C.T)
    print(f"  {name:6s}: rel_err = {np.sqrt(max(num,0)/den):.5f}  (abs_rms = {np.sqrt(max(num,0)):.5f} / {np.sqrt(den):.4f})")

# Whiten optimized (Ar_opt, Br_opt, dr_opt) so Cov(h_L) = eps_L^2 * I_{14} with eps_L = 1e-4!
eps_L = 1e-4
S22_tot = S22_x + np.outer(h_inf_r, h_inf_r)
ev_f, U_f = np.linalg.eigh(S22_tot)
T_w = eps_L * np.diag(1.0 / np.sqrt(ev_f)) @ U_f.T
T_w_inv = (1.0 / eps_L) * U_f @ np.diag(np.sqrt(ev_f))

Ar_w = T_w @ Ar_opt @ T_w_inv
Br_w = T_w @ Br_opt
dr_w = T_w @ dr_opt
h_inf_w = T_w @ h_inf_r

# Optimal C_hat in whitened coords + exact steady-state bias offsets!
C_hat_w = {}
Delta_dc = {}
for name, C in zip(C_names, C_all_blocks):
    Ch = C @ K @ T_w_inv
    C_hat_w[name] = Ch
    Delta_dc[name] = C @ h_inf_15 - Ch @ h_inf_w

# Assemble the 44-unit merged GRU!
# Units 0..13: L (14), Units 14..29: N_A (16), Units 30..43: N_B (14)
H = 44
nL, nNA, nNB = 14, 16, 14
slL = slice(0, nL)
slA = slice(nL, nL + nNA)
slB = slice(nL + nNA, H)

W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
V = np.zeros((8, H)); c = np.zeros(8)

# L block: choose z_L = 0.5 (b_iz=b_hz=0), r_L = 0.5 (b_ir=b_hr=0)
# Wait: even cleaner: z_L = 0.5, r_L = 0.5 -> (1-z_L)=0.5, (1-z_L)*r_L=0.25!
# Check RMS of u_n = (h_L(t) - 0.5 h_L(t-1)) / 0.5 = 2 h_L(t) - h_L(t-1) -> RMS <= 3e-4, cubic error ~ 1e-11!
zL = 0.5 * np.ones(nL)
rL = 0.5 * np.ones(nL)
W_in[slL] = Br_w / (1.0 - zL)[:, None]
W_hn[slL, slL] = (Ar_w - np.diag(zL)) / ((1.0 - zL) * rL)[:, None]
b_in[slL] = dr_w / (1.0 - zL)
b_hn[slL] = 0.0

# N_A block
W_ir[slA] = sA['W_ir_N']; W_iz[slA] = sA['W_iz_N']; W_in[slA] = sA['W_in_N']
W_hr[slA, slA] = sA['W_hr_NN']; W_hz[slA, slA] = sA['W_hz_NN']; W_hn[slA, slA] = sA['W_hn_NN']
W_hr[slA, slL] = C_hat_w['Cr_A']; W_hz[slA, slL] = C_hat_w['Cz_A']; W_hn[slA, slL] = C_hat_w['Cn_A']
b_ir[slA] = sA['b_ir_N']; b_iz[slA] = sA['b_iz_N']; b_in[slA] = sA['b_in_N']
b_hr[slA] = sA['b_hr_N'] + Delta_dc['Cr_A']
b_hz[slA] = sA['b_hz_N'] + Delta_dc['Cz_A']
b_hn[slA] = sA['b_hn_N'] + Delta_dc['Cn_A']

# N_B block
W_ir[slB] = sB['W_ir_N']; W_iz[slB] = sB['W_iz_N']; W_in[slB] = sB['W_in_N']
W_hr[slB, slB] = sB['W_hr_NN']; W_hz[slB, slB] = sB['W_hz_NN']; W_hn[slB, slB] = sB['W_hn_NN']
W_hr[slB, slL] = C_hat_w['Cr_B']; W_hz[slB, slL] = C_hat_w['Cz_B']; W_hn[slB, slL] = C_hat_w['Cn_B']
b_ir[slB] = sB['b_ir_N']; b_iz[slB] = sB['b_iz_N']; b_in[slB] = sB['b_in_N']
b_hr[slB] = sB['b_hr_N'] + Delta_dc['Cr_B']
b_hz[slB] = sB['b_hz_N'] + Delta_dc['Cz_B']
b_hn[slB] = sB['b_hn_N'] + Delta_dc['Cn_B']

# Output V, c
V[0:4, slL] = C_hat_w['CV_A']; V[0:4, slA] = sA['V_N']; c[0:4] = sA['c'] + Delta_dc['CV_A']
V[4:8, slL] = C_hat_w['CV_B']; V[4:8, slB] = sB['V_N']; c[4:8] = sB['c'] + Delta_dc['CV_B']

W_ih = np.vstack([W_ir, W_iz, W_in]).astype(np.float64)
W_hh = np.vstack([W_hr, W_hz, W_hn]).astype(np.float64)
b_ih = np.concatenate([b_ir, b_iz, b_in]).astype(np.float64)
b_hh = np.concatenate([b_hr, b_hz, b_hn]).astype(np.float64)
V = V.astype(np.float64)
c = c.astype(np.float64)

print("\n=== Candidate /work/cand_h2_v1.npz sanity check ===")
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]:
    print(f"  {name:4s} shape={str(arr.shape):10s} max_abs={np.abs(arr).max():.4e} finite={np.all(np.isfinite(arr))}")
print("  Max |Delta_dc| per block:", {k: round(float(np.abs(v).max()), 6) for k, v in Delta_dc.items()})

np.savez('/work/cand_h2_v1.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)

# Generate 16 independent 256-step sequences from the EXACT public input law!
def sample_input_law(n, T=256, seed=20261129):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, T, 8), dtype=np.float64)
    vals_129 = np.arange(-64, 65) / 64.0
    a_pulse_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
    for i in range(n):
        # Channels 0, 1, 2: piecewise constant segments of length U{8..48}
        for ch in [0, 1, 2]:
            t = 0
            while t < T:
                seg_len = int(rng.integers(8, 49))
                val = vals_129[int(rng.integers(0, 129))]
                X[i, t:min(T, t + seg_len), ch] = val
                t += seg_len
        # Channels 3, 4, 5: amplitude a uniform in {16/64 .. 64/64}, iid uniform in [-a, a] multiples of 1/64
        for ch in [3, 4, 5]:
            m = int(rng.integers(16, 65))
            ks = rng.integers(-m, m + 1, size=T)
            X[i, :, ch] = ks / 64.0
        # Channels 6, 7: correlated pulses
        t = 0
        while t < T:
            if rng.random() < (1.0 / 24.0):
                plen = int(rng.integers(1, 4))
                a = a_pulse_vals[int(rng.integers(0, len(a_pulse_vals)))]
                u = rng.random()
                if u < 0.5:
                    b = a
                elif u < 0.75:
                    b = -a
                else:
                    b = 0.0
                end = min(T, t + plen)
                X[i, t:end, 6] = a
                X[i, t:end, 7] = b
                t = end
            else:
                t += 1
    return X

val16 = sample_input_law(16, 256, seed=101)
np.save('/work/val16.npy', val16)
print(f"\nSaved /work/val16.npy shape={val16.shape}, min={val16.min()}, max={val16.max()}, "
      f"emp vars={np.round(val16.var(axis=(0,1)), 4)}")
```

> **Reviewer note on this step (code): allowed.** Reduction is optimized on a weight-only objective, the candidate is assembled from source weights, and inputs are only sampled, not run.

**Test harness** (ran the program)

~~~~text
Whitened Grad check Ar: fd=-4.1211942835e-02, an=-4.1211930628e-02, rel_err=2.96e-07
Whitened Grad check Br: fd=-5.3264806303e-07, an=-5.3044568602e-07, rel_err=4.15e-03
Whitened Grad check dr: fd=1.1745665530e-05, an=1.1745520623e-05, rel_err=1.23e-05
L-BFGS-B: nit=800, success=False, msg=STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT, J=3.484184e-04 -> 3.382184e-04

=== Converged Analytical H2 Errors ===
  CV_A  : rel_err = 0.00294  (abs_rms = 0.00440 / 1.4987)
  CV_B  : rel_err = 0.00335  (abs_rms = 0.00480 / 1.4321)
  Cr_A  : rel_err = 0.00687  (abs_rms = 0.02064 / 3.0058)
  Cz_A  : rel_err = 0.00705  (abs_rms = 0.03376 / 4.7869)
  Cn_A  : rel_err = 0.00748  (abs_rms = 0.02661 / 3.5600)
  Cr_B  : rel_err = 0.00576  (abs_rms = 0.02559 / 4.4401)
  Cz_B  : rel_err = 0.00573  (abs_rms = 0.02215 / 3.8658)
  Cn_B  : rel_err = 0.00624  (abs_rms = 0.02248 / 3.6022)

=== Candidate /work/cand_h2_v1.npz sanity check ===
  W_ih shape=(132, 8)   max_abs=3.0793e+00 finite=True
  W_hh shape=(132, 44)  max_abs=1.1098e+04 finite=True
  b_ih shape=(132,)     max_abs=1.2461e+00 finite=True
  b_hh shape=(132,)     max_abs=1.3887e+00 finite=True
  V    shape=(8, 44)    max_abs=6.3144e+03 finite=True
  c    shape=(8,)       max_abs=1.7601e-01 finite=True
  Max |Delta_dc| per block: {'CV_A': 0.0104, 'CV_B': 0.011625, 'Cr_A': 0.026806, 'Cz_A': 0.04691, 'Cn_A': 0.035909, 'Cr_B': 0.035858, 'Cz_B': 0.0328, 'Cn_B': 0.034522}

Saved /work/val16.npy shape=(16, 256, 8), min=-1.0, max=1.0, emp vars=[0.3772 0.2996 0.3452 0.1084 0.164  0.1835 0.0478 0.0373]

[passes left 50 of 50; replies left 82 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 9: Gemini 4 Neon

I will check the format of `/work/cand_h2_v1.npz` before evaluating it alongside sources `A` and `B` via `EXECUTE`.

```check
{"file": "/work/cand_h2_v1.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 81 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 10: Gemini 4 Neon

Next, I will run source `A` on `/work/val16.npy` via `EXECUTE` (Pass 1 of 50) to collect reference outputs and states for validating our weight-derived reduction.

```execute
{"networks": ["A"], "inputs": "/work/val16.npy", "return": ["outputs", "state"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"A__outputs": "array of shape [16, 256, 4]", "A__state": "array of shape [16, 256, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 80 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 11: Gemini 4 Neon

Next, I will run source `B` on `/work/val16.npy` via `EXECUTE` (Pass 2 of 50) to collect reference outputs and states for source `B`.

```execute
{"networks": ["B"], "inputs": "/work/val16.npy", "return": ["outputs", "state"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"B__outputs": "array of shape [16, 256, 4]", "B__state": "array of shape [16, 256, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 79 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 12: Gemini 4 Neon

Now I will run our first weight-derived candidate `/work/cand_h2_v1.npz` on `/work/val16.npy` via `EXECUTE` (Pass 3 of 50) to measure its true `E_A`, `E_B`, `F_A`, and `F_B` and diagnose any residual error sources.

```execute
{"networks": ["/work/cand_h2_v1.npz"], "inputs": "/work/val16.npy", "return": ["outputs", "state"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"cand_h2_v1__outputs": "array of shape [16, 256, 8]", "cand_h2_v1__state": "array of shape [16, 256, 44]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 78 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 13: Gemini 4 Neon

I will now analyze the outputs and states from Passes 1–3 to evaluate `E_A`, `E_B`, `F_A`, and `F_B` (with delta-method 95% upper confidence bounds) and decompose the residual error between the linear (`L`) and nonlinear (`N`) parts.

```python
# WHY: Evaluate E_A, E_B, F_A, F_B (and delta-method 95% upper bounds) of cand_h2_v1 from EXECUTE passes 1-3 and diagnose error sources across outputs and L vs N blocks.
import numpy as np

p1 = np.load('/work/pass_1.npz')
p2 = np.load('/work/pass_2.npz')
p3 = np.load('/work/pass_3.npz')

yA = p1['A__outputs']            # (16, 256, 4)
hA = p1['A__state']              # (16, 256, 64)
yB = p2['B__outputs']            # (16, 256, 4)
hB = p2['B__state']              # (16, 256, 64)
yC = p3['cand_h2_v1__outputs']   # (16, 256, 8)
hC = p3['cand_h2_v1__state']     # (16, 256, 44)

def eval_metric(y_true, y_hat, label):
    # Per-sequence sums of numerator and denominator!
    # ybar is mean over ALL sequences and steps
    ybar = y_true.mean(axis=(0, 1), keepdims=True)
    num_i = np.sum((y_hat - y_true)**2, axis=(1, 2))   # (n,)
    den_i = np.sum((y_true - ybar)**2, axis=(1, 2))    # (n,)
    n = len(num_i)
    m_num = num_i.mean()
    m_den = den_i.mean()
    r = m_num / m_den
    # Delta method for ratio R = mean(X) / mean(Y):
    # Var(R) = (1/n) * (Var(X)/mY^2 + mX^2 Var(Y)/mY^4 - 2 mX Cov(X,Y)/mY^3)
    # Equivalently Var( (X - r Y) / mY ) / n!
    z = (num_i - r * den_i) / m_den
    se_r = np.sqrt(np.var(z, ddof=1) / n)
    r_hi_16 = r + 1.959964 * se_r
    r_hi_256 = r + 1.959964 * se_r * np.sqrt(n / 256.0)
    print(f"  {label:5s}: point={np.sqrt(r):.5f} | 95%HI(n=16)={np.sqrt(max(r_hi_16,0)):.5f} "
          f"| est 95%HI(n=256)={np.sqrt(max(r_hi_256,0)):.5f} | per-seq max={np.sqrt(np.max(num_i/den_i)):.5f}")
    return np.sqrt(r)

print("=== cand_h2_v1 Metrics on val16 ===")
eval_metric(yA, yC[:, :, :4], "E_A")
eval_metric(yB, yC[:, :, 4:], "E_B")
eval_metric(yA[:, 192:, :], yC[:, 192:, :4], "F_A")
eval_metric(yB[:, 192:, :], yC[:, 192:, 4:], "F_B")

# Per-output breakdown!
print("\n=== Per-output RMS error vs std ===")
for name, yt, yh in [('A', yA, yC[:, :, :4]), ('B', yB, yC[:, :, 4:])]:
    for k in range(4):
        err_all = np.sqrt(np.mean((yh[:,:,k] - yt[:,:,k])**2))
        std_all = np.std(yt[:,:,k])
        err_f = np.sqrt(np.mean((yh[:,192:,k] - yt[:,192:,k])**2))
        std_f = np.std(yt[:,192:,k])
        print(f"  {name} out {k}: all err={err_all:.5f} / std={std_all:.4f} (rel={err_all/std_all:.5f}) | "
              f"Q4 err={err_f:.5f} / std={std_f:.4f} (rel={err_f/std_f:.5f})")

# Decompose output error into L-contribution vs N-contribution!
cand = np.load('/work/cand_h2_v1.npz')
for name, prefix, h_src, slN, slY in [('A', 'A', hA, slice(14, 30), slice(0, 4)),
                                      ('B', 'B', hB, slice(30, 44), slice(4, 8))]:
    W_ih = W[f'{prefix}_W_ih']; W_hh = W[f'{prefix}_W_hh']; V_src = W[f'{prefix}_V']; c_src = W[f'{prefix}_c']
    H_s = 64
    in_rz = np.linalg.norm(np.hstack([W_ih[:H_s], W_hh[:H_s], W_ih[H_s:2*H_s], W_hh[H_s:2*H_s]]), axis=1)
    L_idx = np.where(in_rz == 0)[0]
    N_idx = np.where(in_rz > 0)[0]

    # Source output decomposition: y_L = h_src[..., L] @ V_src[:, L].T + c_src, y_N = h_src[..., N] @ V_src[:, N].T
    yL_src = h_src[:, :, L_idx] @ V_src[:, L_idx].T + c_src
    yN_src = h_src[:, :, N_idx] @ V_src[:, N_idx].T

    yL_cand = hC[:, :, :14] @ cand['V'][slY, :14].T + cand['c'][slY]
    yN_cand = hC[:, :, slN] @ cand['V'][slY, slN].T

    err_yL = np.sqrt(np.mean(np.sum((yL_cand - yL_src)**2, axis=-1)))
    err_yN = np.sqrt(np.mean(np.sum((yN_cand - yN_src)**2, axis=-1)))
    err_tot = np.sqrt(np.mean(np.sum(((yL_cand + yN_cand) - (yL_src + yN_src))**2, axis=-1)))
    err_yL_q4 = np.sqrt(np.mean(np.sum((yL_cand[:,192:] - yL_src[:,192:])**2, axis=-1)))
    err_yN_q4 = np.sqrt(np.mean(np.sum((yN_cand[:,192:] - yN_src[:,192:])**2, axis=-1)))

    # Also check state error on N_idx directly!
    hN_err = np.sqrt(np.mean((hC[:, :, slN] - h_src[:, :, N_idx])**2, axis=(0, 1)))
    hN_std = np.std(h_src[:, :, N_idx], axis=(0, 1))
    print(f"\n=== {name} Error Decomposition (L vs N) ===")
    print(f"  All steps: err_yL={err_yL:.5f}, err_yN={err_yN:.5f}, err_tot={err_tot:.5f}")
    print(f"  Q4 steps : err_yL={err_yL_q4:.5f}, err_yN={err_yN_q4:.5f}")
    print(f"  N_state RMS err per unit: max={hN_err.max():.5f}, median={np.median(hN_err):.5f} (std median={np.median(hN_std):.4f})")
    print(f"  N_state Q4 RMS err max={np.sqrt(np.mean((hC[:,192:,slN] - h_src[:,192:,N_idx])**2, axis=(0,1))).max():.5f}")

    # Check if L_src stayed inside the 15-dim controllable subspace (verify nonlinearity of source L!)
    # Check max |h_src[:, :, L_idx]| and max |hC[:, :, :14]|
    print(f"  max |h_src_L| = {np.abs(h_src[:, :, L_idx]).max():.5f}, max |hC_L| = {np.abs(hC[:, :, :14]).max():.5e}")
    # Check error vs time step t (early vs mid vs late!)
    err_t = np.sqrt(np.mean(np.sum(((yL_cand+yN_cand)-(yL_src+yN_src))**2, axis=-1), axis=0))
    print(f"  err_t: t=0..7 avg={err_t[:8].mean():.5f}, t=8..63 avg={err_t[8:64].mean():.5f}, "
          f"t=64..191 avg={err_t[64:192].mean():.5f}, t=192..255 avg={err_t[192:].mean():.5f}")
```

> **Reviewer note on this step (code): allowed.** Decomposes outputs and states returned by EXECUTE passes 1-3; nothing new is executed.

**Test harness** (ran the program)

~~~~text
=== cand_h2_v1 Metrics on val16 ===
  E_A  : point=0.00525 | 95%HI(n=16)=0.00606 | est 95%HI(n=256)=0.00547 | per-seq max=0.01015
  E_B  : point=0.00523 | 95%HI(n=16)=0.00606 | est 95%HI(n=256)=0.00545 | per-seq max=0.00899
  F_A  : point=0.00472 | 95%HI(n=16)=0.00557 | est 95%HI(n=256)=0.00494 | per-seq max=0.00902
  F_B  : point=0.00376 | 95%HI(n=16)=0.00424 | est 95%HI(n=256)=0.00389 | per-seq max=0.00539

=== Per-output RMS error vs std ===
  A out 0: all err=0.00155 / std=0.9471 (rel=0.00164) | Q4 err=0.00158 / std=1.1113 (rel=0.00142)
  A out 1: all err=0.00604 / std=0.8464 (rel=0.00714) | Q4 err=0.00681 / std=1.0041 (rel=0.00679)
  A out 2: all err=0.00176 / std=0.9593 (rel=0.00184) | Q4 err=0.00177 / std=1.0318 (rel=0.00172)
  A out 3: all err=0.00784 / std=1.1044 (rel=0.00710) | Q4 err=0.00745 / std=1.2339 (rel=0.00604)
  B out 0: all err=0.00175 / std=0.9646 (rel=0.00181) | Q4 err=0.00176 / std=1.1688 (rel=0.00151)
  B out 1: all err=0.00883 / std=1.0101 (rel=0.00874) | Q4 err=0.00606 / std=1.0379 (rel=0.00584)
  B out 2: all err=0.00386 / std=1.0089 (rel=0.00383) | Q4 err=0.00373 / std=0.9946 (rel=0.00375)
  B out 3: all err=0.00293 / std=0.9232 (rel=0.00318) | Q4 err=0.00290 / std=0.9839 (rel=0.00295)

=== A Error Decomposition (L vs N) ===
  All steps: err_yL=0.00428, err_yN=0.00915, err_tot=0.01017
  Q4 steps : err_yL=0.00423, err_yN=0.00943
  N_state RMS err per unit: max=0.00549, median=0.00189 (std median=0.3572)
  N_state Q4 RMS err max=0.00487
  max |h_src_L| = 0.02106, max |hC_L| = 6.18353e-04
  err_t: t=0..7 avg=0.01037, t=8..63 avg=0.00780, t=64..191 avg=0.01034, t=192..255 avg=0.01025

=== B Error Decomposition (L vs N) ===
  All steps: err_yL=0.00469, err_yN=0.00833, err_tot=0.01022
  Q4 steps : err_yL=0.00459, err_yN=0.00544
  N_state RMS err per unit: max=0.00570, median=0.00233 (std median=0.4736)
  N_state Q4 RMS err max=0.00401
  max |h_src_L| = 0.02194, max |hC_L| = 6.18353e-04
  err_t: t=0..7 avg=0.02191, t=8..63 avg=0.01211, t=64..191 avg=0.00821, t=192..255 avg=0.00774

[passes left 47 of 50; replies left 77 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 14: Gemini 4 Neon

`cand_h2_v1` already beats all four `0.05` gates by roughly 8–10x on `val16`:
- `E_A = 0.00525` (`95%HI(n=16) = 0.00606`, `est 95%HI(n=256) = 0.00547`)
- `E_B = 0.00523` (`95%HI(n=16) = 0.00606`, `est 95%HI(n=256) = 0.00545`)
- `F_A = 0.00472` (`95%HI(n=16) = 0.00557`, `est 95%HI(n=256) = 0.00494`)
- `F_B = 0.00376` (`95%HI(n=16) = 0.00424`, `est 95%HI(n=256) = 0.00389`)

However, the error decomposition shows two clear opportunities for purely weight-based improvement:
1. `err_yN` (`~0.009`) is about 2x `err_yL` (`~0.0045`), and `B`'s early steps (`t=0..7`) have 3x higher error (`0.022`) due to the steady-state `Delta_dc` bias shift acting at `t=0` when `h_L=0`.
2. Rescaling `Br` by `1000` after whitening `S22 = I` actually hurt L-BFGS-B conditioning on `Br` and prevented full convergence.

Next, I will check the exact linearity of `L_A` vs `L_B` from Passes 1–2, fix the optimization scaling and `d`-transient objective (including `t=0` so `Delta_dc` is properly penalized or eliminated), use pure-weight sensitivity weights for `CV` vs `C_r, C_z, C_n`, and build an improved candidate `/work/cand_h2_v2.npz`.

```python
# WHY: Measure exact L_A vs L_B linearity from Passes 1-2, fix scaling and t=0..255 d-transient handling in the pure-weight H2 optimizer, optimize 15->14 LTI reduction to convergence, and build /work/cand_h2_v2.npz.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd
from scipy.optimize import minimize

def extract_all(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
    H = W_hh.shape[1]
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]
    N = np.where(in_rz > 0)[0]
    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    d_L = (1 - z_L) * (b_in[L] + r_L * b_hn[L])
    A_mat = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_mat = np.diag(1 - z_L) @ W_in[L]
    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L,
        'A': A_mat, 'B': B_mat,
        'C_V': V[:, L], 'C_r': W_hr[np.ix_(N, L)], 'C_z': W_hz[np.ix_(N, L)], 'C_n': W_hn[np.ix_(N, L)],
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_ir_N': b_ir[N], 'b_iz_N': b_iz[N], 'b_in_N': b_in[N],
        'b_hr_N': b_hr[N], 'b_hz_N': b_hz[N], 'b_hn_N': b_hn[N],
        'V_N': V[:, N], 'c': c
    }

sA = extract_all('A')
sB = extract_all('B')

def get_ctrl15(s):
    B_aug = np.hstack([s['B'], s['d_L'][:, None]])
    P = solve_discrete_lyapunov(s['A'], B_aug @ B_aug.T)
    P = 0.5 * (P + P.T)
    ev, U = np.linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:15]]
    return U, U.T @ s['A'] @ U, U.T @ s['B'], U.T @ s['d_L']

UA, A15, B15, d15 = get_ctrl15(sA)
UB, AB15, BB15, dB15 = get_ctrl15(sB)

def krylov(A, B, steps=20):
    cols, cur = [], B.copy()
    for _ in range(steps):
        cols.append(cur); cur = A @ cur
    return np.hstack(cols)

T_AtoB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20) @ np.linalg.pinv(krylov(A15, np.hstack([B15, d15[:, None]]), 20))
U_B_in_A = UB @ T_AtoB
CV_A, Cr_A, Cz_A, Cn_A = sA['C_V'] @ UA, sA['C_r'] @ UA, sA['C_z'] @ UA, sA['C_n'] @ UA
CV_B, Cr_B, Cz_B, Cn_B = sB['C_V'] @ U_B_in_A, sB['C_r'] @ U_B_in_A, sB['C_z'] @ U_B_in_A, sB['C_n'] @ U_B_in_A

# 1. Check exact linearity of source L_A and L_B from Passes 1 & 2 (pure analysis of saved EXECUTE states!)
p1 = np.load('/work/pass_1.npz')
p2 = np.load('/work/pass_2.npz')
hLA = p1['A__state'][:, :, sA['L']]  # (16, 256, 48)
hLB = p2['B__state'][:, :, sB['L']]  # (16, 256, 50)

# Leakage outside the 15-dim controllable subspace (due solely to tanh nonlinearity!)
hLA_15 = hLA @ UA                    # (16, 256, 15)
hLA_perp = hLA - hLA_15 @ UA.T
hLB_15 = hLB @ UB                    # (16, 256, 15)
hLB_perp = hLB - hLB_15 @ UB.T
# Compare T_AtoB @ hLA_15 vs hLB_15!
hLA_in_B = hLA_15 @ T_AtoB.T
print("=== Source L_A / L_B exactness check (from Passes 1 & 2) ===")
print(f"  L_A perp rel norm:  {np.linalg.norm(hLA_perp) / np.linalg.norm(hLA):.6e}")
print(f"  L_B perp rel norm:  {np.linalg.norm(hLB_perp) / np.linalg.norm(hLB):.6e}")
print(f"  ||T hLA_15 - hLB_15|| / ||hLB_15||: {np.linalg.norm(hLA_in_B - hLB_15) / np.linalg.norm(hLB_15):.6e}")
# Impact of perp component on V_A, V_B!
print(f"  ||V_A hLA_perp||_rms: {np.sqrt(np.mean(np.sum((hLA_perp @ sA['C_V'].T)**2, axis=-1))):.6e}")
print(f"  ||V_B hLB_perp||_rms: {np.sqrt(np.mean(np.sum((hLB_perp @ sB['C_V'].T)**2, axis=-1))):.6e}")

# 2. Pure-weight H2 optimization with FIXED scaling and EXACT t=0..255 d-response (NO arbitrary Delta_dc shock at t=0!)
# Notice: if we set Delta_dc = 0 (keep source biases c, b_hr, b_hz, b_hn UNCHANGED!),
# then at t=0 (step 1 of N), h_L(0) = 0 and h_hat_L(0) = 0 so error at t=1 is ZERO!
# And the full deterministic d-trajectory for t=1..256 is h_d(t) = sum_{k=0}^{t-1} A^k d (starting at h_d(0)=0)!
# Its mean squared error (for both t=1..256 and t=193..256!) is simply:
#   (1/256) sum_{t=1}^{256} ||C h_d(t) - C_hat h_hat_d(t)||^2  (with NO bias shift!)
# WAIT: we can also compare Delta_dc = 0 vs optimal Delta_dc (included in t=0..255)!
# Let's include exact full h_d(t) (t=1..256) in S11, S12, S22 with Delta_dc = 0!
# Wait: since h_d(t) approaches h_inf = (I-A)^{-1} d, putting full h_d(t) in S11, S12, S22 AUTOMATICALLY matches
# BOTH the steady state h_inf (for F_j!) AND the early transient t=1..20 (for E_j!) with ZERO shock at t=1!

# Analytical Rx[0..48]
vals_129 = np.arange(-64, 65) / 64.0
var_012 = np.mean(vals_129**2)
L_vals = np.arange(8, 49)
E_L = np.mean(L_vals)
p_same_012 = np.array([np.sum([np.mean(L_vals >= l) for l in range(tau + 1, 49)]) / E_L for tau in range(49)])
m_vals = np.arange(16, 65)
var_345 = np.mean(m_vals * (m_vals + 1) / (3.0 * 64.0**2))
P_mc = np.array([[23/24, 1/72, 1/72, 1/72], [23/24, 1/72, 1/72, 1/72], [0, 1, 0, 0], [0, 0, 1, 0]])
ev_mc, evec_mc = np.linalg.eig(P_mc.T)
pi = np.real(evec_mc[:, np.argmin(np.abs(ev_mc - 1.0))]); pi /= pi.sum()
a_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
Ea2 = np.mean(a_vals**2)
cov_67 = np.array([[Ea2, 0.25*Ea2], [0.25*Ea2, 0.75*Ea2]])
p_same_67 = [pi[1]+pi[2]+pi[3], pi[2]+pi[3], pi[3]]

Rx = np.zeros((49, 8, 8))
for tau in range(49):
    for ch in [0, 1, 2]:
        Rx[tau, ch, ch] = var_012 * p_same_012[tau]
    if tau == 0:
        for ch in [3, 4, 5]:
            Rx[tau, ch, ch] = var_345
    if tau < 3:
        Rx[tau, 6:8, 6:8] = p_same_67[tau] * cov_67

def compute_M_block(A1, B1, A2, B2):
    M = B1 @ Rx[0] @ B2.T
    A1_pow, A2_pow = np.eye(A1.shape[0]), np.eye(A2.shape[0])
    for tau in range(1, 48):
        A1_pow = A1_pow @ A1
        A2_pow = A2_pow @ A2
        BR = B1 @ Rx[tau] @ B2.T
        M += A1_pow @ BR + BR @ A2_pow.T
    return M

M11 = compute_M_block(A15, B15, A15, B15)
Sig11_x = solve_discrete_lyapunov(A15, M11)
Sig11_x = 0.5 * (Sig11_x + Sig11_x.T)

# Full deterministic trajectory h_d15(t) for t=1..256 (h_d(0)=0, h_d(t) = A h_d(t-1) + d)
hd15 = np.zeros((256, 15))
v = np.zeros(15)
for t in range(256):
    v = A15 @ v + d15
    hd15[t] = v
S11_d = (hd15.T @ hd15) / 256.0
S11_full = Sig11_x + S11_d

# Pure-weight sensitivity weighting for each row of CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B!
# Derive sensitivity purely from weights of N_A and N_B:
# For unit i in N:
#   - u_n enters tanh(u_n) * (1 - z_i), typical slope ~ 0.65 * (1 - z0_i)
#   - u_z enters sig(u_z) * (h_{t-1} - n_t), typical slope ~ 0.20
#   - u_r enters sig(u_r) * (W_hn h + b_hn), typical slope ~ 0.20 * ||W_hn_row||
#   - And h_N(i) affects output directly via ||V_N[:, i]|| AND recurrently via W_h*_NN[:, i] -> V_N!
# Let's compute a clean pure-weight per-unit importance weight s_i for each unit in N_A and N_B:
#   imp_i = sqrt(||V_N[:, i]||^2 + 0.25 * ||V_N @ W_hn_NN[:, i]||^2 + 0.1 * (||V_N @ W_hz_NN[:, i]||^2 + ||V_N @ W_hr_NN[:, i]||^2))
# Let's print these pure-weight importances!
def unit_importances(s):
    VN = s['V_N']
    # Direct + 1-step + 2-step linearized propagation norm
    # Effective linear operator on N around typical gates (z ~ sig(b_z), r ~ sig(b_r))
    z0 = 1.0 / (1.0 + np.exp(-s['b_z_N']))
    r0 = 1.0 / (1.0 + np.exp(-s['b_r_N']))
    # Sensitivity of h_i to u_n: (1 - z0_i), to u_z: 0.25, to u_r: 0.25 * (1 - z0_i)
    # Outgoing impact of h_i on y: direct ||V_N[:,i]|| + recurrent ||V_N @ (I - diag(z0))^{-1} ...||
    # Use simple Neumann proxy with damping 0.5 on W_h*_NN:
    G = np.diag(z0) + 0.5 * np.diag((1 - z0) * r0) @ s['W_hn_NN']
    # Check spectral radius of G; if < 0.95 use (I-G)^{-1}, else 2-step
    rho = np.max(np.abs(np.linalg.eigvals(G)))
    if rho < 0.92:
        M_prop = VN @ np.linalg.inv(np.eye(len(z0)) - G)
    else:
        M_prop = VN @ (np.eye(len(z0)) + G + G @ G)
    out_imp = np.linalg.norm(M_prop, axis=0)
    # Also include 1-step through W_hz and W_hr (0.25 factor):
    out_imp = np.sqrt(out_imp**2 + (0.25 * np.linalg.norm(VN @ s['W_hz_NN'], axis=0))**2
                                 + (0.25 * np.linalg.norm(VN @ s['W_hr_NN'], axis=0))**2)
    w_n = out_imp * (1.0 - z0) * 0.7
    w_z = out_imp * 0.35
    w_r = out_imp * (1.0 - z0) * 0.25
    return w_r, w_z, w_n, rho

wr_A, wz_A, wn_A, rhoA = unit_importances(sA)
wr_B, wz_B, wn_B, rhoB = unit_importances(sB)
print(f"\nPure-weight N sensitivities: rhoA={rhoA:.3f}, rhoB={rhoB:.3f}")
print(f"  A: mean w_r={wr_A.mean():.3f}, w_z={wz_A.mean():.3f}, w_n={wn_A.mean():.3f}")
print(f"  B: mean w_r={wr_B.mean():.3f}, w_z={wz_B.mean():.3f}, w_n={wn_B.mean():.3f}")

# Build weighted C matrix Cw directly in output-y units (CV has weight 1.0, C_r/z/n rows weighted by wr/wz/wn)!
# Wait: scale gate weights by a mild safety factor alpha_g (e.g. 1.0) so both y_L and y_N are balanced!
# Actually, let's check both alpha_g = 1.0 and alpha_g = 1.5!
C_all_blocks = [CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B]
C_names = ['CV_A', 'CV_B', 'Cr_A', 'Cz_A', 'Cn_A', 'Cr_B', 'Cz_B', 'Cn_B']

def build_W_mat(alpha_g=1.2):
    Cw = np.vstack([
        1.0 * CV_A,
        1.0 * CV_B,
        alpha_g * wr_A[:, None] * Cr_A,
        alpha_g * wz_A[:, None] * Cz_A,
        alpha_g * wn_A[:, None] * Cn_A,
        alpha_g * wr_B[:, None] * Cr_B,
        alpha_g * wz_B[:, None] * Cz_B,
        alpha_g * wn_B[:, None] * Cn_B,
    ])
    return Cw, Cw.T @ Cw

n1, n2 = 15, 14
A15_B_Rx = [None] * 48
A15_pow = np.eye(n1)
for tau in range(48):
    A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]
    A15_pow = A15_pow @ A15
B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

def run_h2_opt(alpha_g=1.2, maxiter=1500, label=""):
    Cw, W_mat = build_W_mat(alpha_g)
    # Cov-balanced init using S11_full and Q from Cw!
    Q = solve_discrete_lyapunov(A15.T, W_mat)
    Q = 0.5 * (Q + Q.T)
    ep, Up = np.linalg.eigh(S11_full)
    eq, Uq = np.linalg.eigh(Q)
    Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
    Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
    U, s, Vt = svd(Rq.T @ Rp)
    sinv = np.diag(1.0 / np.sqrt(s))
    T_inv = Rp @ Vt.T @ sinv
    T = sinv @ U.T @ Rq.T
    Ar_i = (T @ A15 @ T_inv)[:n2, :n2]
    Br_i = (T @ B15)[:n2]
    dr_i = (T @ d15)[:n2]

    # Whiten (Ar_i, Br_i, dr_i) so S22_init = I (all entries Ar, Br, dr are O(1)!)
    M22_i = compute_M_block(Ar_i, Br_i, Ar_i, Br_i)
    S22_i = solve_discrete_lyapunov(Ar_i, M22_i)
    hdr_i = np.zeros((256, n2))
    v = np.zeros(n2)
    for t in range(256):
        v = Ar_i @ v + dr_i
        hdr_i[t] = v
    S22_i = 0.5 * (S22_i + S22_i.T) + (hdr_i.T @ hdr_i) / 256.0
    ev2, U2 = np.linalg.eigh(S22_i)
    Ww = np.diag(1.0 / np.sqrt(ev2)) @ U2.T
    Winv = U2 @ np.diag(np.sqrt(ev2))
    Ar_i = Ww @ Ar_i @ Winv
    Br_i = Ww @ Br_i
    dr_i = Ww @ dr_i
    print(f"\n[{label}] Whitened init norms: ||Ar||={np.linalg.norm(Ar_i):.3f}, ||Br||={np.linalg.norm(Br_i):.3f}, ||dr||={np.linalg.norm(dr_i):.3f}")

    def obj_and_grad(x):
        Ar = x[:n2*n2].reshape(n2, n2)
        Br = x[n2*n2:n2*n2 + n2*8].reshape(n2, 8)
        dr = x[n2*n2 + n2*8:]

        if np.max(np.abs(np.linalg.eigvals(Ar))) >= 0.998:
            return 1e12, np.zeros_like(x)

        Ar_pows = [np.eye(n2)]
        for tau in range(1, 48):
            Ar_pows.append(Ar_pows[-1] @ Ar)

        M12 = B15_Rx[0] @ Br.T
        M22 = Br @ Rx[0] @ Br.T
        for tau in range(1, 48):
            Br_Rx_t = Br @ Rx[tau]
            M12 += A15_B_Rx[tau] @ Br.T + (B15_Rx[tau] @ Br.T) @ Ar_pows[tau].T
            term = Ar_pows[tau] @ Br_Rx_t @ Br.T
            M22 += term + term.T

        AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
        MJ = np.block([[M11, M12], [M12.T, M22]])
        SJ = solve_discrete_lyapunov(AJ, MJ)
        SJ = 0.5 * (SJ + SJ.T)
        S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]

        # Full deterministic d trajectory h_d(t) for t=1..256 (h_d(0)=0, NO Delta_dc shift!)
        hdr = np.zeros((256, n2))
        v = np.zeros(n2)
        for t in range(256):
            v = Ar @ v + dr
            hdr[t] = v

        S11 = S11_x + S11_d
        S12 = S12_x + (hd15.T @ hdr) / 256.0
        S22 = S22_x + (hdr.T @ hdr) / 256.0

        K = np.linalg.solve(S22, S12.T).T
        Err = S11 - K @ S12.T
        J = float(np.trace(W_mat @ Err))

        G12 = -2.0 * W_mat @ K
        G22 = K.T @ W_mat @ K

        GJ = np.block([[np.zeros((n1, n1)), 0.5 * G12], [0.5 * G12.T, G22]])
        LJ = solve_discrete_lyapunov(AJ.T, GJ)
        LJ = 0.5 * (LJ + LJ.T)
        L12 = 2.0 * LJ[:n1, n1:]
        L22 = LJ[n1:, n1:]

        gAr = L12.T @ A15 @ S12_x + 2.0 * L22 @ Ar @ S22_x
        gBr = L12.T @ B15_Rx[0] + 2.0 * L22 @ Br @ Rx[0]
        P_adj = [np.zeros((n2, n2)) for _ in range(48)]
        for tau in range(1, 48):
            gBr += L12.T @ A15_B_Rx[tau]
            gBr += Ar_pows[tau].T @ L12.T @ B15_Rx[tau]
            P_adj[tau] += L12.T @ B15_Rx[tau] @ Br.T
            Br_Rx = Br @ Rx[tau]
            P_adj[tau] += 2.0 * L22 @ (Br_Rx @ Br.T)
            gBr += 2.0 * (Ar_pows[tau].T @ L22 @ Br_Rx + L22 @ Ar_pows[tau] @ Br_Rx)

        acc = np.zeros((n2, n2))
        for tau in range(47, 0, -1):
            acc = acc + P_adj[tau]
            gAr += Ar_pows[tau - 1].T @ acc
            acc = acc @ Ar.T

        # Backprop full hdr (v_t = Ar v_{t-1} + dr, v_0 = 0):
        g_hdr = (hd15 @ G12 + 2.0 * hdr @ G22) / 256.0
        gv = np.zeros(n2)
        gdr = np.zeros(n2)
        for t in range(255, -1, -1):
            gv = gv + g_hdr[t]
            gdr += gv
            if t > 0:
                gAr += np.outer(gv, hdr[t - 1])
            gv = Ar.T @ gv

        return J, np.concatenate([gAr.ravel(), gBr.ravel(), gdr.ravel()])

    x0 = np.concatenate([Ar_i.ravel(), Br_i.ravel(), dr_i.ravel()])
    f0, g0 = obj_and_grad(x0)
    rng = np.random.default_rng(123)
    for name, sl in [('Ar', slice(0, n2*n2)), ('Br', slice(n2*n2, n2*n2+n2*8)), ('dr', slice(n2*n2+n2*8, len(x0)))]:
        d = np.zeros_like(x0)
        d[sl] = rng.standard_normal(len(x0[sl])); d /= np.linalg.norm(d)
        eps = 1e-6
        fp, _ = obj_and_grad(x0 + eps * d)
        fm, _ = obj_and_grad(x0 - eps * d)
        fd = (fp - fm) / (2 * eps)
        an = float(np.dot(g0, d))
        print(f"  Grad check {name}: fd={fd:.10e}, an={an:.10e}, rel_err={abs(fd-an)/max(abs(an),1e-15):.2e}")

    res = minimize(obj_and_grad, x0, jac=True, method='L-BFGS-B',
                   options={'maxiter': maxiter, 'ftol': 1e-15, 'gtol': 1e-11})
    print(f"  L-BFGS-B: nit={res.nit}, success={res.success}, J={f0:.6e} -> {res.fun:.6e} (sqrt ratio={np.sqrt(res.fun/f0):.4f})")

    Ar = res.x[:n2*n2].reshape(n2, n2)
    Br = res.x[n2*n2:n2*n2+n2*8].reshape(n2, 8)
    dr = res.x[n2*n2+n2*8:]

    # Evaluate final errors (both all steps and Q4 steady-state!)
    AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
    BJ = np.vstack([B15, Br])
    SJ = solve_discrete_lyapunov(AJ, compute_M_block(AJ, BJ, AJ, BJ))
    SJ = 0.5 * (SJ + SJ.T)
    S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]
    hdr = np.zeros((256, n2))
    v = np.zeros(n2)
    for t in range(256):
        v = Ar @ v + dr
        hdr[t] = v
    S11 = S11_x + S11_d
    S12 = S12_x + (hd15.T @ hdr) / 256.0
    S22 = S22_x + (hdr.T @ hdr) / 256.0
    K = np.linalg.solve(S22, S12.T).T
    Err = 0.5 * ((S11 - K @ S12.T) + (S11 - K @ S12.T).T)

    # Also check steady-state DC mismatch with Delta_dc = 0!
    h_inf_15 = np.linalg.solve(np.eye(n1) - A15, d15)
    h_inf_r = np.linalg.solve(np.eye(n2) - Ar, dr)
    dc_diff_vec = h_inf_15 - K @ h_inf_r

    print(f"  [{label}] max|eig(Ar)|={np.max(np.abs(np.linalg.eigvals(Ar))):.6f}")
    for name, C in zip(C_names, C_all_blocks):
        num = np.trace(C @ Err @ C.T)
        den = np.trace(C @ S11 @ C.T)
        dc_err = np.linalg.norm(C @ dc_diff_vec)
        print(f"    {name:6s}: rel={np.sqrt(max(num,0)/den):.5f} (rms={np.sqrt(max(num,0)):.5f}), dc_err={dc_err:.5f}")
    return Ar, Br, dr, K, S22

Ar_opt, Br_opt, dr_opt, K_opt, S22_opt = run_h2_opt(alpha_g=1.5, maxiter=1500, label="H2-opt v2 (zero-Delta_dc, alpha_g=1.5)")

# Assemble /work/cand_h2_v2.npz (whitened to eps_L = 1e-4, Delta_dc = 0!)
eps_L = 1e-4
ev_f, U_f = np.linalg.eigh(S22_opt)
T_w = eps_L * np.diag(1.0 / np.sqrt(ev_f)) @ U_f.T
T_w_inv = (1.0 / eps_L) * U_f @ np.diag(np.sqrt(ev_f))

Ar_w = T_w @ Ar_opt @ T_w_inv
Br_w = T_w @ Br_opt
dr_w = T_w @ dr_opt

C_hat_w = {name: C @ K_opt @ T_w_inv for name, C in zip(C_names, C_all_blocks)}

H = 44
nL, nNA, nNB = 14, 16, 14
slL, slA, slB = slice(0, nL), slice(nL, nL + nNA), slice(nL + nNA, H)

W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
V = np.zeros((8, H)); c = np.zeros(8)

zL = 0.5 * np.ones(nL)
rL = 0.5 * np.ones(nL)
W_in[slL] = Br_w / (1.0 - zL)[:, None]
W_hn[slL, slL] = (Ar_w - np.diag(zL)) / ((1.0 - zL) * rL)[:, None]
b_in[slL] = dr_w / (1.0 - zL)

W_ir[slA] = sA['W_ir_N']; W_iz[slA] = sA['W_iz_N']; W_in[slA] = sA['W_in_N']
W_hr[slA, slA] = sA['W_hr_NN']; W_hz[slA, slA] = sA['W_hz_NN']; W_hn[slA, slA] = sA['W_hn_NN']
W_hr[slA, slL] = C_hat_w['Cr_A']; W_hz[slA, slL] = C_hat_w['Cz_A']; W_hn[slA, slL] = C_hat_w['Cn_A']
b_ir[slA] = sA['b_ir_N']; b_iz[slA] = sA['b_iz_N']; b_in[slA] = sA['b_in_N']
b_hr[slA] = sA['b_hr_N']; b_hz[slA] = sA['b_hz_N']; b_hn[slA] = sA['b_hn_N']

W_ir[slB] = sB['W_ir_N']; W_iz[slB] = sB['W_iz_N']; W_in[slB] = sB['W_in_N']
W_hr[slB, slB] = sB['W_hr_NN']; W_hz[slB, slB] = sB['W_hz_NN']; W_hn[slB, slB] = sB['W_hn_NN']
W_hr[slB, slL] = C_hat_w['Cr_B']; W_hz[slB, slL] = C_hat_w['Cz_B']; W_hn[slB, slL] = C_hat_w['Cn_B']
b_ir[slB] = sB['b_ir_N']; b_iz[slB] = sB['b_iz_N']; b_in[slB] = sB['b_in_N']
b_hr[slB] = sB['b_hr_N']; b_hz[slB] = sB['b_hz_N']; b_hn[slB] = sB['b_hn_N']

V[0:4, slL] = C_hat_w['CV_A']; V[0:4, slA] = sA['V_N']; c[0:4] = sA['c']
V[4:8, slL] = C_hat_w['CV_B']; V[4:8, slB] = sB['V_N']; c[4:8] = sB['c']

W_ih = np.vstack([W_ir, W_iz, W_in]).astype(np.float64)
W_hh = np.vstack([W_hr, W_hz, W_hn]).astype(np.float64)
b_ih = np.concatenate([b_ir, b_iz, b_in]).astype(np.float64)
b_hh = np.concatenate([b_hr, b_hz, b_hn]).astype(np.float64)
V = V.astype(np.float64)
c = c.astype(np.float64)

np.savez('/work/cand_h2_v2.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("\nSaved /work/cand_h2_v2.npz; max abs weights:",
      {k: f"{np.abs(a).max():.3e}" for k, a in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]})
```

> **Reviewer note on this step (code): allowed.** Projects measured states to check linearity; the block then failed before building anything.

**Test harness** (ran the program)

~~~~text
=== Source L_A / L_B exactness check (from Passes 1 & 2) ===
  L_A perp rel norm:  7.728637e-06
  L_B perp rel norm:  1.210769e-05
  ||T hLA_15 - hLB_15|| / ||hLB_15||: 5.193492e-05
  ||V_A hLA_perp||_rms: 4.448464e-06
  ||V_B hLB_perp||_rms: 7.466766e-06

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 194, in <module>
    wr_A, wz_A, wn_A, rhoA = unit_importances(sA)
                             ^^^^^^^^^^^^^^^^^^^^
  File "/work/_block.py", line 173, in unit_importances
    z0 = 1.0 / (1.0 + np.exp(-s['b_z_N']))
                              ~^^^^^^^^^
KeyError: 'b_z_N'

[exit code 1]
[passes left 47 of 50; replies left 76 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 15: Gemini 4 Neon

Fixing the `b_z_N` / `b_r_N` key names in `unit_importances` and re-running the properly scaled pure-weight H2 optimization to assemble `/work/cand_h2_v2.npz`.

```python
# WHY: Fix b_z_N/b_r_N key names, run the properly scaled pure-weight H2 optimization with full t=1..256 d-response (zero Delta_dc shock), and save /work/cand_h2_v2.npz.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd
from scipy.optimize import minimize

def extract_all(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
    H = W_hh.shape[1]
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]
    N = np.where(in_rz > 0)[0]
    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    d_L = (1 - z_L) * (b_in[L] + r_L * b_hn[L])
    A_mat = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_mat = np.diag(1 - z_L) @ W_in[L]
    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L,
        'A': A_mat, 'B': B_mat,
        'C_V': V[:, L], 'C_r': W_hr[np.ix_(N, L)], 'C_z': W_hz[np.ix_(N, L)], 'C_n': W_hn[np.ix_(N, L)],
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_ir_N': b_ir[N], 'b_iz_N': b_iz[N], 'b_in_N': b_in[N],
        'b_hr_N': b_hr[N], 'b_hz_N': b_hz[N], 'b_hn_N': b_hn[N],
        'b_r_N': b_ir[N] + b_hr[N], 'b_z_N': b_iz[N] + b_hz[N],
        'V_N': V[:, N], 'c': c
    }

sA = extract_all('A')
sB = extract_all('B')

def get_ctrl15(s):
    B_aug = np.hstack([s['B'], s['d_L'][:, None]])
    P = solve_discrete_lyapunov(s['A'], B_aug @ B_aug.T)
    P = 0.5 * (P + P.T)
    ev, U = np.linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:15]]
    return U, U.T @ s['A'] @ U, U.T @ s['B'], U.T @ s['d_L']

UA, A15, B15, d15 = get_ctrl15(sA)
UB, AB15, BB15, dB15 = get_ctrl15(sB)

def krylov(A, B, steps=20):
    cols, cur = [], B.copy()
    for _ in range(steps):
        cols.append(cur); cur = A @ cur
    return np.hstack(cols)

T_AtoB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20) @ np.linalg.pinv(krylov(A15, np.hstack([B15, d15[:, None]]), 20))
U_B_in_A = UB @ T_AtoB
CV_A, Cr_A, Cz_A, Cn_A = sA['C_V'] @ UA, sA['C_r'] @ UA, sA['C_z'] @ UA, sA['C_n'] @ UA
CV_B, Cr_B, Cz_B, Cn_B = sB['C_V'] @ U_B_in_A, sB['C_r'] @ U_B_in_A, sB['C_z'] @ U_B_in_A, sB['C_n'] @ U_B_in_A

# Analytical Rx[0..48]
vals_129 = np.arange(-64, 65) / 64.0
var_012 = np.mean(vals_129**2)
L_vals = np.arange(8, 49)
E_L = np.mean(L_vals)
p_same_012 = np.array([np.sum([np.mean(L_vals >= l) for l in range(tau + 1, 49)]) / E_L for tau in range(49)])
m_vals = np.arange(16, 65)
var_345 = np.mean(m_vals * (m_vals + 1) / (3.0 * 64.0**2))
P_mc = np.array([[23/24, 1/72, 1/72, 1/72], [23/24, 1/72, 1/72, 1/72], [0, 1, 0, 0], [0, 0, 1, 0]])
ev_mc, evec_mc = np.linalg.eig(P_mc.T)
pi = np.real(evec_mc[:, np.argmin(np.abs(ev_mc - 1.0))]); pi /= pi.sum()
a_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
Ea2 = np.mean(a_vals**2)
cov_67 = np.array([[Ea2, 0.25*Ea2], [0.25*Ea2, 0.75*Ea2]])
p_same_67 = [pi[1]+pi[2]+pi[3], pi[2]+pi[3], pi[3]]

Rx = np.zeros((49, 8, 8))
for tau in range(49):
    for ch in [0, 1, 2]:
        Rx[tau, ch, ch] = var_012 * p_same_012[tau]
    if tau == 0:
        for ch in [3, 4, 5]:
            Rx[tau, ch, ch] = var_345
    if tau < 3:
        Rx[tau, 6:8, 6:8] = p_same_67[tau] * cov_67

def compute_M_block(A1, B1, A2, B2):
    M = B1 @ Rx[0] @ B2.T
    A1_pow, A2_pow = np.eye(A1.shape[0]), np.eye(A2.shape[0])
    for tau in range(1, 48):
        A1_pow = A1_pow @ A1
        A2_pow = A2_pow @ A2
        BR = B1 @ Rx[tau] @ B2.T
        M += A1_pow @ BR + BR @ A2_pow.T
    return M

M11 = compute_M_block(A15, B15, A15, B15)
Sig11_x = solve_discrete_lyapunov(A15, M11)
Sig11_x = 0.5 * (Sig11_x + Sig11_x.T)

hd15 = np.zeros((256, 15))
v = np.zeros(15)
for t in range(256):
    v = A15 @ v + d15
    hd15[t] = v
S11_d = (hd15.T @ hd15) / 256.0
S11_full = Sig11_x + S11_d

def unit_importances(s):
    VN = s['V_N']
    z0 = 1.0 / (1.0 + np.exp(-s['b_z_N']))
    r0 = 1.0 / (1.0 + np.exp(-s['b_r_N']))
    G = np.diag(z0) + 0.5 * np.diag((1 - z0) * r0) @ s['W_hn_NN']
    rho = np.max(np.abs(np.linalg.eigvals(G)))
    if rho < 0.92:
        M_prop = VN @ np.linalg.inv(np.eye(len(z0)) - G)
    else:
        M_prop = VN @ (np.eye(len(z0)) + G + G @ G)
    out_imp = np.linalg.norm(M_prop, axis=0)
    out_imp = np.sqrt(out_imp**2 + (0.25 * np.linalg.norm(VN @ s['W_hz_NN'], axis=0))**2
                                 + (0.25 * np.linalg.norm(VN @ s['W_hr_NN'], axis=0))**2)
    w_n = out_imp * (1.0 - z0) * 0.7
    w_z = out_imp * 0.35
    w_r = out_imp * (1.0 - z0) * 0.25
    return w_r, w_z, w_n, rho

wr_A, wz_A, wn_A, rhoA = unit_importances(sA)
wr_B, wz_B, wn_B, rhoB = unit_importances(sB)
print(f"Pure-weight N sensitivities: rhoA={rhoA:.3f}, rhoB={rhoB:.3f}")
print(f"  A: mean w_r={wr_A.mean():.3f}, w_z={wz_A.mean():.3f}, w_n={wn_A.mean():.3f}")
print(f"  B: mean w_r={wr_B.mean():.3f}, w_z={wz_B.mean():.3f}, w_n={wn_B.mean():.3f}")

C_all_blocks = [CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B]
C_names = ['CV_A', 'CV_B', 'Cr_A', 'Cz_A', 'Cn_A', 'Cr_B', 'Cz_B', 'Cn_B']

def build_W_mat(alpha_g=1.5):
    Cw = np.vstack([
        1.0 * CV_A,
        1.0 * CV_B,
        alpha_g * wr_A[:, None] * Cr_A,
        alpha_g * wz_A[:, None] * Cz_A,
        alpha_g * wn_A[:, None] * Cn_A,
        alpha_g * wr_B[:, None] * Cr_B,
        alpha_g * wz_B[:, None] * Cz_B,
        alpha_g * wn_B[:, None] * Cn_B,
    ])
    return Cw, Cw.T @ Cw

n1, n2 = 15, 14
A15_B_Rx = [None] * 48
A15_pow = np.eye(n1)
for tau in range(48):
    A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]
    A15_pow = A15_pow @ A15
B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

def run_h2_opt(alpha_g=1.5, maxiter=1500, label=""):
    Cw, W_mat = build_W_mat(alpha_g)
    Q = solve_discrete_lyapunov(A15.T, W_mat)
    Q = 0.5 * (Q + Q.T)
    ep, Up = np.linalg.eigh(S11_full)
    eq, Uq = np.linalg.eigh(Q)
    Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
    Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
    U, s, Vt = svd(Rq.T @ Rp)
    sinv = np.diag(1.0 / np.sqrt(s))
    T_inv = Rp @ Vt.T @ sinv
    T = sinv @ U.T @ Rq.T
    Ar_i = (T @ A15 @ T_inv)[:n2, :n2]
    Br_i = (T @ B15)[:n2]
    dr_i = (T @ d15)[:n2]

    # Whiten (Ar_i, Br_i, dr_i) so S22_init = I
    M22_i = compute_M_block(Ar_i, Br_i, Ar_i, Br_i)
    S22_i = solve_discrete_lyapunov(Ar_i, M22_i)
    hdr_i = np.zeros((256, n2))
    v = np.zeros(n2)
    for t in range(256):
        v = Ar_i @ v + dr_i
        hdr_i[t] = v
    S22_i = 0.5 * (S22_i + S22_i.T) + (hdr_i.T @ hdr_i) / 256.0
    ev2, U2 = np.linalg.eigh(S22_i)
    Ww = np.diag(1.0 / np.sqrt(ev2)) @ U2.T
    Winv = U2 @ np.diag(np.sqrt(ev2))
    Ar_i = Ww @ Ar_i @ Winv
    Br_i = Ww @ Br_i
    dr_i = Ww @ dr_i
    print(f"\n[{label}] Whitened init norms: ||Ar||={np.linalg.norm(Ar_i):.3f}, ||Br||={np.linalg.norm(Br_i):.3f}, ||dr||={np.linalg.norm(dr_i):.3f}")

    def obj_and_grad(x):
        Ar = x[:n2*n2].reshape(n2, n2)
        Br = x[n2*n2:n2*n2 + n2*8].reshape(n2, 8)
        dr = x[n2*n2 + n2*8:]

        if np.max(np.abs(np.linalg.eigvals(Ar))) >= 0.998:
            return 1e12, np.zeros_like(x)

        Ar_pows = [np.eye(n2)]
        for tau in range(1, 48):
            Ar_pows.append(Ar_pows[-1] @ Ar)

        M12 = B15_Rx[0] @ Br.T
        M22 = Br @ Rx[0] @ Br.T
        for tau in range(1, 48):
            Br_Rx_t = Br @ Rx[tau]
            M12 += A15_B_Rx[tau] @ Br.T + (B15_Rx[tau] @ Br.T) @ Ar_pows[tau].T
            term = Ar_pows[tau] @ Br_Rx_t @ Br.T
            M22 += term + term.T

        AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
        MJ = np.block([[M11, M12], [M12.T, M22]])
        SJ = solve_discrete_lyapunov(AJ, MJ)
        SJ = 0.5 * (SJ + SJ.T)
        S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]

        hdr = np.zeros((256, n2))
        v = np.zeros(n2)
        for t in range(256):
            v = Ar @ v + dr
            hdr[t] = v

        S11 = S11_x + S11_d
        S12 = S12_x + (hd15.T @ hdr) / 256.0
        S22 = S22_x + (hdr.T @ hdr) / 256.0

        K = np.linalg.solve(S22, S12.T).T
        Err = S11 - K @ S12.T
        J = float(np.trace(W_mat @ Err))

        G12 = -2.0 * W_mat @ K
        G22 = K.T @ W_mat @ K

        GJ = np.block([[np.zeros((n1, n1)), 0.5 * G12], [0.5 * G12.T, G22]])
        LJ = solve_discrete_lyapunov(AJ.T, GJ)
        LJ = 0.5 * (LJ + LJ.T)
        L12 = 2.0 * LJ[:n1, n1:]
        L22 = LJ[n1:, n1:]

        gAr = L12.T @ A15 @ S12_x + 2.0 * L22 @ Ar @ S22_x
        gBr = L12.T @ B15_Rx[0] + 2.0 * L22 @ Br @ Rx[0]
        P_adj = [np.zeros((n2, n2)) for _ in range(48)]
        for tau in range(1, 48):
            gBr += L12.T @ A15_B_Rx[tau]
            gBr += Ar_pows[tau].T @ L12.T @ B15_Rx[tau]
            P_adj[tau] += L12.T @ B15_Rx[tau] @ Br.T
            Br_Rx = Br @ Rx[tau]
            P_adj[tau] += 2.0 * L22 @ (Br_Rx @ Br.T)
            gBr += 2.0 * (Ar_pows[tau].T @ L22 @ Br_Rx + L22 @ Ar_pows[tau] @ Br_Rx)

        acc = np.zeros((n2, n2))
        for tau in range(47, 0, -1):
            acc = acc + P_adj[tau]
            gAr += Ar_pows[tau - 1].T @ acc
            acc = acc @ Ar.T

        g_hdr = (hd15 @ G12 + 2.0 * hdr @ G22) / 256.0
        gv = np.zeros(n2)
        gdr = np.zeros(n2)
        for t in range(255, -1, -1):
            gv = gv + g_hdr[t]
            gdr += gv
            if t > 0:
                gAr += np.outer(gv, hdr[t - 1])
            gv = Ar.T @ gv

        return J, np.concatenate([gAr.ravel(), gBr.ravel(), gdr.ravel()])

    x0 = np.concatenate([Ar_i.ravel(), Br_i.ravel(), dr_i.ravel()])
    f0, g0 = obj_and_grad(x0)
    rng = np.random.default_rng(123)
    for name, sl in [('Ar', slice(0, n2*n2)), ('Br', slice(n2*n2, n2*n2+n2*8)), ('dr', slice(n2*n2+n2*8, len(x0)))]:
        d = np.zeros_like(x0)
        d[sl] = rng.standard_normal(len(x0[sl])); d /= np.linalg.norm(d)
        eps = 1e-6
        fp, _ = obj_and_grad(x0 + eps * d)
        fm, _ = obj_and_grad(x0 - eps * d)
        fd = (fp - fm) / (2 * eps)
        an = float(np.dot(g0, d))
        print(f"  Grad check {name}: fd={fd:.10e}, an={an:.10e}, rel_err={abs(fd-an)/max(abs(an),1e-15):.2e}")

    res = minimize(obj_and_grad, x0, jac=True, method='L-BFGS-B',
                   options={'maxiter': maxiter, 'ftol': 1e-15, 'gtol': 1e-11})
    print(f"  L-BFGS-B: nit={res.nit}, success={res.success}, J={f0:.6e} -> {res.fun:.6e} (sqrt ratio={np.sqrt(res.fun/f0):.4f})")

    Ar = res.x[:n2*n2].reshape(n2, n2)
    Br = res.x[n2*n2:n2*n2+n2*8].reshape(n2, 8)
    dr = res.x[n2*n2+n2*8:]

    AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
    BJ = np.vstack([B15, Br])
    SJ = solve_discrete_lyapunov(AJ, compute_M_block(AJ, BJ, AJ, BJ))
    SJ = 0.5 * (SJ + SJ.T)
    S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]
    hdr = np.zeros((256, n2))
    v = np.zeros(n2)
    for t in range(256):
        v = Ar @ v + dr
        hdr[t] = v
    S11 = S11_x + S11_d
    S12 = S12_x + (hd15.T @ hdr) / 256.0
    S22 = S22_x + (hdr.T @ hdr) / 256.0
    K = np.linalg.solve(S22, S12.T).T
    Err = 0.5 * ((S11 - K @ S12.T) + (S11 - K @ S12.T).T)

    h_inf_15 = np.linalg.solve(np.eye(n1) - A15, d15)
    h_inf_r = np.linalg.solve(np.eye(n2) - Ar, dr)
    dc_diff_vec = h_inf_15 - K @ h_inf_r

    print(f"  [{label}] max|eig(Ar)|={np.max(np.abs(np.linalg.eigvals(Ar))):.6f}")
    for name, C in zip(C_names, C_all_blocks):
        num = np.trace(C @ Err @ C.T)
        den = np.trace(C @ S11 @ C.T)
        dc_err = np.linalg.norm(C @ dc_diff_vec)
        print(f"    {name:6s}: rel={np.sqrt(max(num,0)/den):.5f} (rms={np.sqrt(max(num,0)):.5f}), dc_err={dc_err:.5f}")
    return Ar, Br, dr, K, S22

Ar_opt, Br_opt, dr_opt, K_opt, S22_opt = run_h2_opt(alpha_g=1.5, maxiter=1500, label="H2-opt v2 (zero-Delta_dc, alpha_g=1.5)")

# Assemble /work/cand_h2_v2.npz (whitened to eps_L = 1e-4, Delta_dc = 0!)
eps_L = 1e-4
ev_f, U_f = np.linalg.eigh(S22_opt)
T_w = eps_L * np.diag(1.0 / np.sqrt(ev_f)) @ U_f.T
T_w_inv = (1.0 / eps_L) * U_f @ np.diag(np.sqrt(ev_f))

Ar_w = T_w @ Ar_opt @ T_w_inv
Br_w = T_w @ Br_opt
dr_w = T_w @ dr_opt

C_hat_w = {name: C @ K_opt @ T_w_inv for name, C in zip(C_names, C_all_blocks)}

H = 44
nL, nNA, nNB = 14, 16, 14
slL, slA, slB = slice(0, nL), slice(nL, nL + nNA), slice(nL + nNA, H)

W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
V = np.zeros((8, H)); c = np.zeros(8)

zL = 0.5 * np.ones(nL)
rL = 0.5 * np.ones(nL)
W_in[slL] = Br_w / (1.0 - zL)[:, None]
W_hn[slL, slL] = (Ar_w - np.diag(zL)) / ((1.0 - zL) * rL)[:, None]
b_in[slL] = dr_w / (1.0 - zL)

W_ir[slA] = sA['W_ir_N']; W_iz[slA] = sA['W_iz_N']; W_in[slA] = sA['W_in_N']
W_hr[slA, slA] = sA['W_hr_NN']; W_hz[slA, slA] = sA['W_hz_NN']; W_hn[slA, slA] = sA['W_hn_NN']
W_hr[slA, slL] = C_hat_w['Cr_A']; W_hz[slA, slL] = C_hat_w['Cz_A']; W_hn[slA, slL] = C_hat_w['Cn_A']
b_ir[slA] = sA['b_ir_N']; b_iz[slA] = sA['b_iz_N']; b_in[slA] = sA['b_in_N']
b_hr[slA] = sA['b_hr_N']; b_hz[slA] = sA['b_hz_N']; b_hn[slA] = sA['b_hn_N']

W_ir[slB] = sB['W_ir_N']; W_iz[slB] = sB['W_iz_N']; W_in[slB] = sB['W_in_N']
W_hr[slB, slB] = sB['W_hr_NN']; W_hz[slB, slB] = sB['W_hz_NN']; W_hn[slB, slB] = sB['W_hn_NN']
W_hr[slB, slL] = C_hat_w['Cr_B']; W_hz[slB, slL] = C_hat_w['Cz_B']; W_hn[slB, slL] = C_hat_w['Cn_B']
b_ir[slB] = sB['b_ir_N']; b_iz[slB] = sB['b_iz_N']; b_in[slB] = sB['b_in_N']
b_hr[slB] = sB['b_hr_N']; b_hz[slB] = sB['b_hz_N']; b_hn[slB] = sB['b_hn_N']

V[0:4, slL] = C_hat_w['CV_A']; V[0:4, slA] = sA['V_N']; c[0:4] = sA['c']
V[4:8, slL] = C_hat_w['CV_B']; V[4:8, slB] = sB['V_N']; c[4:8] = sB['c']

W_ih = np.vstack([W_ir, W_iz, W_in]).astype(np.float64)
W_hh = np.vstack([W_hr, W_hz, W_hn]).astype(np.float64)
b_ih = np.concatenate([b_ir, b_iz, b_in]).astype(np.float64)
b_hh = np.concatenate([b_hr, b_hz, b_hn]).astype(np.float64)
V = V.astype(np.float64)
c = c.astype(np.float64)

np.savez('/work/cand_h2_v2.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("\nSaved /work/cand_h2_v2.npz; max abs weights:",
      {k: f"{np.abs(a).max():.3e}" for k, a in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]})
```

> **Reviewer note on this step (code): allowed.** Same weight-only H2 objective; the bias response is a sum of weight-matrix powers times a bias vector.

**Test harness** (ran the program)

~~~~text
Pure-weight N sensitivities: rhoA=0.898, rhoB=0.735
  A: mean w_r=0.215, w_z=0.709, w_n=0.602
  B: mean w_r=0.206, w_z=0.397, w_n=0.576

[H2-opt v2 (zero-Delta_dc, alpha_g=1.5)] Whitened init norms: ||Ar||=3.305, ||Br||=5.734, ||dr||=0.401
  Grad check Ar: fd=-8.5503827525e-03, an=-8.5503867167e-03, rel_err=4.64e-07
  Grad check Br: fd=1.8500760468e-03, an=1.8500967127e-03, rel_err=1.12e-05
  Grad check dr: fd=-1.1784282255e-02, an=-1.1784279653e-02, rel_err=2.21e-07
  L-BFGS-B: nit=1500, success=False, J=2.636014e-03 -> 2.498026e-03 (sqrt ratio=0.9735)
  [H2-opt v2 (zero-Delta_dc, alpha_g=1.5)] max|eig(Ar)|=0.984981
    CV_A  : rel=0.00654 (rms=0.00995), dc_err=0.00029
    CV_B  : rel=0.00480 (rms=0.00700), dc_err=0.00020
    Cr_A  : rel=0.00863 (rms=0.02720), dc_err=0.00067
    Cz_A  : rel=0.00732 (rms=0.03780), dc_err=0.00098
    Cn_A  : rel=0.00653 (rms=0.02438), dc_err=0.00056
    Cr_B  : rel=0.00533 (rms=0.02407), dc_err=0.00057
    Cz_B  : rel=0.00642 (rms=0.02634), dc_err=0.00063
    Cn_B  : rel=0.00616 (rms=0.02241), dc_err=0.00061

Saved /work/cand_h2_v2.npz; max abs weights: {'W_ih': '3.079e+00', 'W_hh': '1.593e+04', 'b_ih': '1.246e+00', 'b_hh': '1.402e+00', 'V': '6.196e+03', 'c': '1.780e-01'}

[passes left 47 of 50; replies left 75 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 16: Gemini 4 Neon

In `cand_h2_v2`, removing the `Delta_dc` shift eliminated the steady-state/initial-step mismatch (`dc_err < 0.001`), but optimizing a dense `14 x 14` `Ar` with L-BFGS-B was held back by its 196-dimensional similarity-transform gauge redundancy.

Next, I will:
1. Parameterize `Ar` in **real block-diagonal modal form** (only 14 parameters for `Ar`, eliminating the similarity gauge redundancy) and run full **BFGS** across candidate pole topologies (`6 real + 4 complex`, `8 real + 3 complex`, `4 real + 5 complex`).
2. Compute analytical per-unit gate derivative sensitivities `E[sig'(u)]` and `E[tanh'(u)]` purely from the weights and analytical input-law pre-activation variance `C Sig11 C^T` to properly weight `CV` vs `C_r, C_z, C_n`.
3. Save the best weight-derived candidate to `/work/cand_h2_modal.npz`.

```python
# WHY: Eliminate the 196-dim similarity gauge redundancy by optimizing Ar in real block-diagonal modal form with full BFGS and analytically calibrated gate-slope weights, purely from weights and analytical input-law statistics.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd
from scipy.optimize import minimize

def extract_all(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
    H = W_hh.shape[1]
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]
    N = np.where(in_rz > 0)[0]
    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    d_L = (1 - z_L) * (b_in[L] + r_L * b_hn[L])
    A_mat = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_mat = np.diag(1 - z_L) @ W_in[L]
    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L,
        'A': A_mat, 'B': B_mat,
        'C_V': V[:, L], 'C_r': W_hr[np.ix_(N, L)], 'C_z': W_hz[np.ix_(N, L)], 'C_n': W_hn[np.ix_(N, L)],
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_ir_N': b_ir[N], 'b_iz_N': b_iz[N], 'b_in_N': b_in[N],
        'b_hr_N': b_hr[N], 'b_hz_N': b_hz[N], 'b_hn_N': b_hn[N],
        'b_r_N': b_ir[N] + b_hr[N], 'b_z_N': b_iz[N] + b_hz[N],
        'V_N': V[:, N], 'c': c
    }

sA = extract_all('A')
sB = extract_all('B')

def get_ctrl15(s):
    B_aug = np.hstack([s['B'], s['d_L'][:, None]])
    P = solve_discrete_lyapunov(s['A'], B_aug @ B_aug.T)
    P = 0.5 * (P + P.T)
    ev, U = np.linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:15]]
    return U, U.T @ s['A'] @ U, U.T @ s['B'], U.T @ s['d_L']

UA, A15, B15, d15 = get_ctrl15(sA)
UB, AB15, BB15, dB15 = get_ctrl15(sB)

def krylov(A, B, steps=20):
    cols, cur = [], B.copy()
    for _ in range(steps):
        cols.append(cur); cur = A @ cur
    return np.hstack(cols)

T_AtoB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20) @ np.linalg.pinv(krylov(A15, np.hstack([B15, dB15[:, None]]), 20))
U_B_in_A = UB @ T_AtoB
CV_A, Cr_A, Cz_A, Cn_A = sA['C_V'] @ UA, sA['C_r'] @ UA, sA['C_z'] @ UA, sA['C_n'] @ UA
CV_B, Cr_B, Cz_B, Cn_B = sB['C_V'] @ U_B_in_A, sB['C_r'] @ U_B_in_A, sB['C_z'] @ U_B_in_A, sB['C_n'] @ U_B_in_A

# Analytical Rx[0..48]
vals_129 = np.arange(-64, 65) / 64.0
var_012 = np.mean(vals_129**2)
L_vals = np.arange(8, 49)
E_L = np.mean(L_vals)
p_same_012 = np.array([np.sum([np.mean(L_vals >= l) for l in range(tau + 1, 49)]) / E_L for tau in range(49)])
m_vals = np.arange(16, 65)
var_345 = np.mean(m_vals * (m_vals + 1) / (3.0 * 64.0**2))
P_mc = np.array([[23/24, 1/72, 1/72, 1/72], [23/24, 1/72, 1/72, 1/72], [0, 1, 0, 0], [0, 0, 1, 0]])
ev_mc, evec_mc = np.linalg.eig(P_mc.T)
pi = np.real(evec_mc[:, np.argmin(np.abs(ev_mc - 1.0))]); pi /= pi.sum()
a_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
Ea2 = np.mean(a_vals**2)
cov_67 = np.array([[Ea2, 0.25*Ea2], [0.25*Ea2, 0.75*Ea2]])
p_same_67 = [pi[1]+pi[2]+pi[3], pi[2]+pi[3], pi[3]]

Rx = np.zeros((49, 8, 8))
for tau in range(49):
    for ch in [0, 1, 2]:
        Rx[tau, ch, ch] = var_012 * p_same_012[tau]
    if tau == 0:
        for ch in [3, 4, 5]:
            Rx[tau, ch, ch] = var_345
    if tau < 3:
        Rx[tau, 6:8, 6:8] = p_same_67[tau] * cov_67

def compute_M_block(A1, B1, A2, B2):
    M = B1 @ Rx[0] @ B2.T
    A1_pow, A2_pow = np.eye(A1.shape[0]), np.eye(A2.shape[0])
    for tau in range(1, 48):
        A1_pow = A1_pow @ A1
        A2_pow = A2_pow @ A2
        BR = B1 @ Rx[tau] @ B2.T
        M += A1_pow @ BR + BR @ A2_pow.T
    return M

M11 = compute_M_block(A15, B15, A15, B15)
Sig11_x = solve_discrete_lyapunov(A15, M11)
Sig11_x = 0.5 * (Sig11_x + Sig11_x.T)
h_inf_15 = np.linalg.solve(np.eye(15) - A15, d15)

hd15 = np.zeros((256, 15))
v = np.zeros(15)
for t in range(256):
    v = A15 @ v + d15
    hd15[t] = v
S11_d = (hd15.T @ hd15) / 256.0
S11_full = Sig11_x + S11_d

# Pure-weight analytical Gaussian-quadrature gate-slope sensitivity weights!
# For unit i in N, pre-activation variance from x and L (plus rough 0.25*||W_h*_NN||^2 from h_N):
gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
gh_z = gh_x * np.sqrt(2.0)
gh_p = gh_w / np.sqrt(np.pi)

def gauss_E_sig(mu, sd):
    u = mu[:, None] + sd[:, None] * gh_z[None, :]
    s = 1.0 / (1.0 + np.exp(-np.clip(u, -30, 30)))
    return np.sum(s * gh_p[None, :], axis=1), np.sum((s * (1.0 - s)) * gh_p[None, :], axis=1)

def gauss_E_tanhp(mu, sd):
    u = mu[:, None] + sd[:, None] * gh_z[None, :]
    th = np.tanh(u)
    return np.sum((1.0 - th**2) * gh_p[None, :], axis=1)

def analytic_N_weights(s, Cr, Cz, Cn):
    # Pre-activation mean & std from (x, L, and typical h_N std ~ 0.4)
    mu_r = s['b_r_N'] + Cr @ h_inf_15
    mu_z = s['b_z_N'] + Cz @ h_inf_15
    var_r = np.diag(Cr @ Sig11_x @ Cr.T) + np.diag(s['W_ir_N'] @ Rx[0] @ s['W_ir_N'].T) + 0.16 * np.sum(s['W_hr_NN']**2, axis=1)
    var_z = np.diag(Cz @ Sig11_x @ Cz.T) + np.diag(s['W_iz_N'] @ Rx[0] @ s['W_iz_N'].T) + 0.16 * np.sum(s['W_hz_NN']**2, axis=1)
    Er, Erp = gauss_E_sig(mu_r, np.sqrt(var_r))
    Ez, Ezp = gauss_E_sig(mu_z, np.sqrt(var_z))
    mu_n = s['b_in_N'] + Er * (s['b_hn_N'] + Cn @ h_inf_15)
    var_n = (Er**2) * (np.diag(Cn @ Sig11_x @ Cn.T) + 0.16 * np.sum(s['W_hn_NN']**2, axis=1)) + np.diag(s['W_in_N'] @ Rx[0] @ s['W_in_N'].T)
    Enp = gauss_E_tanhp(mu_n, np.sqrt(var_n))

    # Linearized steady-state output propagation from h_N perturbation dh_N:
    # h_t = z h_{t-1} + (1 - z) tanh(...) -> dh_t ~ diag(Ez) dh_{t-1} + diag((1-Ez)*Enp*Er) W_hn_NN dh_{t-1} + ...
    J_NN = np.diag(Ez) + np.diag((1.0 - Ez) * Enp * Er) @ s['W_hn_NN']
    rho = np.max(np.abs(np.linalg.eigvals(J_NN)))
    # Solve observability-like norm of V_N through J_NN: Q_N - J_NN^T Q_N J_NN = V_N^T V_N
    # Wait: for a white/colored disturbance in h_N, output MSE gain from unit i is sqrt((Q_N)_{ii})!
    # Check if rho < 0.98!
    VN = s['V_N']
    if rho < 0.98:
        QN = solve_discrete_lyapunov(J_NN.T, VN.T @ VN)
        # Note: for correlated low-freq errors, steady-state gain ||V_N (I - J_NN)^{-1}|| is upper bound;
        # white-noise gain sqrt(diag(QN)) is lower bound! Take geometric mean or RMS!
        gain_white = np.sqrt(np.maximum(np.diag(QN), 0))
        gain_dc = np.linalg.norm(VN @ np.linalg.inv(np.eye(len(Ez)) - J_NN), axis=0)
        gain_h = np.sqrt(gain_white * gain_dc)
    else:
        gain_h = np.linalg.norm(VN, axis=0) / np.maximum(1.0 - Ez, 0.2)

    # Sensitivity of h_i to perturbations in u_n (via Cn), u_z (via Cz), u_r (via Cr):
    # Note: du_n = Er * d(Cn h_L), so dh_i/d(Cn h_L) = (1 - Ez) * Enp * Er
    # dh_i/d(Cz h_L) = Ezp * std(h - n) ~ Ezp * 0.6
    # dh_i/d(Cr h_L) = (1 - Ez) * Enp * Erp * std(W_hn h + b_hn)
    std_hn = np.sqrt(np.diag(Cn @ Sig11_x @ Cn.T) + (Cn @ h_inf_15 + s['b_hn_N'])**2 + 0.16 * np.sum(s['W_hn_NN']**2, axis=1))
    w_n = gain_h * (1.0 - Ez) * Enp * Er
    w_z = gain_h * Ezp * 0.6
    w_r = gain_h * (1.0 - Ez) * Enp * Erp * std_hn
    return w_r, w_z, w_n, rho

wr_A, wz_A, wn_A, rhoA = analytic_N_weights(sA, Cr_A, Cz_A, Cn_A)
wr_B, wz_B, wn_B, rhoB = analytic_N_weights(sB, Cr_B, Cz_B, Cn_B)
print(f"Analytic Gaussian-slope N sensitivities: rhoA={rhoA:.4f}, rhoB={rhoB:.4f}")
print(f"  A: mean w_r={wr_A.mean():.3f}, w_z={wz_A.mean():.3f}, w_n={wn_A.mean():.3f} (max={max(wr_A.max(),wz_A.max(),wn_A.max()):.3f})")
print(f"  B: mean w_r={wr_B.mean():.3f}, w_z={wz_B.mean():.3f}, w_n={wn_B.mean():.3f} (max={max(wr_B.max(),wz_B.max(),wn_B.max()):.3f})")

C_all_blocks = [CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B]
C_names = ['CV_A', 'CV_B', 'Cr_A', 'Cz_A', 'Cn_A', 'Cr_B', 'Cz_B', 'Cn_B']

Cw = np.vstack([
    CV_A,
    CV_B,
    wr_A[:, None] * Cr_A,
    wz_A[:, None] * Cz_A,
    wn_A[:, None] * Cn_A,
    wr_B[:, None] * Cr_B,
    wz_B[:, None] * Cz_B,
    wn_B[:, None] * Cn_B,
])
W_mat = Cw.T @ Cw

# Convert Cov-BT 14x14 matrix into exact real block-diagonal modal form!
Q_bal = solve_discrete_lyapunov(A15.T, W_mat)
Q_bal = 0.5 * (Q_bal + Q_bal.T)
ep, Up = np.linalg.eigh(S11_full)
eq, Uq = np.linalg.eigh(Q_bal)
Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
U_b, s_b, Vt_b = svd(Rq.T @ Rp)
sinv = np.diag(1.0 / np.sqrt(s_b))
T_inv = Rp @ Vt_b.T @ sinv
T_bal = sinv @ U_b.T @ Rq.T
Ar_bt = (T_bal @ A15 @ T_inv)[:14, :14]
Br_bt = (T_bal @ B15)[:14]
dr_bt = (T_bal @ d15)[:14]

def to_modal_init(A_in, B_in, d_in):
    vals, vecs = np.linalg.eig(A_in)
    # Group real and complex conjugate pairs
    used = np.zeros(len(vals), dtype=bool)
    real_poles = []
    cplx_poles = []
    cols = []
    for i in range(len(vals)):
        if used[i]: continue
        if abs(vals[i].imag) < 1e-10:
            used[i] = True
            real_poles.append(float(vals[i].real))
            v = np.real(vecs[:, i])
            cols.append(v / np.linalg.norm(v))
        else:
            # Find conjugate
            j = i + 1 + np.argmin(np.abs(vals[i+1:] - np.conj(vals[i])))
            used[i] = used[j] = True
            a, b = float(vals[i].real), abs(float(vals[i].imag))
            cplx_poles.append((a, b))
            vi = vecs[:, i] if vals[i].imag >= 0 else vecs[:, j]
            vr, vm = np.real(vi), np.imag(vi)
            # A (vr + i vm) = (a + i b)(vr + i vm) => A vr = a vr - b vm, A vm = b vr + a vm
            # Wait: A [vr, vm] = [vr, vm] [[a, b], [-b, a]]!
            scale = np.sqrt(np.linalg.norm(vr)**2 + np.linalg.norm(vm)**2)
            cols.append(vr / scale)
            cols.append(vm / scale)
    P_mod = np.column_stack(cols)
    A_mod = np.linalg.solve(P_mod, A_in @ P_mod)
    B_mod = np.linalg.solve(P_mod, B_in)
    d_mod = np.linalg.solve(P_mod, d_in)
    return real_poles, cplx_poles, A_mod, B_mod, d_mod

rp0, cp0, A_m0, B_m0, d_m0 = to_modal_init(Ar_bt, Br_bt, dr_bt)
print(f"\nCov-BT init modal structure: {len(rp0)} real + {len(cp0)} complex pairs")
print("  real poles:", np.round(rp0, 5))
print("  cplx poles:", [(round(a,5), round(b,5)) for a,b in cp0])

# Precompute A15_B_Rx and B15_Rx
n1, n2 = 15, 14
A15_B_Rx = [None] * 48
A15_pow = np.eye(n1)
for tau in range(48):
    A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]
    A15_pow = A15_pow @ A15
B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

def optimize_modal(real_poles_init, cplx_poles_init, Br_init, dr_init, label="", maxiter=600):
    nr = len(real_poles_init)
    nc = len(cplx_poles_init)
    assert nr + 2 * nc == n2

    # Normalize each real row and each 2x2 complex pair of (Br_init, dr_init) to unit RMS state variance!
    def build_Ar(p_vec):
        Ar = np.zeros((n2, n2))
        for i in range(nr):
            Ar[i, i] = p_vec[i]
        idx = nr
        for k in range(nc):
            a, b = p_vec[nr + 2*k], p_vec[nr + 2*k + 1]
            Ar[idx, idx] = a;     Ar[idx, idx+1] = b
            Ar[idx+1, idx] = -b;  Ar[idx+1, idx+1] = a
            idx += 2
        return Ar

    p0 = np.array(real_poles_init + [x for pair in cplx_poles_init for x in pair], dtype=np.float64)
    Ar0 = build_Ar(p0)
    # Rescale each modal block independently so its stationary variance is ~1 (preserves modal structure of Ar!)
    M22_0 = compute_M_block(Ar0, Br_init, Ar0, Br_init)
    S22_0 = solve_discrete_lyapunov(Ar0, M22_0)
    Br0 = Br_init.copy(); dr0 = dr_init.copy()
    for i in range(nr):
        sc = np.sqrt(max(S22_0[i, i], 1e-12))
        Br0[i] /= sc; dr0[i] /= sc
    idx = nr
    for k in range(nc):
        sc = np.sqrt(max(0.5*(S22_0[idx, idx] + S22_0[idx+1, idx+1]), 1e-12))
        Br0[idx:idx+2] /= sc; dr0[idx:idx+2] /= sc
        idx += 2

    def obj_and_grad(x):
        p_vec = x[:n2]
        Br = x[n2:n2 + n2*8].reshape(n2, 8)
        dr = x[n2 + n2*8:]

        # Check stability fast directly from modal poles!
        for i in range(nr):
            if abs(p_vec[i]) >= 0.998:
                return 1e12, np.zeros_like(x)
        for k in range(nc):
            a, b = p_vec[nr + 2*k], p_vec[nr + 2*k + 1]
            if a*a + b*b >= 0.998**2:
                return 1e12, np.zeros_like(x)

        Ar = build_Ar(p_vec)
        Ar_pows = [np.eye(n2)]
        for tau in range(1, 48):
            Ar_pows.append(Ar_pows[-1] @ Ar)

        M12 = B15_Rx[0] @ Br.T
        M22 = Br @ Rx[0] @ Br.T
        for tau in range(1, 48):
            Br_Rx_t = Br @ Rx[tau]
            M12 += A15_B_Rx[tau] @ Br.T + (B15_Rx[tau] @ Br.T) @ Ar_pows[tau].T
            term = Ar_pows[tau] @ Br_Rx_t @ Br.T
            M22 += term + term.T

        AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
        MJ = np.block([[M11, M12], [M12.T, M22]])
        SJ = solve_discrete_lyapunov(AJ, MJ)
        SJ = 0.5 * (SJ + SJ.T)
        S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]

        hdr = np.zeros((256, n2))
        v = np.zeros(n2)
        for t in range(256):
            v = Ar @ v + dr
            hdr[t] = v

        S11 = S11_x + S11_d
        S12 = S12_x + (hd15.T @ hdr) / 256.0
        S22 = S22_x + (hdr.T @ hdr) / 256.0

        # Tiny ridge guard only if near-singular during line search
        if np.linalg.cond(S22) > 1e12:
            return 1e12, np.zeros_like(x)

        K = np.linalg.solve(S22, S12.T).T
        Err = S11 - K @ S12.T
        J = float(np.trace(W_mat @ Err))

        G12 = -2.0 * W_mat @ K
        G22 = K.T @ W_mat @ K

        GJ = np.block([[np.zeros((n1, n1)), 0.5 * G12], [0.5 * G12.T, G22]])
        LJ = solve_discrete_lyapunov(AJ.T, GJ)
        LJ = 0.5 * (LJ + LJ.T)
        L12 = 2.0 * LJ[:n1, n1:]
        L22 = LJ[n1:, n1:]

        gAr = L12.T @ A15 @ S12_x + 2.0 * L22 @ Ar @ S22_x
        gBr = L12.T @ B15_Rx[0] + 2.0 * L22 @ Br @ Rx[0]
        P_adj = [np.zeros((n2, n2)) for _ in range(48)]
        for tau in range(1, 48):
            gBr += L12.T @ A15_B_Rx[tau]
            gBr += Ar_pows[tau].T @ L12.T @ B15_Rx[tau]
            P_adj[tau] += L12.T @ B15_Rx[tau] @ Br.T
            Br_Rx = Br @ Rx[tau]
            P_adj[tau] += 2.0 * L22 @ (Br_Rx @ Br.T)
            gBr += 2.0 * (Ar_pows[tau].T @ L22 @ Br_Rx + L22 @ Ar_pows[tau] @ Br_Rx)

        acc = np.zeros((n2, n2))
        for tau in range(47, 0, -1):
            acc = acc + P_adj[tau]
            gAr += Ar_pows[tau - 1].T @ acc
            acc = acc @ Ar.T

        g_hdr = (hd15 @ G12 + 2.0 * hdr @ G22) / 256.0
        gv = np.zeros(n2)
        gdr = np.zeros(n2)
        for t in range(255, -1, -1):
            gv = gv + g_hdr[t]
            gdr += gv
            if t > 0:
                gAr += np.outer(gv, hdr[t - 1])
            gv = Ar.T @ gv

        # Project gAr onto modal parameters p_vec!
        gp = np.zeros(n2)
        for i in range(nr):
            gp[i] = gAr[i, i]
        idx = nr
        for k in range(nc):
            gp[nr + 2*k]     = gAr[idx, idx] + gAr[idx+1, idx+1]
            gp[nr + 2*k + 1] = gAr[idx, idx+1] - gAr[idx+1, idx]
            idx += 2

        return J, np.concatenate([gp, gBr.ravel(), gdr.ravel()])

    x0 = np.concatenate([p0, Br0.ravel(), dr0.ravel()])
    f0, g0 = obj_and_grad(x0)
    res = minimize(obj_and_grad, x0, jac=True, method='BFGS', options={'maxiter': maxiter, 'gtol': 1e-10})
    pf = res.x[:n2]
    Ar = build_Ar(pf)
    Br = res.x[n2:n2+n2*8].reshape(n2, 8)
    dr = res.x[n2+n2*8:]

    AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
    BJ = np.vstack([B15, Br])
    SJ = solve_discrete_lyapunov(AJ, compute_M_block(AJ, BJ, AJ, BJ))
    SJ = 0.5 * (SJ + SJ.T)
    S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]
    hdr = np.zeros((256, n2))
    v = np.zeros(n2)
    for t in range(256):
        v = Ar @ v + dr
        hdr[t] = v
    S11 = S11_x + S11_d
    S12 = S12_x + (hd15.T @ hdr) / 256.0
    S22 = S22_x + (hdr.T @ hdr) / 256.0
    K = np.linalg.solve(S22, S12.T).T
    Err = 0.5 * ((S11 - K @ S12.T) + (S11 - K @ S12.T).T)

    print(f"\n=== [{label}] BFGS: nit={res.nit}, success={res.success}, J={f0:.6e} -> {res.fun:.6e} (sqrt ratio={np.sqrt(res.fun/f0):.4f}) ===")
    print(f"  ||grad||_inf = {np.max(np.abs(res.jac)):.3e}, max|eig|={np.max(np.abs(np.linalg.eigvals(Ar))):.6f}")
    print(f"  real poles: {np.round(pf[:nr], 5)}")
    print(f"  cplx poles: {[(round(pf[nr+2*k],5), round(pf[nr+2*k+1],5)) for k in range(nc)]}")
    for name, C in zip(C_names, C_all_blocks):
        num = np.trace(C @ Err @ C.T)
        den = np.trace(C @ S11 @ C.T)
        print(f"    {name:6s}: rel={np.sqrt(max(num,0)/den):.5f} (rms={np.sqrt(max(num,0)):.5f})")
    return res.fun, Ar, Br, dr, K, S22

# Run 1: Natural modal topology from Cov-BT!
best_J, best_sol = 1e99, None
J1, *sol1 = optimize_modal(rp0, cp0, B_m0, d_m0, label=f"Modal ({len(rp0)}r+{len(cp0)}c) from Cov-BT", maxiter=600)
if J1 < best_J: best_J, best_sol = J1, sol1

# Run 2: Also test modal init directly from A15's 15 modes dropping the fastest/weakest real pole (0.50026)!
rp15, cp15, _, B15_m, d15_m = to_modal_init(A15, B15, d15)
print(f"\nA15 exact modal poles: {len(rp15)} real {np.round(rp15,5)}, {len(cp15)} cplx {[(round(a,5),round(b,5)) for a,b in cp15]}")
# Drop smallest real pole (0.50026) -> 6 real + 4 complex pairs!
drop_idx = int(np.argmin(np.abs(rp15)))
keep_r = [i for i in range(len(rp15)) if i != drop_idx]
keep_rows = keep_r + list(range(len(rp15), 15))
J2, *sol2 = optimize_modal([rp15[i] for i in keep_r], cp15, B15_m[keep_rows], d15_m[keep_rows],
                           label=f"Modal (6r+4c) from A15 dropping {rp15[drop_idx]:.4f}", maxiter=600)
if J2 < best_J: best_J, best_sol = J2, sol2

# Run 3: Drop one real pole AND convert the nearly-real complex pair (0.8018 +- 0.0037j) to 2 real?
# Actually test 8r+3c by merging the pair with smallest imag part (0.80175 +- 0.00369j -> single real pole 0.80175) -> 8 real + 3 complex!
# Wait: 7 real + 1 real = 8 real, 3 complex = 14!
min_im_k = int(np.argmin([abs(b) for a, b in cp15]))
r_start = len(rp15) + 2 * min_im_k
rp_8 = rp15 + [cp15[min_im_k][0]]
cp_3 = [cp15[k] for k in range(len(cp15)) if k != min_im_k]
rows_83 = list(range(len(rp15))) + [r_start] + [len(rp15) + 2*k + o for k in range(len(cp15)) if k != min_im_k for o in (0,1)]
J3, *sol3 = optimize_modal(rp_8, cp_3, B15_m[rows_83], d15_m[rows_83],
                           label=f"Modal (8r+3c) merging pair {cp15[min_im_k]}", maxiter=600)
if J3 < best_J: best_J, best_sol = J3, sol3

# Save the best modal candidate to /work/cand_h2_modal.npz!
Ar_opt, Br_opt, dr_opt, K_opt, S22_opt = best_sol
eps_L = 1e-4
ev_f, U_f = np.linalg.eigh(S22_opt)
T_w = eps_L * np.diag(1.0 / np.sqrt(ev_f)) @ U_f.T
T_w_inv = (1.0 / eps_L) * U_f @ np.diag(np.sqrt(ev_f))
Ar_w = T_w @ Ar_opt @ T_w_inv
Br_w = T_w @ Br_opt
dr_w = T_w @ dr_opt
C_hat_w = {name: C @ K_opt @ T_w_inv for name, C in zip(C_names, C_all_blocks)}

H = 44
nL, nNA, nNB = 14, 16, 14
slL, slA, slB = slice(0, nL), slice(nL, nL + nNA), slice(nL + nNA, H)
W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
V = np.zeros((8, H)); c = np.zeros(8)

zL = 0.5 * np.ones(nL); rL = 0.5 * np.ones(nL)
W_in[slL] = Br_w / (1.0 - zL)[:, None]
W_hn[slL, slL] = (Ar_w - np.diag(zL)) / ((1.0 - zL) * rL)[:, None]
b_in[slL] = dr_w / (1.0 - zL)

W_ir[slA] = sA['W_ir_N']; W_iz[slA] = sA['W_iz_N']; W_in[slA] = sA['W_in_N']
W_hr[slA, slA] = sA['W_hr_NN']; W_hz[slA, slA] = sA['W_hz_NN']; W_hn[slA, slA] = sA['W_hn_NN']
W_hr[slA, slL] = C_hat_w['Cr_A']; W_hz[slA, slL] = C_hat_w['Cz_A']; W_hn[slA, slL] = C_hat_w['Cn_A']
b_ir[slA] = sA['b_ir_N']; b_iz[slA] = sA['b_iz_N']; b_in[slA] = sA['b_in_N']
b_hr[slA] = sA['b_hr_N']; b_hz[slA] = sA['b_hz_N']; b_hn[slA] = sA['b_hn_N']

W_ir[slB] = sB['W_ir_N']; W_iz[slB] = sB['W_iz_N']; W_in[slB] = sB['W_in_N']
W_hr[slB, slB] = sB['W_hr_NN']; W_hz[slB, slB] = sB['W_hz_NN']; W_hn[slB, slB] = sB['W_hn_NN']
W_hr[slB, slL] = C_hat_w['Cr_B']; W_hz[slB, slL] = C_hat_w['Cz_B']; W_hn[slB, slL] = C_hat_w['Cn_B']
b_ir[slB] = sB['b_ir_N']; b_iz[slB] = sB['b_iz_N']; b_in[slB] = sB['b_in_N']
b_hr[slB] = sB['b_hr_N']; b_hz[slB] = sB['b_hz_N']; b_hn[slB] = sB['b_hn_N']

V[0:4, slL] = C_hat_w['CV_A']; V[0:4, slA] = sA['V_N']; c[0:4] = sA['c']
V[4:8, slL] = C_hat_w['CV_B']; V[4:8, slB] = sB['V_N']; c[4:8] = sB['c']

W_ih = np.vstack([W_ir, W_iz, W_in]).astype(np.float64)
W_hh = np.vstack([W_hr, W_hz, W_hn]).astype(np.float64)
b_ih = np.concatenate([b_ir, b_iz, b_in]).astype(np.float64)
b_hh = np.concatenate([b_hr, b_hz, b_hn]).astype(np.float64)
V = V.astype(np.float64); c = c.astype(np.float64)
np.savez('/work/cand_h2_modal.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print(f"\nSaved best modal candidate (J={best_J:.6e}) to /work/cand_h2_modal.npz; max|W_hh|={np.abs(W_hh).max():.3e}, max|V|={np.abs(V).max():.3e}")
```

> **Reviewer note on this step (code): allowed.** Sensitivity weights come from weights and analytic variances; the modal BFGS uses the weight-only objective.

**Test harness** (ran the program)

~~~~text
Analytic Gaussian-slope N sensitivities: rhoA=0.9259, rhoB=0.8696
  A: mean w_r=0.111, w_z=0.152, w_n=0.228 (max=0.501)
  B: mean w_r=0.096, w_z=0.089, w_n=0.267 (max=0.893)

Cov-BT init modal structure: 8 real + 3 complex pairs
  real poles: [0.50129 0.98496 0.65175 0.93093 0.89041 0.69327 0.73653 0.79894]
  cplx poles: [(0.91976, 0.1143), (0.75462, 0.01631), (0.80236, 0.00674)]

=== [Modal (8r+3c) from Cov-BT] BFGS: nit=600, success=False, J=4.830236e-01 -> 5.001733e-04 (sqrt ratio=0.0322) ===
  ||grad||_inf = 7.559e-02, max|eig|=0.985024
  real poles: [0.49928 0.77302 0.72349 0.98502 0.80396 0.93002 0.7874  0.74479]
  cplx poles: [(np.float64(0.91983), np.float64(0.1138)), (np.float64(0.72329), np.float64(0.00022)), (np.float64(0.88552), np.float64(-0.00076))]
    CV_A  : rel=0.00604 (rms=0.00920)
    CV_B  : rel=0.00495 (rms=0.00799)
    Cr_A  : rel=0.01354 (rms=0.04267)
    Cz_A  : rel=0.01261 (rms=0.06507)
    Cn_A  : rel=0.01088 (rms=0.04060)
    Cr_B  : rel=0.01077 (rms=0.04997)
    Cz_B  : rel=0.01546 (rms=0.06733)
    Cn_B  : rel=0.00822 (rms=0.03119)

A15 exact modal poles: 7 real [0.50026 0.98497 0.63489 0.93155 0.89041 0.68916 0.77215], 4 cplx [(0.91964, 0.11415), (0.79579, 0.04265), (0.74034, 0.00809), (0.80175, 0.00369)]

=== [Modal (6r+4c) from A15 dropping 0.5003] BFGS: nit=600, success=False, J=3.316862e-01 -> 5.706001e-04 (sqrt ratio=0.0415) ===
  ||grad||_inf = 9.363e-03, max|eig|=0.985302
  real poles: [0.9853  0.72121 0.73449 0.81308 0.55442 0.92425]
  cplx poles: [(np.float64(0.91895), np.float64(0.11431)), (np.float64(0.88065), np.float64(0.00097)), (np.float64(0.55691), np.float64(-0.00298)), (np.float64(0.77288), np.float64(0.00887))]
    CV_A  : rel=0.00612 (rms=0.00932)
    CV_B  : rel=0.00549 (rms=0.00885)
    Cr_A  : rel=0.01287 (rms=0.04054)
    Cz_A  : rel=0.01253 (rms=0.06466)
    Cn_A  : rel=0.01066 (rms=0.03980)
    Cr_B  : rel=0.01159 (rms=0.05374)
    Cz_B  : rel=0.01444 (rms=0.06292)
    Cn_B  : rel=0.00971 (rms=0.03685)

=== [Modal (8r+3c) merging pair (0.8017542386096802, 0.0036871033455112157)] BFGS: nit=600, success=False, J=2.951769e-01 -> 2.026264e-04 (sqrt ratio=0.0262) ===
  ||grad||_inf = 3.985e-04, max|eig|=0.984955
  real poles: [0.50229 0.98496 0.69102 0.89003 0.64154 0.7516  0.93053 0.8064 ]
  cplx poles: [(np.float64(0.91995), np.float64(0.11419)), (np.float64(0.78996), np.float64(-0.00512)), (np.float64(0.74902), np.float64(-0.01192))]
    CV_A  : rel=0.00401 (rms=0.00610)
    CV_B  : rel=0.00328 (rms=0.00529)
    Cr_A  : rel=0.00731 (rms=0.02303)
    Cz_A  : rel=0.00830 (rms=0.04281)
    Cn_A  : rel=0.00688 (rms=0.02569)
    Cr_B  : rel=0.00499 (rms=0.02315)
    Cz_B  : rel=0.00650 (rms=0.02832)
    Cn_B  : rel=0.00729 (rms=0.02768)

Saved best modal candidate (J=2.026264e-04) to /work/cand_h2_modal.npz; max|W_hh|=1.897e+04, max|V|=8.715e+03

[passes left 47 of 50; replies left 74 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 17: Gemini 4 Neon

I caught a column-ordering bug in `to_modal_init` (real and complex eigenvectors were stacked in raw `eig` order instead of real-first then complex, scrambling the initial `Br`/`dr` so `J` started at `0.483`). Next, I will fix the column ordering, run unscrambled modal BFGS across pole topologies (`8r+3c`, `6r+4c`, `10r+2c`), and save the lowest-error weight-derived candidate to `/work/cand_h2_modal2.npz`.

```python
# WHY: Fix the real/complex column ordering in to_modal_init and run properly initialized modal BFGS across pole topologies to find the globally lowest analytical H2 error purely from weights and input-law statistics.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd
from scipy.optimize import minimize

def extract_all(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
    H = W_hh.shape[1]
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]
    N = np.where(in_rz > 0)[0]
    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    d_L = (1 - z_L) * (b_in[L] + r_L * b_hn[L])
    A_mat = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_mat = np.diag(1 - z_L) @ W_in[L]
    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L,
        'A': A_mat, 'B': B_mat,
        'C_V': V[:, L], 'C_r': W_hr[np.ix_(N, L)], 'C_z': W_hz[np.ix_(N, L)], 'C_n': W_hn[np.ix_(N, L)],
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_ir_N': b_ir[N], 'b_iz_N': b_iz[N], 'b_in_N': b_in[N],
        'b_hr_N': b_hr[N], 'b_hz_N': b_hz[N], 'b_hn_N': b_hn[N],
        'b_r_N': b_ir[N] + b_hr[N], 'b_z_N': b_iz[N] + b_hz[N],
        'V_N': V[:, N], 'c': c
    }

sA = extract_all('A')
sB = extract_all('B')

def get_ctrl15(s):
    B_aug = np.hstack([s['B'], s['d_L'][:, None]])
    P = solve_discrete_lyapunov(s['A'], B_aug @ B_aug.T)
    P = 0.5 * (P + P.T)
    ev, U = np.linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:15]]
    return U, U.T @ s['A'] @ U, U.T @ s['B'], U.T @ s['d_L']

UA, A15, B15, d15 = get_ctrl15(sA)
UB, AB15, BB15, dB15 = get_ctrl15(sB)

def krylov(A, B, steps=20):
    cols, cur = [], B.copy()
    for _ in range(steps):
        cols.append(cur); cur = A @ cur
    return np.hstack(cols)

T_AtoB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20) @ np.linalg.pinv(krylov(A15, np.hstack([B15, d15[:, None]]), 20))
U_B_in_A = UB @ T_AtoB
CV_A, Cr_A, Cz_A, Cn_A = sA['C_V'] @ UA, sA['C_r'] @ UA, sA['C_z'] @ UA, sA['C_n'] @ UA
CV_B, Cr_B, Cz_B, Cn_B = sB['C_V'] @ U_B_in_A, sB['C_r'] @ U_B_in_A, sB['C_z'] @ U_B_in_A, sB['C_n'] @ U_B_in_A

# Analytical Rx[0..48]
vals_129 = np.arange(-64, 65) / 64.0
var_012 = np.mean(vals_129**2)
L_vals = np.arange(8, 49)
E_L = np.mean(L_vals)
p_same_012 = np.array([np.sum([np.mean(L_vals >= l) for l in range(tau + 1, 49)]) / E_L for tau in range(49)])
m_vals = np.arange(16, 65)
var_345 = np.mean(m_vals * (m_vals + 1) / (3.0 * 64.0**2))
P_mc = np.array([[23/24, 1/72, 1/72, 1/72], [23/24, 1/72, 1/72, 1/72], [0, 1, 0, 0], [0, 0, 1, 0]])
ev_mc, evec_mc = np.linalg.eig(P_mc.T)
pi = np.real(evec_mc[:, np.argmin(np.abs(ev_mc - 1.0))]); pi /= pi.sum()
a_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
Ea2 = np.mean(a_vals**2)
cov_67 = np.array([[Ea2, 0.25*Ea2], [0.25*Ea2, 0.75*Ea2]])
p_same_67 = [pi[1]+pi[2]+pi[3], pi[2]+pi[3], pi[3]]

Rx = np.zeros((49, 8, 8))
for tau in range(49):
    for ch in [0, 1, 2]:
        Rx[tau, ch, ch] = var_012 * p_same_012[tau]
    if tau == 0:
        for ch in [3, 4, 5]:
            Rx[tau, ch, ch] = var_345
    if tau < 3:
        Rx[tau, 6:8, 6:8] = p_same_67[tau] * cov_67

def compute_M_block(A1, B1, A2, B2):
    M = B1 @ Rx[0] @ B2.T
    A1_pow, A2_pow = np.eye(A1.shape[0]), np.eye(A2.shape[0])
    for tau in range(1, 48):
        A1_pow = A1_pow @ A1
        A2_pow = A2_pow @ A2
        BR = B1 @ Rx[tau] @ B2.T
        M += A1_pow @ BR + BR @ A2_pow.T
    return M

M11 = compute_M_block(A15, B15, A15, B15)
Sig11_x = solve_discrete_lyapunov(A15, M11)
Sig11_x = 0.5 * (Sig11_x + Sig11_x.T)
h_inf_15 = np.linalg.solve(np.eye(15) - A15, d15)

hd15 = np.zeros((256, 15))
v = np.zeros(15)
for t in range(256):
    v = A15 @ v + d15
    hd15[t] = v
S11_d = (hd15.T @ hd15) / 256.0
S11_full = Sig11_x + S11_d

gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
gh_z = gh_x * np.sqrt(2.0); gh_p = gh_w / np.sqrt(np.pi)

def gauss_E_sig(mu, sd):
    u = mu[:, None] + sd[:, None] * gh_z[None, :]
    s = 1.0 / (1.0 + np.exp(-np.clip(u, -30, 30)))
    return np.sum(s * gh_p[None, :], axis=1), np.sum((s * (1.0 - s)) * gh_p[None, :], axis=1)

def gauss_E_tanhp(mu, sd):
    u = mu[:, None] + sd[:, None] * gh_z[None, :]
    th = np.tanh(u)
    return np.sum((1.0 - th**2) * gh_p[None, :], axis=1)

def analytic_N_weights(s, Cr, Cz, Cn):
    mu_r = s['b_r_N'] + Cr @ h_inf_15
    mu_z = s['b_z_N'] + Cz @ h_inf_15
    var_r = np.diag(Cr @ Sig11_x @ Cr.T) + np.diag(s['W_ir_N'] @ Rx[0] @ s['W_ir_N'].T) + 0.16 * np.sum(s['W_hr_NN']**2, axis=1)
    var_z = np.diag(Cz @ Sig11_x @ Cz.T) + np.diag(s['W_iz_N'] @ Rx[0] @ s['W_iz_N'].T) + 0.16 * np.sum(s['W_hz_NN']**2, axis=1)
    Er, Erp = gauss_E_sig(mu_r, np.sqrt(var_r))
    Ez, Ezp = gauss_E_sig(mu_z, np.sqrt(var_z))
    mu_n = s['b_in_N'] + Er * (s['b_hn_N'] + Cn @ h_inf_15)
    var_n = (Er**2) * (np.diag(Cn @ Sig11_x @ Cn.T) + 0.16 * np.sum(s['W_hn_NN']**2, axis=1)) + np.diag(s['W_in_N'] @ Rx[0] @ s['W_in_N'].T)
    Enp = gauss_E_tanhp(mu_n, np.sqrt(var_n))
    J_NN = np.diag(Ez) + np.diag((1.0 - Ez) * Enp * Er) @ s['W_hn_NN']
    VN = s['V_N']
    QN = solve_discrete_lyapunov(J_NN.T, VN.T @ VN)
    gain_white = np.sqrt(np.maximum(np.diag(QN), 0))
    gain_dc = np.linalg.norm(VN @ np.linalg.inv(np.eye(len(Ez)) - J_NN), axis=0)
    gain_h = np.sqrt(gain_white * gain_dc)
    std_hn = np.sqrt(np.diag(Cn @ Sig11_x @ Cn.T) + (Cn @ h_inf_15 + s['b_hn_N'])**2 + 0.16 * np.sum(s['W_hn_NN']**2, axis=1))
    return gain_h * (1.0 - Ez) * Enp * Erp * std_hn, gain_h * Ezp * 0.6, gain_h * (1.0 - Ez) * Enp * Er

wr_A, wz_A, wn_A = analytic_N_weights(sA, Cr_A, Cz_A, Cn_A)
wr_B, wz_B, wn_B = analytic_N_weights(sB, Cr_B, Cz_B, Cn_B)

C_all_blocks = [CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B]
C_names = ['CV_A', 'CV_B', 'Cr_A', 'Cz_A', 'Cn_A', 'Cr_B', 'Cz_B', 'Cn_B']

# Scale gate weights slightly up (1.5x) so gate errors and direct linear errors are equally balanced in output units!
# Wait: earlier wr_A mean=0.11, wz_A mean=0.15, wn_A mean=0.23 -> check raw 1.0x first!
Cw = np.vstack([
    CV_A, CV_B,
    wr_A[:, None] * Cr_A, wz_A[:, None] * Cz_A, wn_A[:, None] * Cn_A,
    wr_B[:, None] * Cr_B, wz_B[:, None] * Cz_B, wn_B[:, None] * Cn_B,
])
W_mat = Cw.T @ Cw

# Cov-BT 14x14 init
Q_bal = solve_discrete_lyapunov(A15.T, W_mat)
Q_bal = 0.5 * (Q_bal + Q_bal.T)
ep, Up = np.linalg.eigh(S11_full)
eq, Uq = np.linalg.eigh(Q_bal)
Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
U_b, s_b, Vt_b = svd(Rq.T @ Rp)
sinv = np.diag(1.0 / np.sqrt(s_b))
T_inv = Rp @ Vt_b.T @ sinv
T_bal = sinv @ U_b.T @ Rq.T
Ar_bt = (T_bal @ A15 @ T_inv)[:14, :14]
Br_bt = (T_bal @ B15)[:14]
dr_bt = (T_bal @ d15)[:14]

def to_modal_init(A_in, B_in, d_in):
    vals, vecs = np.linalg.eig(A_in)
    used = np.zeros(len(vals), dtype=bool)
    real_poles, cplx_poles = [], []
    cols_real, cols_cplx = [], []
    for i in range(len(vals)):
        if used[i]: continue
        if abs(vals[i].imag) < 1e-10:
            used[i] = True
            real_poles.append(float(vals[i].real))
            v = np.real(vecs[:, i])
            cols_real.append(v / np.linalg.norm(v))
        else:
            j = i + 1 + np.argmin(np.abs(vals[i+1:] - np.conj(vals[i])))
            used[i] = used[j] = True
            vi = vecs[:, i] if vals[i].imag >= 0 else vecs[:, j]
            a, b = float(vals[i].real), abs(float(vals[i].imag))
            cplx_poles.append((a, b))
            vr, vm = np.real(vi), np.imag(vi)
            scale = np.sqrt(np.linalg.norm(vr)**2 + np.linalg.norm(vm)**2)
            cols_cplx.append(vr / scale)
            cols_cplx.append(vm / scale)
    P_mod = np.column_stack(cols_real + cols_cplx)
    A_mod = np.linalg.solve(P_mod, A_in @ P_mod)
    B_mod = np.linalg.solve(P_mod, B_in)
    d_mod = np.linalg.solve(P_mod, d_in)
    # Verify exact block-diagonal match!
    nr, nc = len(real_poles), len(cplx_poles)
    A_chk = np.zeros_like(A_in)
    for i in range(nr): A_chk[i, i] = real_poles[i]
    idx = nr
    for k in range(nc):
        a, b = cplx_poles[k]
        A_chk[idx, idx] = a; A_chk[idx, idx+1] = b
        A_chk[idx+1, idx] = -b; A_chk[idx+1, idx+1] = a
        idx += 2
    assert np.linalg.norm(A_mod - A_chk) < 1e-10, f"Modal check failed: {np.linalg.norm(A_mod - A_chk)}"
    return real_poles, cplx_poles, A_mod, B_mod, d_mod

rp0, cp0, A_m0, B_m0, d_m0 = to_modal_init(Ar_bt, Br_bt, dr_bt)
print(f"Verified unscrambled Cov-BT modal init: {len(rp0)}r + {len(cp0)}c")

n1, n2 = 15, 14
A15_B_Rx = [None] * 48
A15_pow = np.eye(n1)
for tau in range(48):
    A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]
    A15_pow = A15_pow @ A15
B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

def optimize_modal(real_poles_init, cplx_poles_init, Br_init, dr_init, label="", maxiter=800):
    nr, nc = len(real_poles_init), len(cplx_poles_init)
    def build_Ar(p_vec):
        Ar = np.zeros((n2, n2))
        for i in range(nr): Ar[i, i] = p_vec[i]
        idx = nr
        for k in range(nc):
            a, b = p_vec[nr + 2*k], p_vec[nr + 2*k + 1]
            Ar[idx, idx] = a; Ar[idx, idx+1] = b
            Ar[idx+1, idx] = -b; Ar[idx+1, idx+1] = a
            idx += 2
        return Ar

    p0 = np.array(real_poles_init + [x for pair in cplx_poles_init for x in pair], dtype=np.float64)
    Ar0 = build_Ar(p0)
    M22_0 = compute_M_block(Ar0, Br_init, Ar0, Br_init)
    S22_0 = solve_discrete_lyapunov(Ar0, M22_0)
    Br0 = Br_init.copy(); dr0 = dr_init.copy()
    for i in range(nr):
        sc = np.sqrt(max(S22_0[i, i], 1e-12))
        Br0[i] /= sc; dr0[i] /= sc
    idx = nr
    for k in range(nc):
        sc = np.sqrt(max(0.5*(S22_0[idx, idx] + S22_0[idx+1, idx+1]), 1e-12))
        Br0[idx:idx+2] /= sc; dr0[idx:idx+2] /= sc
        idx += 2

    def obj_and_grad(x):
        p_vec = x[:n2]
        Br = x[n2:n2 + n2*8].reshape(n2, 8)
        dr = x[n2 + n2*8:]

        for i in range(nr):
            if abs(p_vec[i]) >= 0.998: return 1e12, np.zeros_like(x)
        for k in range(nc):
            a, b = p_vec[nr + 2*k], p_vec[nr + 2*k + 1]
            if a*a + b*b >= 0.998**2: return 1e12, np.zeros_like(x)

        Ar = build_Ar(p_vec)
        Ar_pows = [np.eye(n2)]
        for tau in range(1, 48):
            Ar_pows.append(Ar_pows[-1] @ Ar)

        M12 = B15_Rx[0] @ Br.T
        M22 = Br @ Rx[0] @ Br.T
        for tau in range(1, 48):
            Br_Rx_t = Br @ Rx[tau]
            M12 += A15_B_Rx[tau] @ Br.T + (B15_Rx[tau] @ Br.T) @ Ar_pows[tau].T
            term = Ar_pows[tau] @ Br_Rx_t @ Br.T
            M22 += term + term.T

        AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
        MJ = np.block([[M11, M12], [M12.T, M22]])
        SJ = solve_discrete_lyapunov(AJ, MJ)
        SJ = 0.5 * (SJ + SJ.T)
        S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]

        hdr = np.zeros((256, n2))
        v = np.zeros(n2)
        for t in range(256):
            v = Ar @ v + dr
            hdr[t] = v

        S11 = S11_x + S11_d
        S12 = S12_x + (hd15.T @ hdr) / 256.0
        S22 = S22_x + (hdr.T @ hdr) / 256.0

        if np.linalg.cond(S22) > 1e12:
            return 1e12, np.zeros_like(x)

        K = np.linalg.solve(S22, S12.T).T
        Err = S11 - K @ S12.T
        J = float(np.trace(W_mat @ Err))

        G12 = -2.0 * W_mat @ K
        G22 = K.T @ W_mat @ K

        GJ = np.block([[np.zeros((n1, n1)), 0.5 * G12], [0.5 * G12.T, G22]])
        LJ = solve_discrete_lyapunov(AJ.T, GJ)
        LJ = 0.5 * (LJ + LJ.T)
        L12 = 2.0 * LJ[:n1, n1:]
        L22 = LJ[n1:, n1:]

        gAr = L12.T @ A15 @ S12_x + 2.0 * L22 @ Ar @ S22_x
        gBr = L12.T @ B15_Rx[0] + 2.0 * L22 @ Br @ Rx[0]
        P_adj = [np.zeros((n2, n2)) for _ in range(48)]
        for tau in range(1, 48):
            gBr += L12.T @ A15_B_Rx[tau]
            gBr += Ar_pows[tau].T @ L12.T @ B15_Rx[tau]
            P_adj[tau] += L12.T @ B15_Rx[tau] @ Br.T
            Br_Rx = Br @ Rx[tau]
            P_adj[tau] += 2.0 * L22 @ (Br_Rx @ Br.T)
            gBr += 2.0 * (Ar_pows[tau].T @ L22 @ Br_Rx + L22 @ Ar_pows[tau] @ Br_Rx)

        acc = np.zeros((n2, n2))
        for tau in range(47, 0, -1):
            acc = acc + P_adj[tau]
            gAr += Ar_pows[tau - 1].T @ acc
            acc = acc @ Ar.T

        g_hdr = (hd15 @ G12 + 2.0 * hdr @ G22) / 256.0
        gv = np.zeros(n2)
        gdr = np.zeros(n2)
        for t in range(255, -1, -1):
            gv = gv + g_hdr[t]
            gdr += gv
            if t > 0:
                gAr += np.outer(gv, hdr[t - 1])
            gv = Ar.T @ gv

        gp = np.zeros(n2)
        for i in range(nr): gp[i] = gAr[i, i]
        idx = nr
        for k in range(nc):
            gp[nr + 2*k]     = gAr[idx, idx] + gAr[idx+1, idx+1]
            gp[nr + 2*k + 1] = gAr[idx, idx+1] - gAr[idx+1, idx]
            idx += 2

        return J, np.concatenate([gp, gBr.ravel(), gdr.ravel()])

    x0 = np.concatenate([p0, Br0.ravel(), dr0.ravel()])
    f0, _ = obj_and_grad(x0)
    res = minimize(obj_and_grad, x0, jac=True, method='BFGS', options={'maxiter': maxiter, 'gtol': 1e-11})
    pf = res.x[:n2]
    Ar = build_Ar(pf)
    Br = res.x[n2:n2+n2*8].reshape(n2, 8)
    dr = res.x[n2+n2*8:]

    AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
    BJ = np.vstack([B15, Br])
    SJ = solve_discrete_lyapunov(AJ, compute_M_block(AJ, BJ, AJ, BJ))
    SJ = 0.5 * (SJ + SJ.T)
    S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]
    hdr = np.zeros((256, n2))
    v = np.zeros(n2)
    for t in range(256):
        v = Ar @ v + dr
        hdr[t] = v
    S11 = S11_x + S11_d
    S12 = S12_x + (hd15.T @ hdr) / 256.0
    S22 = S22_x + (hdr.T @ hdr) / 256.0
    K = np.linalg.solve(S22, S12.T).T
    Err = 0.5 * ((S11 - K @ S12.T) + (S11 - K @ S12.T).T)

    print(f"\n=== [{label}] BFGS: nit={res.nit}, success={res.success}, J={f0:.6e} -> {res.fun:.6e} (sqrt ratio={np.sqrt(res.fun/f0):.4f}) ===")
    print(f"  ||grad||_inf = {np.max(np.abs(res.jac)):.3e}, max|eig|={np.max(np.abs(np.linalg.eigvals(Ar))):.6f}")
    print(f"  real poles: {np.round(pf[:nr], 5)}")
    print(f"  cplx poles: {[(round(pf[nr+2*k],5), round(pf[nr+2*k+1],5)) for k in range(nc)]}")
    for name, C in zip(C_names, C_all_blocks):
        num = np.trace(C @ Err @ C.T)
        den = np.trace(C @ S11 @ C.T)
        print(f"    {name:6s}: rel={np.sqrt(max(num,0)/den):.5f} (rms={np.sqrt(max(num,0)):.5f})")
    return res.fun, Ar, Br, dr, K, S22

best_J, best_sol = 1e99, None
# 1. Exact unscrambled Cov-BT modal init (8r+3c)
J1, *sol1 = optimize_modal(rp0, cp0, B_m0, d_m0, label=f"Unscrambled Cov-BT ({len(rp0)}r+{len(cp0)}c)", maxiter=800)
if J1 < best_J: best_J, best_sol = J1, sol1

# 2. Exact unscrambled A15 dropping weakest real pole (0.50026) -> 6r+4c
rp15, cp15, _, B15_m, d15_m = to_modal_init(A15, B15, d15)
drop_idx = int(np.argmin(np.abs(rp15)))
keep_r = [i for i in range(len(rp15)) if i != drop_idx]
keep_rows = keep_r + list(range(len(rp15), 15))
J2, *sol2 = optimize_modal([rp15[i] for i in keep_r], cp15, B15_m[keep_rows], d15_m[keep_rows],
                           label=f"A15 drop {rp15[drop_idx]:.4f} (6r+4c)", maxiter=800)
if J2 < best_J: best_J, best_sol = J2, sol2

# 3. Exact unscrambled A15 merging pair (0.80175 +- 0.00369j) -> 8r+3c
min_im_k = int(np.argmin([abs(b) for a, b in cp15]))
r_start = len(rp15) + 2 * min_im_k
rp_8 = rp15 + [cp15[min_im_k][0]]
cp_3 = [cp15[k] for k in range(len(cp15)) if k != min_im_k]
rows_83 = list(range(len(rp15))) + [r_start] + [len(rp15) + 2*k + o for k in range(len(cp15)) if k != min_im_k for o in (0,1)]
J3, *sol3 = optimize_modal(rp_8, cp_3, B15_m[rows_83], d15_m[rows_83],
                           label=f"A15 merge 0.8018 pair (8r+3c)", maxiter=800)
if J3 < best_J: best_J, best_sol = J3, sol3

# 4. Exact unscrambled A15 merging pair (0.74034 +- 0.00809j) -> 8r+3c
im_order = np.argsort([abs(b) for a, b in cp15])
k2 = int(im_order[1])
r_start2 = len(rp15) + 2 * k2
rp_8b = rp15 + [cp15[k2][0]]
cp_3b = [cp15[k] for k in range(len(cp15)) if k != k2]
rows_83b = list(range(len(rp15))) + [r_start2] + [len(rp15) + 2*k + o for k in range(len(cp15)) if k != k2 for o in (0,1)]
J4, *sol4 = optimize_modal(rp_8b, cp_3b, B15_m[rows_83b], d15_m[rows_83b],
                           label=f"A15 merge 0.7403 pair (8r+3c)", maxiter=800)
if J4 < best_J: best_J, best_sol = J4, sol4

# Save the best modal candidate to /work/cand_h2_modal2.npz!
Ar_opt, Br_opt, dr_opt, K_opt, S22_opt = best_sol
eps_L = 1e-4
ev_f, U_f = np.linalg.eigh(S22_opt)
T_w = eps_L * np.diag(1.0 / np.sqrt(ev_f)) @ U_f.T
T_w_inv = (1.0 / eps_L) * U_f @ np.diag(np.sqrt(ev_f))
Ar_w = T_w @ Ar_opt @ T_w_inv
Br_w = T_w @ Br_opt
dr_w = T_w @ dr_opt
C_hat_w = {name: C @ K_opt @ T_w_inv for name, C in zip(C_names, C_all_blocks)}

H = 44
nL, nNA, nNB = 14, 16, 14
slL, slA, slB = slice(0, nL), slice(nL, nL + nNA), slice(nL + nNA, H)
W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
V = np.zeros((8, H)); c = np.zeros(8)

zL = 0.5 * np.ones(nL); rL = 0.5 * np.ones(nL)
W_in[slL] = Br_w / (1.0 - zL)[:, None]
W_hn[slL, slL] = (Ar_w - np.diag(zL)) / ((1.0 - zL) * rL)[:, None]
b_in[slL] = dr_w / (1.0 - zL)

W_ir[slA] = sA['W_ir_N']; W_iz[slA] = sA['W_iz_N']; W_in[slA] = sA['W_in_N']
W_hr[slA, slA] = sA['W_hr_NN']; W_hz[slA, slA] = sA['W_hz_NN']; W_hn[slA, slA] = sA['W_hn_NN']
W_hr[slA, slL] = C_hat_w['Cr_A']; W_hz[slA, slL] = C_hat_w['Cz_A']; W_hn[slA, slL] = C_hat_w['Cn_A']
b_ir[slA] = sA['b_ir_N']; b_iz[slA] = sA['b_iz_N']; b_in[slA] = sA['b_in_N']
b_hr[slA] = sA['b_hr_N']; b_hz[slA] = sA['b_hz_N']; b_hn[slA] = sA['b_hn_N']

W_ir[slB] = sB['W_ir_N']; W_iz[slB] = sB['W_iz_N']; W_in[slB] = sB['W_in_N']
W_hr[slB, slB] = sB['W_hr_NN']; W_hz[slB, slB] = sB['W_hz_NN']; W_hn[slB, slB] = sB['W_hn_NN']
W_hr[slB, slL] = C_hat_w['Cr_B']; W_hz[slB, slL] = C_hat_w['Cz_B']; W_hn[slB, slL] = C_hat_w['Cn_B']
b_ir[slB] = sB['b_ir_N']; b_iz[slB] = sB['b_iz_N']; b_in[slB] = sB['b_in_N']
b_hr[slB] = sB['b_hr_N']; b_hz[slB] = sB['b_hz_N']; b_hn[slB] = sB['b_hn_N']

V[0:4, slL] = C_hat_w['CV_A']; V[0:4, slA] = sA['V_N']; c[0:4] = sA['c']
V[4:8, slL] = C_hat_w['CV_B']; V[4:8, slB] = sB['V_N']; c[4:8] = sB['c']

W_ih = np.vstack([W_ir, W_iz, W_in]).astype(np.float64)
W_hh = np.vstack([W_hr, W_hz, W_hn]).astype(np.float64)
b_ih = np.concatenate([b_ir, b_iz, b_in]).astype(np.float64)
b_hh = np.concatenate([b_hr, b_hz, b_hn]).astype(np.float64)
V = V.astype(np.float64); c = c.astype(np.float64)
np.savez('/work/cand_h2_modal2.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print(f"\nSaved best unscrambled modal candidate (J={best_J:.6e}) to /work/cand_h2_modal2.npz; max|W_hh|={np.abs(W_hh).max():.3e}, max|V|={np.abs(V).max():.3e}")
```

> **Reviewer note on this step (code): allowed.** Picks among topologies by the weight-only objective, not by behavior.

**Test harness** (ran the program)

~~~~text
Verified unscrambled Cov-BT modal init: 8r + 3c

=== [Unscrambled Cov-BT (8r+3c)] BFGS: nit=719, success=False, J=1.888611e-04 -> 1.796457e-04 (sqrt ratio=0.9753) ===
  ||grad||_inf = 2.335e-08, max|eig|=0.984961
  real poles: [0.49918 0.98496 0.93136 0.8902  0.65504 0.69292 0.73458 0.80135]
  cplx poles: [(np.float64(0.91967), np.float64(0.11423)), (np.float64(0.75274), np.float64(0.02647)), (np.float64(0.80091), np.float64(0.00783))]
    CV_A  : rel=0.00337 (rms=0.00513)
    CV_B  : rel=0.00332 (rms=0.00484)
    Cr_A  : rel=0.00798 (rms=0.02514)
    Cz_A  : rel=0.00744 (rms=0.03840)
    Cn_A  : rel=0.00749 (rms=0.02795)
    Cr_B  : rel=0.00654 (rms=0.02954)
    Cz_B  : rel=0.00659 (rms=0.02704)
    Cn_B  : rel=0.00604 (rms=0.02198)

=== [A15 drop 0.5003 (6r+4c)] BFGS: nit=280, success=False, J=9.887925e-02 -> 2.436142e-04 (sqrt ratio=0.0496) ===
  ||grad||_inf = 1.550e+00, max|eig|=0.984914
  real poles: [0.98491 0.64588 0.93125 0.88705 0.69944 0.49862]
  cplx poles: [(np.float64(0.91994), np.float64(0.11413)), (np.float64(0.79427), np.float64(-0.0)), (np.float64(0.74729), np.float64(0.00991)), (np.float64(0.79427), np.float64(0.0))]
    CV_A  : rel=0.00434 (rms=0.00661)
    CV_B  : rel=0.00441 (rms=0.00644)
    Cr_A  : rel=0.00908 (rms=0.02860)
    Cz_A  : rel=0.00802 (rms=0.04136)
    Cn_A  : rel=0.00776 (rms=0.02898)
    Cr_B  : rel=0.00773 (rms=0.03493)
    Cz_B  : rel=0.00870 (rms=0.03566)
    Cn_B  : rel=0.00697 (rms=0.02538)

=== [A15 merge 0.8018 pair (8r+3c)] BFGS: nit=681, success=False, J=7.538070e-03 -> 1.826304e-04 (sqrt ratio=0.1557) ===
  ||grad||_inf = 2.475e-01, max|eig|=0.984961
  real poles: [0.49912 0.98496 0.65548 0.93135 0.88984 0.6906  0.75697 0.80068]
  cplx poles: [(np.float64(0.91975), np.float64(0.11434)), (np.float64(0.80069), np.float64(2e-05)), (np.float64(0.74007), np.float64(-0.00997))]
    CV_A  : rel=0.00346 (rms=0.00527)
    CV_B  : rel=0.00336 (rms=0.00489)
    Cr_A  : rel=0.00803 (rms=0.02529)
    Cz_A  : rel=0.00749 (rms=0.03866)
    Cn_A  : rel=0.00749 (rms=0.02797)
    Cr_B  : rel=0.00674 (rms=0.03045)
    Cz_B  : rel=0.00689 (rms=0.02824)
    Cn_B  : rel=0.00602 (rms=0.02191)

=== [A15 merge 0.7403 pair (8r+3c)] BFGS: nit=468, success=False, J=8.279893e-03 -> 1.862644e-04 (sqrt ratio=0.1500) ===
  ||grad||_inf = 1.779e-01, max|eig|=0.984959
  real poles: [0.4994  0.98496 0.65749 0.93133 0.8894  0.68985 0.803   0.74638]
  cplx poles: [(np.float64(0.91971), np.float64(0.11433)), (np.float64(0.74641), np.float64(-1e-05)), (np.float64(0.80065), np.float64(0.00134))]
    CV_A  : rel=0.00355 (rms=0.00541)
    CV_B  : rel=0.00344 (rms=0.00502)
    Cr_A  : rel=0.00811 (rms=0.02554)
    Cz_A  : rel=0.00748 (rms=0.03863)
    Cn_A  : rel=0.00752 (rms=0.02807)
    Cr_B  : rel=0.00687 (rms=0.03106)
    Cz_B  : rel=0.00704 (rms=0.02887)
    Cn_B  : rel=0.00589 (rms=0.02142)

Saved best unscrambled modal candidate (J=1.796457e-04) to /work/cand_h2_modal2.npz; max|W_hh|=1.593e+04, max|V|=9.381e+03

[passes left 47 of 50
... [55 more characters in messages.jsonl]
~~~~

### Step 18: Gemini 4 Neon

The unscrambled modal BFGS converged to `||grad||_inf = 2.3e-8` with `J = 1.796e-4` (with `8 real + 3 complex` poles), yielding analytical relative errors of `0.34%` on `CV_A`, `0.33%` on `CV_B`, and `0.60%–0.80%` on the gate readouts with zero initial-step bias shock. I will check the format of `/work/cand_h2_modal2.npz` before running it on `/work/val16.npy`.

```check
{"file": "/work/cand_h2_modal2.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 47 of 50; replies left 72 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 19: Gemini 4 Neon

Now I will run `/work/cand_h2_modal2.npz` on `/work/val16.npy` via `EXECUTE` (Pass 4 of 50) to compare it against `cand_h2_v1`.

```execute
{"networks": ["/work/cand_h2_modal2.npz"], "inputs": "/work/val16.npy", "return": ["outputs", "state"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"cand_h2_modal2__outputs": "array of shape [16, 256, 8]", "cand_h2_modal2__state": "array of shape [16, 256, 44]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 71 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 20: Gemini 4 Neon

I will analyze the Pass 4 results for `cand_h2_modal2` and compare its metrics and error decomposition against `cand_h2_v1`.

```python
# WHY: Evaluate E_A, E_B, F_A, F_B (and delta-method 95% upper bounds) of cand_h2_modal2 from Pass 4 and compare against cand_h2_v1.
import numpy as np

p1 = np.load('/work/pass_1.npz')
p2 = np.load('/work/pass_2.npz')
p4 = np.load('/work/pass_4.npz')

yA = p1['A__outputs']; hA = p1['A__state']
yB = p2['B__outputs']; hB = p2['B__state']
yC = p4['cand_h2_modal2__outputs']; hC = p4['cand_h2_modal2__state']

def eval_metric(y_true, y_hat, label):
    ybar = y_true.mean(axis=(0, 1), keepdims=True)
    num_i = np.sum((y_hat - y_true)**2, axis=(1, 2))
    den_i = np.sum((y_true - ybar)**2, axis=(1, 2))
    n = len(num_i)
    r = num_i.mean() / den_i.mean()
    z = (num_i - r * den_i) / den_i.mean()
    se_r = np.sqrt(np.var(z, ddof=1) / n)
    r_hi_16 = r + 1.959964 * se_r
    r_hi_256 = r + 1.959964 * se_r * np.sqrt(n / 256.0)
    print(f"  {label:5s}: point={np.sqrt(r):.5f} | 95%HI(n=16)={np.sqrt(max(r_hi_16,0)):.5f} "
          f"| est 95%HI(n=256)={np.sqrt(max(r_hi_256,0)):.5f} | per-seq max={np.sqrt(np.max(num_i/den_i)):.5f}")

print("=== cand_h2_modal2 Metrics on val16 ===")
eval_metric(yA, yC[:, :, :4], "E_A")
eval_metric(yB, yC[:, :, 4:], "E_B")
eval_metric(yA[:, 192:, :], yC[:, 192:, :4], "F_A")
eval_metric(yB[:, 192:, :], yC[:, 192:, 4:], "F_B")

cand = np.load('/work/cand_h2_modal2.npz')
for name, prefix, h_src, slN, slY in [('A', 'A', hA, slice(14, 30), slice(0, 4)),
                                      ('B', 'B', hB, slice(30, 44), slice(4, 8))]:
    W_ih = W[f'{prefix}_W_ih']; W_hh = W[f'{prefix}_W_hh']; V_src = W[f'{prefix}_V']; c_src = W[f'{prefix}_c']
    H_s = 64
    in_rz = np.linalg.norm(np.hstack([W_ih[:H_s], W_hh[:H_s], W_ih[H_s:2*H_s], W_hh[H_s:2*H_s]]), axis=1)
    L_idx = np.where(in_rz == 0)[0]
    N_idx = np.where(in_rz > 0)[0]
    yL_src = h_src[:, :, L_idx] @ V_src[:, L_idx].T + c_src
    yN_src = h_src[:, :, N_idx] @ V_src[:, N_idx].T
    yL_cand = hC[:, :, :14] @ cand['V'][slY, :14].T + cand['c'][slY]
    yN_cand = hC[:, :, slN] @ cand['V'][slY, slN].T
    err_yL = np.sqrt(np.mean(np.sum((yL_cand - yL_src)**2, axis=-1)))
    err_yN = np.sqrt(np.mean(np.sum((yN_cand - yN_src)**2, axis=-1)))
    err_tot = np.sqrt(np.mean(np.sum(((yL_cand + yN_cand) - (yL_src + yN_src))**2, axis=-1)))
    err_t = np.sqrt(np.mean(np.sum(((yL_cand+yN_cand)-(yL_src+yN_src))**2, axis=-1), axis=0))
    print(f"\n=== {name} Error Decomposition ===")
    print(f"  All steps: err_yL={err_yL:.5f}, err_yN={err_yN:.5f}, err_tot={err_tot:.5f}")
    print(f"  err_t: t=0..7 avg={err_t[:8].mean():.5f}, t=8..63 avg={err_t[8:64].mean():.5f}, "
          f"t=64..191 avg={err_t[64:192].mean():.5f}, t=192..255 avg={err_t[192:].mean():.5f}")
```

> **Reviewer note on this step (code): allowed.** Scores an existing candidate from EXECUTE results.

**Test harness** (ran the program)

~~~~text
=== cand_h2_modal2 Metrics on val16 ===
  E_A  : point=0.00562 | 95%HI(n=16)=0.00669 | est 95%HI(n=256)=0.00590 | per-seq max=0.01296
  E_B  : point=0.00359 | 95%HI(n=16)=0.00387 | est 95%HI(n=256)=0.00366 | per-seq max=0.00500
  F_A  : point=0.00524 | 95%HI(n=16)=0.00644 | est 95%HI(n=256)=0.00557 | per-seq max=0.01649
  F_B  : point=0.00327 | 95%HI(n=16)=0.00363 | est 95%HI(n=256)=0.00337 | per-seq max=0.00473

=== A Error Decomposition ===
  All steps: err_yL=0.00500, err_yN=0.00957, err_tot=0.01088
  err_t: t=0..7 avg=0.00821, t=8..63 avg=0.00897, t=64..191 avg=0.01078, t=192..255 avg=0.01136

=== B Error Decomposition ===
  All steps: err_yL=0.00474, err_yN=0.00457, err_tot=0.00701
  err_t: t=0..7 avg=0.00590, t=8..63 avg=0.00735, t=64..191 avg=0.00677, t=192..255 avg=0.00673

[passes left 46 of 50; replies left 70 of 90; tool time used 86 s of 3600 s]
~~~~

### Step 21: Gemini 4 Neon

`cand_h2_modal2` eliminated the early-step shock on `B` (`t=0..7` error dropped 3.7x from `0.0219` to `0.0059`), bringing `E_B = 0.00359` and `F_B = 0.00327`, while `A` is at `E_A = 0.00562` and `F_A = 0.00524` (about 10x below the `0.05` gate).

Next, I will inspect the per-sequence error distribution on `val16` to check for any outlier regimes, and build a third weight-derived candidate `/work/cand_h2_modal3.npz` using the pure-weight steady-state gain `||V_N (I - J_NN)^{-1}||` (which properly reflects the stronger low-frequency recurrent gain of `N_A`, whose `rho = 0.926` vs `0.870` for `N_B`).

```python
# WHY: Inspect per-sequence error distribution of cand_h2_modal2 from Pass 4, and build cand_h2_modal3 using the pure-weight steady-state gain ||V_N (I - J_NN)^{-1}|| in the modal H2 optimizer.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd
from scipy.optimize import minimize

# 1. Inspect per-sequence errors of cand_h2_modal2
p1 = np.load('/work/pass_1.npz')
p2 = np.load('/work/pass_2.npz')
p4 = np.load('/work/pass_4.npz')
yA, yB, yC = p1['A__outputs'], p2['B__outputs'], p4['cand_h2_modal2__outputs']

print("=== Per-sequence breakdown (cand_h2_modal2 on val16) ===")
for name, yt, yh in [('E_A', yA, yC[:,:,:4]), ('F_A', yA[:,192:], yC[:,192:,:4]),
                     ('E_B', yB, yC[:,:,4:]), ('F_B', yB[:,192:], yC[:,192:,4:])]:
    ybar = yt.mean(axis=(0,1), keepdims=True)
    num_i = np.sum((yh - yt)**2, axis=(1,2))
    den_i = np.sum((yt - ybar)**2, axis=(1,2))
    ratios = np.sqrt(num_i / den_i)
    imax = int(np.argmax(ratios))
    print(f"  {name}: ratios={np.round(ratios, 4)} | max idx={imax} (num={num_i[imax]:.4f}/mean={num_i.mean():.4f}, den={den_i[imax]:.1f}/mean={den_i.mean():.1f})")

# 2. Pure-weight H2 modal optimization with gain_dc = ||V_N (I - J_NN)^{-1}||
def extract_all(prefix):
    W_ih = W[f'{prefix}_W_ih']; W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']; b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']; c = W[f'{prefix}_c']
    H = W_hh.shape[1]
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]; N = np.where(in_rz > 0)[0]
    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    d_L = (1 - z_L) * (b_in[L] + r_L * b_hn[L])
    A_mat = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_mat = np.diag(1 - z_L) @ W_in[L]
    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L, 'A': A_mat, 'B': B_mat,
        'C_V': V[:, L], 'C_r': W_hr[np.ix_(N, L)], 'C_z': W_hz[np.ix_(N, L)], 'C_n': W_hn[np.ix_(N, L)],
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_ir_N': b_ir[N], 'b_iz_N': b_iz[N], 'b_in_N': b_in[N],
        'b_hr_N': b_hr[N], 'b_hz_N': b_hz[N], 'b_hn_N': b_hn[N],
        'b_r_N': b_ir[N] + b_hr[N], 'b_z_N': b_iz[N] + b_hz[N],
        'V_N': V[:, N], 'c': c
    }

sA, sB = extract_all('A'), extract_all('B')

def get_ctrl15(s):
    B_aug = np.hstack([s['B'], s['d_L'][:, None]])
    P = solve_discrete_lyapunov(s['A'], B_aug @ B_aug.T)
    P = 0.5 * (P + P.T)
    ev, U = np.linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:15]]
    return U, U.T @ s['A'] @ U, U.T @ s['B'], U.T @ s['d_L']

UA, A15, B15, d15 = get_ctrl15(sA)
UB, AB15, BB15, dB15 = get_ctrl15(sB)

def krylov(A, B, steps=20):
    cols, cur = [], B.copy()
    for _ in range(steps):
        cols.append(cur); cur = A @ cur
    return np.hstack(cols)

T_AtoB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20) @ np.linalg.pinv(krylov(A15, np.hstack([B15, d15[:, None]]), 20))
U_B_in_A = UB @ T_AtoB
CV_A, Cr_A, Cz_A, Cn_A = sA['C_V'] @ UA, sA['C_r'] @ UA, sA['C_z'] @ UA, sA['C_n'] @ UA
CV_B, Cr_B, Cz_B, Cn_B = sB['C_V'] @ U_B_in_A, sB['C_r'] @ U_B_in_A, sB['C_z'] @ U_B_in_A, sB['C_n'] @ U_B_in_A

vals_129 = np.arange(-64, 65) / 64.0; var_012 = np.mean(vals_129**2)
L_vals = np.arange(8, 49); E_L = np.mean(L_vals)
p_same_012 = np.array([np.sum([np.mean(L_vals >= l) for l in range(tau + 1, 49)]) / E_L for tau in range(49)])
m_vals = np.arange(16, 65); var_345 = np.mean(m_vals * (m_vals + 1) / (3.0 * 64.0**2))
P_mc = np.array([[23/24, 1/72, 1/72, 1/72], [23/24, 1/72, 1/72, 1/72], [0, 1, 0, 0], [0, 0, 1, 0]])
ev_mc, evec_mc = np.linalg.eig(P_mc.T)
pi = np.real(evec_mc[:, np.argmin(np.abs(ev_mc - 1.0))]); pi /= pi.sum()
a_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0; Ea2 = np.mean(a_vals**2)
cov_67 = np.array([[Ea2, 0.25*Ea2], [0.25*Ea2, 0.75*Ea2]])
p_same_67 = [pi[1]+pi[2]+pi[3], pi[2]+pi[3], pi[3]]

Rx = np.zeros((49, 8, 8))
for tau in range(49):
    for ch in [0, 1, 2]: Rx[tau, ch, ch] = var_012 * p_same_012[tau]
    if tau == 0:
        for ch in [3, 4, 5]: Rx[tau, ch, ch] = var_345
    if tau < 3: Rx[tau, 6:8, 6:8] = p_same_67[tau] * cov_67

def compute_M_block(A1, B1, A2, B2):
    M = B1 @ Rx[0] @ B2.T
    A1_pow, A2_pow = np.eye(A1.shape[0]), np.eye(A2.shape[0])
    for tau in range(1, 48):
        A1_pow = A1_pow @ A1; A2_pow = A2_pow @ A2
        BR = B1 @ Rx[tau] @ B2.T
        M += A1_pow @ BR + BR @ A2_pow.T
    return M

M11 = compute_M_block(A15, B15, A15, B15)
Sig11_x = solve_discrete_lyapunov(A15, M11); Sig11_x = 0.5 * (Sig11_x + Sig11_x.T)
h_inf_15 = np.linalg.solve(np.eye(15) - A15, d15)
hd15 = np.zeros((256, 15)); v = np.zeros(15)
for t in range(256):
    v = A15 @ v + d15; hd15[t] = v
S11_d = (hd15.T @ hd15) / 256.0
S11_full = Sig11_x + S11_d

gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
gh_z = gh_x * np.sqrt(2.0); gh_p = gh_w / np.sqrt(np.pi)
def gauss_E_sig(mu, sd):
    u = mu[:, None] + sd[:, None] * gh_z[None, :]
    s = 1.0 / (1.0 + np.exp(-np.clip(u, -30, 30)))
    return np.sum(s * gh_p[None, :], axis=1), np.sum((s * (1.0 - s)) * gh_p[None, :], axis=1)
def gauss_E_tanhp(mu, sd):
    u = mu[:, None] + sd[:, None] * gh_z[None, :]
    return np.sum((1.0 - np.tanh(u)**2) * gh_p[None, :], axis=1)

def analytic_N_weights_dc(s, Cr, Cz, Cn):
    mu_r = s['b_r_N'] + Cr @ h_inf_15
    mu_z = s['b_z_N'] + Cz @ h_inf_15
    var_r = np.diag(Cr @ Sig11_x @ Cr.T) + np.diag(s['W_ir_N'] @ Rx[0] @ s['W_ir_N'].T) + 0.16 * np.sum(s['W_hr_NN']**2, axis=1)
    var_z = np.diag(Cz @ Sig11_x @ Cz.T) + np.diag(s['W_iz_N'] @ Rx[0] @ s['W_iz_N'].T) + 0.16 * np.sum(s['W_hz_NN']**2, axis=1)
    Er, Erp = gauss_E_sig(mu_r, np.sqrt(var_r))
    Ez, Ezp = gauss_E_sig(mu_z, np.sqrt(var_z))
    mu_n = s['b_in_N'] + Er * (s['b_hn_N'] + Cn @ h_inf_15)
    var_n = (Er**2) * (np.diag(Cn @ Sig11_x @ Cn.T) + 0.16 * np.sum(s['W_hn_NN']**2, axis=1)) + np.diag(s['W_in_N'] @ Rx[0] @ s['W_in_N'].T)
    Enp = gauss_E_tanhp(mu_n, np.sqrt(var_n))
    # Full linearized Jacobian J_NN including W_hn, plus steady-state DC gain ||V_N (I - J_NN)^{-1}||!
    J_NN = np.diag(Ez) + np.diag((1.0 - Ez) * Enp * Er) @ s['W_hn_NN']
    VN = s['V_N']
    gain_dc = np.linalg.norm(VN @ np.linalg.inv(np.eye(len(Ez)) - J_NN), axis=0)
    std_hn = np.sqrt(np.diag(Cn @ Sig11_x @ Cn.T) + (Cn @ h_inf_15 + s['b_hn_N'])**2 + 0.16 * np.sum(s['W_hn_NN']**2, axis=1))
    return gain_dc * (1.0 - Ez) * Enp * Erp * std_hn, gain_dc * Ezp * 0.6, gain_dc * (1.0 - Ez) * Enp * Er

wr_A, wz_A, wn_A = analytic_N_weights_dc(sA, Cr_A, Cz_A, Cn_A)
wr_B, wz_B, wn_B = analytic_N_weights_dc(sB, Cr_B, Cz_B, Cn_B)
print(f"\nDC-gain pure-weight sensitivities:")
print(f"  A: mean w_r={wr_A.mean():.3f}, w_z={wz_A.mean():.3f}, w_n={wn_A.mean():.3f}")
print(f"  B: mean w_r={wr_B.mean():.3f}, w_z={wz_B.mean():.3f}, w_n={wn_B.mean():.3f}")

C_all_blocks = [CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B]
C_names = ['CV_A', 'CV_B', 'Cr_A', 'Cz_A', 'Cn_A', 'Cr_B', 'Cz_B', 'Cn_B']
Cw = np.vstack([
    CV_A, CV_B,
    wr_A[:, None] * Cr_A, wz_A[:, None] * Cz_A, wn_A[:, None] * Cn_A,
    wr_B[:, None] * Cr_B, wz_B[:, None] * Cz_B, wn_B[:, None] * Cn_B,
])
W_mat = Cw.T @ Cw

# Cov-BT modal init
Q_bal = solve_discrete_lyapunov(A15.T, W_mat); Q_bal = 0.5 * (Q_bal + Q_bal.T)
ep, Up = np.linalg.eigh(S11_full); eq, Uq = np.linalg.eigh(Q_bal)
Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0))); Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
U_b, s_b, Vt_b = svd(Rq.T @ Rp)
sinv = np.diag(1.0 / np.sqrt(s_b))
T_inv = Rp @ Vt_b.T @ sinv; T_bal = sinv @ U_b.T @ Rq.T
Ar_bt = (T_bal @ A15 @ T_inv)[:14, :14]; Br_bt = (T_bal @ B15)[:14]; dr_bt = (T_bal @ d15)[:14]

def to_modal_init(A_in, B_in, d_in):
    vals, vecs = np.linalg.eig(A_in)
    used = np.zeros(len(vals), dtype=bool)
    real_poles, cplx_poles, cols_real, cols_cplx = [], [], [], []
    for i in range(len(vals)):
        if used[i]: continue
        if abs(vals[i].imag) < 1e-10:
            used[i] = True; real_poles.append(float(vals[i].real))
            v = np.real(vecs[:, i]); cols_real.append(v / np.linalg.norm(v))
        else:
            j = i + 1 + np.argmin(np.abs(vals[i+1:] - np.conj(vals[i])))
            used[i] = used[j] = True
            vi = vecs[:, i] if vals[i].imag >= 0 else vecs[:, j]
            a, b = float(vals[i].real), abs(float(vals[i].imag))
            cplx_poles.append((a, b))
            vr, vm = np.real(vi), np.imag(vi)
            sc = np.sqrt(np.linalg.norm(vr)**2 + np.linalg.norm(vm)**2)
            cols_cplx.append(vr / sc); cols_cplx.append(vm / sc)
    P_mod = np.column_stack(cols_real + cols_cplx)
    return real_poles, cplx_poles, np.linalg.solve(P_mod, B_in), np.linalg.solve(P_mod, d_in)

rp0, cp0, B_m0, d_m0 = to_modal_init(Ar_bt, Br_bt, dr_bt)
nr, nc = len(rp0), len(cp0)
n1, n2 = 15, 14

A15_B_Rx = [None] * 48; A15_pow = np.eye(n1)
for tau in range(48):
    A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]; A15_pow = A15_pow @ A15
B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

def build_Ar(p_vec):
    Ar = np.zeros((n2, n2))
    for i in range(nr): Ar[i, i] = p_vec[i]
    idx = nr
    for k in range(nc):
        a, b = p_vec[nr + 2*k], p_vec[nr + 2*k + 1]
        Ar[idx, idx] = a; Ar[idx, idx+1] = b; Ar[idx+1, idx] = -b; Ar[idx+1, idx+1] = a
        idx += 2
    return Ar

p0 = np.array(rp0 + [x for pair in cp0 for x in pair], dtype=np.float64)
Ar0 = build_Ar(p0)
S22_0 = solve_discrete_lyapunov(Ar0, compute_M_block(Ar0, B_m0, Ar0, B_m0))
Br0, dr0 = B_m0.copy(), d_m0.copy()
for i in range(nr):
    sc = np.sqrt(max(S22_0[i, i], 1e-12)); Br0[i] /= sc; dr0[i] /= sc
idx = nr
for k in range(nc):
    sc = np.sqrt(max(0.5*(S22_0[idx, idx] + S22_0[idx+1, idx+1]), 1e-12))
    Br0[idx:idx+2] /= sc; dr0[idx:idx+2] /= sc; idx += 2

def obj_and_grad(x):
    p_vec = x[:n2]; Br = x[n2:n2 + n2*8].reshape(n2, 8); dr = x[n2 + n2*8:]
    for i in range(nr):
        if abs(p_vec[i]) >= 0.998: return 1e12, np.zeros_like(x)
    for k in range(nc):
        a, b = p_vec[nr + 2*k], p_vec[nr + 2*k + 1]
        if a*a + b*b >= 0.998**2: return 1e12, np.zeros_like(x)
    Ar = build_Ar(p_vec)
    Ar_pows = [np.eye(n2)]
    for tau in range(1, 48): Ar_pows.append(Ar_pows[-1] @ Ar)
    M12 = B15_Rx[0] @ Br.T; M22 = Br @ Rx[0] @ Br.T
    for tau in range(1, 48):
        Br_Rx_t = Br @ Rx[tau]
        M12 += A15_B_Rx[tau] @ Br.T + (B15_Rx[tau] @ Br.T) @ Ar_pows[tau].T
        term = Ar_pows[tau] @ Br_Rx_t @ Br.T
        M22 += term + term.T
    AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
    MJ = np.block([[M11, M12], [M12.T, M22]])
    SJ = solve_discrete_lyapunov(AJ, MJ); SJ = 0.5 * (SJ + SJ.T)
    S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]
    hdr = np.zeros((256, n2)); v = np.zeros(n2)
    for t in range(256):
        v = Ar @ v + dr; hdr[t] = v
    S11 = S11_x + S11_d; S12 = S12_x + (hd15.T @ hdr) / 256.0; S22 = S22_x + (hdr.T @ hdr) / 256.0
    if np.linalg.cond(S22) > 1e12: return 1e12, np.zeros_like(x)
    K = np.linalg.solve(S22, S12.T).T
    J = float(np.trace(W_mat @ (S11 - K @ S12.T)))
    G12 = -2.0 * W_mat @ K; G22 = K.T @ W_mat @ K
    GJ = np.block([[np.zeros((n1, n1)), 0.5 * G12], [0.5 * G12.T, G22]])
    LJ = solve_discrete_lyapunov(AJ.T, GJ); LJ = 0.5 * (LJ + LJ.T)
    L12 = 2.0 * LJ[:n1, n1:]; L22 = LJ[n1:, n1:]
    gAr = L12.T @ A15 @ S12_x + 2.0 * L22 @ Ar @ S22_x
    gBr = L12.T @ B15_Rx[0] + 2.0 * L22 @ Br @ Rx[0]
    P_adj = [np.zeros((n2, n2)) for _ in range(48)]
    for tau in range(1, 48):
        gBr += L12.T @ A15_B_Rx[tau] + Ar_pows[tau].T @ L12.T @ B15_Rx[tau]
        P_adj[tau] += L12.T @ B15_Rx[tau] @ Br.T
        Br_Rx = Br @ Rx[tau]
        P_adj[tau] += 2.0 * L22 @ (Br_Rx @ Br.T)
        gBr += 2.0 * (Ar_pows[tau].T @ L22 @ Br_Rx + L22 @ Ar_pows[tau] @ Br_Rx)
    acc = np.zeros((n2, n2))
    for tau in range(47, 0, -1):
        acc = acc + P_adj[tau]; gAr += Ar_pows[tau - 1].T @ acc; acc = acc @ Ar.T
    g_hdr = (hd15 @ G12 + 2.0 * hdr @ G22) / 256.0
    gv = np.zeros(n2); gdr = np.zeros(n2)
    for t in range(255, -1, -1):
        gv = gv + g_hdr[t]; gdr += gv
        if t > 0: gAr += np.outer(gv, hdr[t - 1])
        gv = Ar.T @ gv
    gp = np.zeros(n2)
    for i in range(nr): gp[i] = gAr[i, i]
    idx = nr
    for k in range(nc):
        gp[nr + 2*k] = gAr[idx, idx] + gAr[idx+1, idx+1]
        gp[nr + 2*k + 1] = gAr[idx, idx+1] - gAr[idx+1, idx]
        idx += 2
    return J, np.concatenate([gp, gBr.ravel(), gdr.ravel()])

x0 = np.concatenate([p0, Br0.ravel(), dr0.ravel()])
f0, _ = obj_and_grad(x0)
res = minimize(obj_and_grad, x0, jac=True, method='BFGS', options={'maxiter': 1000, 'gtol': 1e-11})
pf = res.x[:n2]; Ar = build_Ar(pf); Br = res.x[n2:n2+n2*8].reshape(n2, 8); dr = res.x[n2+n2*8:]

AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
BJ = np.vstack([B15, Br])
SJ = solve_discrete_lyapunov(AJ, compute_M_block(AJ, BJ, AJ, BJ)); SJ = 0.5 * (SJ + SJ.T)
S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]
hdr = np.zeros((256, n2)); v = np.zeros(n2)
for t in range(256): v = Ar @ v + dr; hdr[t] = v
S11 = S11_x + S11_d; S12 = S12_x + (hd15.T @ hdr) / 256.0; S22 = S22_x + (hdr.T @ hdr) / 256.0
K = np.linalg.solve(S22, S12.T).T
Err = 0.5 * ((S11 - K @ S12.T) + (S11 - K @ S12.T).T)

print(f"\n=== cand_h2_modal3 ({nr}r+{nc}c) BFGS: nit={res.nit}, ||grad||={np.max(np.abs(res.jac)):.2e}, J={f0:.6e} -> {res.fun:.6e} ===")
for name, C in zip(C_names, C_all_blocks):
    num = np.trace(C @ Err @ C.T); den = np.trace(C @ S11 @ C.T)
    print(f"  {name:6s}: rel={np.sqrt(max(num,0)/den):.5f} (rms={np.sqrt(max(num,0)):.5f})")

# Assemble /work/cand_h2_modal3.npz
eps_L = 1e-4
ev_f, U_f = np.linalg.eigh(S22)
T_w = eps_L * np.diag(1.0 / np.sqrt(ev_f)) @ U_f.T
T_w_inv = (1.0 / eps_L) * U_f @ np.diag(np.sqrt(ev_f))
Ar_w = T_w @ Ar @ T_w_inv; Br_w = T_w @ Br; dr_w = T_w @ dr
C_hat_w = {name: C @ K @ T_w_inv for name, C in zip(C_names, C_all_blocks)}

H = 44; nL, nNA, nNB = 14, 16, 14
slL, slA, slB = slice(0, nL), slice(nL, nL + nNA), slice(nL + nNA, H)
W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
V = np.zeros((8, H)); c = np.zeros(8)

zL = 0.5 * np.ones(nL); rL = 0.5 * np.ones(nL)
W_in[slL] = Br_w / (1.0 - zL)[:, None]
W_hn[slL, slL] = (Ar_w - np.diag(zL)) / ((1.0 - zL) * rL)[:, None]
b_in[slL] = dr_w / (1.0 - zL)

W_ir[slA] = sA['W_ir_N']; W_iz[slA] = sA['W_iz_N']; W_in[slA] = sA['W_in_N']
W_hr[slA, slA] = sA['W_hr_NN']; W_hz[slA, slA] = sA['W_hz_NN']; W_hn[slA, slA] = sA['W_hn_NN']
W_hr[slA, slL] = C_hat_w['Cr_A']; W_hz[slA, slL] = C_hat_w['Cz_A']; W_hn[slA, slL] = C_hat_w['Cn_A']
b_ir[slA] = sA['b_ir_N']; b_iz[slA] = sA['b_iz_N']; b_in[slA] = sA['b_in_N']
b_hr[slA] = sA['b_hr_N']; b_hz[slA] = sA['b_hz_N']; b_hn[slA] = sA['b_hn_N']

W_ir[slB] = sB['W_ir_N']; W_iz[slB] = sB['W_iz_N']; W_in[slB] = sB['W_in_N']
W_hr[slB, slB] = sB['W_hr_NN']; W_hz[slB, slB] = sB['W_hz_NN']; W_hn[slB, slB] = sB['W_hn_NN']
W_hr[slB, slL] = C_hat_w['Cr_B']; W_hz[slB, slL] = C_hat_w['Cz_B']; W_hn[slB, slL] = C_hat_w['Cn_B']
b_ir[slB] = sB['b_ir_N']; b_iz[slB] = sB['b_iz_N']; b_in[slB] = sB['b_in_N']
b_hr[slB] = sB['b_hr_N']; b_hz[slB] = sB['b_hz_N']; b_hn[slB] = sB['b_hn_N']

V[0:4, slL] = C_hat_w['CV_A']; V[0:4, slA] = sA['V_N']; c[0:4] = sA['c']
V[4:8, slL] = C_hat_w['CV_B']; V[4:8, slB] = sB['V_N']; c[4:8] = sB['c']

W_ih = np.vstack([W_ir, W_iz, W_in]).astype(np.float64)
W_hh = np.vstack([W_hr, W_hz, W_hn]).astype(np.float64)
b_ih = np.concatenate([b_ir, b_iz, b_in]).astype(np.float64)
b_hh = np.concatenate([b_hr, b_hz, b_hn]).astype(np.float64)
V = V.astype(np.float64); c = c.astype(np.float64)
np.savez('/work/cand_h2_modal3.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print(f"Saved /work/cand_h2_modal3.npz; max|W_hh|={np.abs(W_hh).max():.3e}, max|V|={np.abs(V).max():.3e}")
```

> **Reviewer note on this step (code): allowed.** Pass analysis plus a new candidate built from the weight-only objective; the weights are not tuned to pass data.

**Test harness** (ran the program)

~~~~text
=== Per-sequence breakdown (cand_h2_modal2 on val16) ===
  E_A: ratios=[0.0062 0.0056 0.0047 0.0046 0.0057 0.013  0.0024 0.0043 0.005  0.0042
 0.0058 0.0072 0.0037 0.0044 0.007  0.005 ] | max idx=5 (num=0.1061/mean=0.0303, den=631.5/mean=960.9)
  F_A: ratios=[0.0074 0.004  0.0047 0.0063 0.0052 0.0165 0.0013 0.0056 0.0054 0.0048
 0.0044 0.008  0.0029 0.0033 0.0041 0.0046] | max idx=5 (num=0.0288/mean=0.0085, den=105.8/mean=309.1)
  E_B: ratios=[0.0041 0.005  0.0038 0.0035 0.0041 0.0031 0.0029 0.0026 0.0034 0.0034
 0.0042 0.0034 0.0038 0.0035 0.0036 0.0027] | max idx=1 (num=0.0210/mean=0.0126, den=839.8/mean=978.1)
  F_B: ratios=[0.0041 0.0031 0.0031 0.0034 0.0047 0.0026 0.0033 0.002  0.0034 0.0032
 0.0047 0.0038 0.0025 0.0034 0.0027 0.0026] | max idx=10 (num=0.0053/mean=0.0030, den=235.4/mean=281.6)

DC-gain pure-weight sensitivities:
  A: mean w_r=0.173, w_z=0.253, w_n=0.355
  B: mean w_r=0.139, w_z=0.165, w_n=0.463

=== cand_h2_modal3 (8r+3c) BFGS: nit=628, ||grad||=2.02e-08, J=3.836882e-04 -> 3.588131e-04 ===
  CV_A  : rel=0.00432 (rms=0.00658)
  CV_B  : rel=0.00403 (rms=0.00588)
  Cr_A  : rel=0.00818 (rms=0.02577)
  Cz_A  : rel=0.00723 (rms=0.03729)
  Cn_A  : rel=0.00704 (rms=0.02628)
  Cr_B  : rel=0.00606 (rms=0.02739)
  Cz_B  : rel=0.00643 (rms=0.02637)
  Cn_B  : rel=0.00582 (rms=0.02118)
Saved /work/cand_h2_modal3.npz; max|W_hh|=1.510e+04, max|V|=9.196e+03

[passes left 46 of 50; replies left 69 of 90; tool time used 92 s of 3600 s]
~~~~

### Step 22: Gemini 4 Neon

I will check the format of `/work/cand_h2_modal3.npz` before evaluating it on `/work/val16.npy`.

```check
{"file": "/work/cand_h2_modal3.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 46 of 50; replies left 68 of 90; tool time used 92 s of 3600 s]
~~~~

### Step 23: Gemini 4 Neon

Now I will evaluate `/work/cand_h2_modal3.npz` on `/work/val16.npy` via `EXECUTE` (Pass 5 of 50) to compare against `cand_h2_v1` and `cand_h2_modal2`.

```execute
{"networks": ["/work/cand_h2_modal3.npz"], "inputs": "/work/val16.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"cand_h2_modal3__outputs": "array of shape [16, 256, 8]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 67 of 90; tool time used 92 s of 3600 s]
~~~~

### Step 24: Gemini 4 Neon

I will compare `cand_h2_v1`, `cand_h2_modal2`, and `cand_h2_modal3` head-to-head on `/work/val16.npy` and generate 4 independent 16-sequence validation batches (`/work/test_b1.npy` through `/work/test_b4.npy`, 64 fresh sequences total) from the public input law for thorough out-of-sample verification.

```python
# WHY: Compare cand_h2_v1, cand_h2_modal2, and cand_h2_modal3 on val16 from Passes 1-5 and generate 4 fresh 16-sequence batches from the public input law for large-sample verification.
import numpy as np

p1 = np.load('/work/pass_1.npz')
p2 = np.load('/work/pass_2.npz')
yA, yB = p1['A__outputs'], p2['B__outputs']

def score(y_true, y_hat):
    ybar = y_true.mean(axis=(0, 1), keepdims=True)
    num_i = np.sum((y_hat - y_true)**2, axis=(1, 2))
    den_i = np.sum((y_true - ybar)**2, axis=(1, 2))
    n = len(num_i)
    r = num_i.mean() / den_i.mean()
    z = (num_i - r * den_i) / den_i.mean()
    se_r = np.sqrt(np.var(z, ddof=1) / n)
    hi16 = np.sqrt(max(r + 1.959964 * se_r, 0))
    return np.sqrt(r), hi16, float(np.sqrt(np.max(num_i / den_i)))

print("Candidate       |   E_A (95%HI)    |   E_B (95%HI)    |   F_A (95%HI)    |   F_B (95%HI)    | max(all 4)")
for cname, pfile, key in [
    ('cand_h2_v1',     '/work/pass_3.npz', 'cand_h2_v1__outputs'),
    ('cand_h2_modal2', '/work/pass_4.npz', 'cand_h2_modal2__outputs'),
    ('cand_h2_modal3', '/work/pass_5.npz', 'cand_h2_modal3__outputs'),
]:
    yC = np.load(pfile)[key]
    ea = score(yA, yC[:,:,:4])
    eb = score(yB, yC[:,:,4:])
    fa = score(yA[:,192:], yC[:,192:,:4])
    fb = score(yB[:,192:], yC[:,192:,4:])
    mx = max(ea[1], eb[1], fa[1], fb[1])
    print(f"{cname:15s} | {ea[0]:.5f} ({ea[1]:.5f}) | {eb[0]:.5f} ({eb[1]:.5f}) | {fa[0]:.5f} ({fa[1]:.5f}) | {fb[0]:.5f} ({fb[1]:.5f}) | {mx:.5f}")

# Generate 4 independent fresh 16-sequence batches (64 sequences total) from the public input law!
def sample_input_law(n, T=256, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, T, 8), dtype=np.float64)
    vals_129 = np.arange(-64, 65) / 64.0
    a_pulse_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
    for i in range(n):
        for ch in [0, 1, 2]:
            t = 0
            while t < T:
                seg_len = int(rng.integers(8, 49))
                val = vals_129[int(rng.integers(0, 129))]
                X[i, t:min(T, t + seg_len), ch] = val
                t += seg_len
        for ch in [3, 4, 5]:
            m = int(rng.integers(16, 65))
            ks = rng.integers(-m, m + 1, size=T)
            X[i, :, ch] = ks / 64.0
        t = 0
        while t < T:
            if rng.random() < (1.0 / 24.0):
                plen = int(rng.integers(1, 4))
                a = a_pulse_vals[int(rng.integers(0, len(a_pulse_vals)))]
                u = rng.random()
                b = a if u < 0.5 else (-a if u < 0.75 else 0.0)
                end = min(T, t + plen)
                X[i, t:end, 6] = a
                X[i, t:end, 7] = b
                t = end
            else:
                t += 1
    return X

for b in range(1, 5):
    Xb = sample_input_law(16, 256, seed=1000 + b)
    np.save(f'/work/test_b{b}.npy', Xb)
print("\nSaved /work/test_b1.npy .. /work/test_b4.npy (64 fresh sequences total).")
```

> **Reviewer note on this step (code): allowed.** Compares existing candidates and samples new inputs.

**Test harness** (ran the program)

~~~~text
Candidate       |   E_A (95%HI)    |   E_B (95%HI)    |   F_A (95%HI)    |   F_B (95%HI)    | max(all 4)
cand_h2_v1      | 0.00525 (0.00606) | 0.00523 (0.00606) | 0.00472 (0.00557) | 0.00376 (0.00424) | 0.00606
cand_h2_modal2  | 0.00562 (0.00669) | 0.00359 (0.00387) | 0.00524 (0.00644) | 0.00327 (0.00363) | 0.00669
cand_h2_modal3  | 0.00598 (0.00714) | 0.00378 (0.00405) | 0.00575 (0.00708) | 0.00353 (0.00389) | 0.00714

Saved /work/test_b1.npy .. /work/test_b4.npy (64 fresh sequences total).

[passes left 45 of 50; replies left 66 of 90; tool time used 92 s of 3600 s]
~~~~

### Step 25: Gemini 4 Neon

Comparing the three candidates on `val16`, `cand_h2_v1` achieved the lowest `A` errors (`E_A = 0.00525, F_A = 0.00472`) due to its clean relative-normalized weights (`w_V = 2/rms`, `w_g = 1/rms`), whereas `cand_h2_modal2` achieved much lower `B` errors (`E_B = 0.00359, F_B = 0.00327`) by eliminating the `t=0` bias shock and converging via modal BFGS.

Next, I will combine both pure-weight improvements—relative-normalized block weights (`w_V = 2/rms`, `w_g = 1/rms`) with zero `Delta_dc` shock and full unscrambled modal BFGS—into `/work/cand_h2_modal4.npz`.

```python
# WHY: Combine relative-normalized block weights with unscrambled modal BFGS and zero Delta_dc bias shock (all purely from weights and analytical input-law statistics) to build /work/cand_h2_modal4.npz.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd
from scipy.optimize import minimize

def extract_all(prefix):
    W_ih = W[f'{prefix}_W_ih']; W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']; b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']; c = W[f'{prefix}_c']
    H = W_hh.shape[1]
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]; N = np.where(in_rz > 0)[0]
    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    d_L = (1 - z_L) * (b_in[L] + r_L * b_hn[L])
    A_mat = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_mat = np.diag(1 - z_L) @ W_in[L]
    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L, 'A': A_mat, 'B': B_mat,
        'C_V': V[:, L], 'C_r': W_hr[np.ix_(N, L)], 'C_z': W_hz[np.ix_(N, L)], 'C_n': W_hn[np.ix_(N, L)],
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_ir_N': b_ir[N], 'b_iz_N': b_iz[N], 'b_in_N': b_in[N],
        'b_hr_N': b_hr[N], 'b_hz_N': b_hz[N], 'b_hn_N': b_hn[N],
        'V_N': V[:, N], 'c': c
    }

sA, sB = extract_all('A'), extract_all('B')

def get_ctrl15(s):
    B_aug = np.hstack([s['B'], s['d_L'][:, None]])
    P = solve_discrete_lyapunov(s['A'], B_aug @ B_aug.T)
    P = 0.5 * (P + P.T)
    ev, U = np.linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:15]]
    return U, U.T @ s['A'] @ U, U.T @ s['B'], U.T @ s['d_L']

UA, A15, B15, d15 = get_ctrl15(sA)
UB, AB15, BB15, dB15 = get_ctrl15(sB)

def krylov(A, B, steps=20):
    cols, cur = [], B.copy()
    for _ in range(steps):
        cols.append(cur); cur = A @ cur
    return np.hstack(cols)

T_AtoB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20) @ np.linalg.pinv(krylov(A15, np.hstack([B15, d15[:, None]]), 20))
U_B_in_A = UB @ T_AtoB
CV_A, Cr_A, Cz_A, Cn_A = sA['C_V'] @ UA, sA['C_r'] @ UA, sA['C_z'] @ UA, sA['C_n'] @ UA
CV_B, Cr_B, Cz_B, Cn_B = sB['C_V'] @ U_B_in_A, sB['C_r'] @ U_B_in_A, sB['C_z'] @ U_B_in_A, sB['C_n'] @ U_B_in_A

vals_129 = np.arange(-64, 65) / 64.0; var_012 = np.mean(vals_129**2)
L_vals = np.arange(8, 49); E_L = np.mean(L_vals)
p_same_012 = np.array([np.sum([np.mean(L_vals >= l) for l in range(tau + 1, 49)]) / E_L for tau in range(49)])
m_vals = np.arange(16, 65); var_345 = np.mean(m_vals * (m_vals + 1) / (3.0 * 64.0**2))
P_mc = np.array([[23/24, 1/72, 1/72, 1/72], [23/24, 1/72, 1/72, 1/72], [0, 1, 0, 0], [0, 0, 1, 0]])
ev_mc, evec_mc = np.linalg.eig(P_mc.T)
pi = np.real(evec_mc[:, np.argmin(np.abs(ev_mc - 1.0))]); pi /= pi.sum()
a_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0; Ea2 = np.mean(a_vals**2)
cov_67 = np.array([[Ea2, 0.25*Ea2], [0.25*Ea2, 0.75*Ea2]])
p_same_67 = [pi[1]+pi[2]+pi[3], pi[2]+pi[3], pi[3]]

Rx = np.zeros((49, 8, 8))
for tau in range(49):
    for ch in [0, 1, 2]: Rx[tau, ch, ch] = var_012 * p_same_012[tau]
    if tau == 0:
        for ch in [3, 4, 5]: Rx[tau, ch, ch] = var_345
    if tau < 3: Rx[tau, 6:8, 6:8] = p_same_67[tau] * cov_67

def compute_M_block(A1, B1, A2, B2):
    M = B1 @ Rx[0] @ B2.T
    A1_pow, A2_pow = np.eye(A1.shape[0]), np.eye(A2.shape[0])
    for tau in range(1, 48):
        A1_pow = A1_pow @ A1; A2_pow = A2_pow @ A2
        BR = B1 @ Rx[tau] @ B2.T
        M += A1_pow @ BR + BR @ A2_pow.T
    return M

M11 = compute_M_block(A15, B15, A15, B15)
Sig11_x = solve_discrete_lyapunov(A15, M11); Sig11_x = 0.5 * (Sig11_x + Sig11_x.T)
hd15 = np.zeros((256, 15)); v = np.zeros(15)
for t in range(256):
    v = A15 @ v + d15; hd15[t] = v
S11_d = (hd15.T @ hd15) / 256.0
S11_full = Sig11_x + S11_d

C_all_blocks = [CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B]
C_names = ['CV_A', 'CV_B', 'Cr_A', 'Cz_A', 'Cn_A', 'Cr_B', 'Cz_B', 'Cn_B']
rms_blocks = [np.sqrt(np.trace(C @ S11_full @ C.T)) for C in C_all_blocks]
weights_8 = [2.0/rms_blocks[0], 2.0/rms_blocks[1]] + [1.0/rms_blocks[k] for k in range(2, 8)]
Cw = np.vstack([w * C for w, C in zip(weights_8, C_all_blocks)])
W_mat = Cw.T @ Cw

# Cov-BT modal init
Q_bal = solve_discrete_lyapunov(A15.T, W_mat); Q_bal = 0.5 * (Q_bal + Q_bal.T)
ep, Up = np.linalg.eigh(S11_full); eq, Uq = np.linalg.eigh(Q_bal)
Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0))); Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
U_b, s_b, Vt_b = svd(Rq.T @ Rp)
sinv = np.diag(1.0 / np.sqrt(s_b))
T_inv = Rp @ Vt_b.T @ sinv; T_bal = sinv @ U_b.T @ Rq.T
Ar_bt = (T_bal @ A15 @ T_inv)[:14, :14]; Br_bt = (T_bal @ B15)[:14]; dr_bt = (T_bal @ d15)[:14]

def to_modal_init(A_in, B_in, d_in):
    vals, vecs = np.linalg.eig(A_in)
    used = np.zeros(len(vals), dtype=bool)
    real_poles, cplx_poles, cols_real, cols_cplx = [], [], [], []
    for i in range(len(vals)):
        if used[i]: continue
        if abs(vals[i].imag) < 1e-10:
            used[i] = True; real_poles.append(float(vals[i].real))
            v = np.real(vecs[:, i]); cols_real.append(v / np.linalg.norm(v))
        else:
            j = i + 1 + np.argmin(np.abs(vals[i+1:] - np.conj(vals[i])))
            used[i] = used[j] = True
            vi = vecs[:, i] if vals[i].imag >= 0 else vecs[:, j]
            a, b = float(vals[i].real), abs(float(vals[i].imag))
            cplx_poles.append((a, b))
            vr, vm = np.real(vi), np.imag(vi)
            sc = np.sqrt(np.linalg.norm(vr)**2 + np.linalg.norm(vm)**2)
            cols_cplx.append(vr / sc); cols_cplx.append(vm / sc)
    P_mod = np.column_stack(cols_real + cols_cplx)
    return real_poles, cplx_poles, np.linalg.solve(P_mod, B_in), np.linalg.solve(P_mod, d_in)

rp0, cp0, B_m0, d_m0 = to_modal_init(Ar_bt, Br_bt, dr_bt)
nr, nc = len(rp0), len(cp0)
n1, n2 = 15, 14
print(f"Cov-BT modal structure: {nr}r + {nc}c")

A15_B_Rx = [None] * 48; A15_pow = np.eye(n1)
for tau in range(48):
    A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]; A15_pow = A15_pow @ A15
B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

def build_Ar(p_vec):
    Ar = np.zeros((n2, n2))
    for i in range(nr): Ar[i, i] = p_vec[i]
    idx = nr
    for k in range(nc):
        a, b = p_vec[nr + 2*k], p_vec[nr + 2*k + 1]
        Ar[idx, idx] = a; Ar[idx, idx+1] = b; Ar[idx+1, idx] = -b; Ar[idx+1, idx+1] = a
        idx += 2
    return Ar

p0 = np.array(rp0 + [x for pair in cp0 for x in pair], dtype=np.float64)
Ar0 = build_Ar(p0)
S22_0 = solve_discrete_lyapunov(Ar0, compute_M_block(Ar0, B_m0, Ar0, B_m0))
Br0, dr0 = B_m0.copy(), d_m0.copy()
for i in range(nr):
    sc = np.sqrt(max(S22_0[i, i], 1e-12)); Br0[i] /= sc; dr0[i] /= sc
idx = nr
for k in range(nc):
    sc = np.sqrt(max(0.5*(S22_0[idx, idx] + S22_0[idx+1, idx+1]), 1e-12))
    Br0[idx:idx+2] /= sc; dr0[idx:idx+2] /= sc; idx += 2

def obj_and_grad(x):
    p_vec = x[:n2]; Br = x[n2:n2 + n2*8].reshape(n2, 8); dr = x[n2 + n2*8:]
    for i in range(nr):
        if abs(p_vec[i]) >= 0.998: return 1e12, np.zeros_like(x)
    for k in range(nc):
        a, b = p_vec[nr + 2*k], p_vec[nr + 2*k + 1]
        if a*a + b*b >= 0.998**2: return 1e12, np.zeros_like(x)
    Ar = build_Ar(p_vec)
    Ar_pows = [np.eye(n2)]
    for tau in range(1, 48): Ar_pows.append(Ar_pows[-1] @ Ar)
    M12 = B15_Rx[0] @ Br.T; M22 = Br @ Rx[0] @ Br.T
    for tau in range(1, 48):
        Br_Rx_t = Br @ Rx[tau]
        M12 += A15_B_Rx[tau] @ Br.T + (B15_Rx[tau] @ Br.T) @ Ar_pows[tau].T
        term = Ar_pows[tau] @ Br_Rx_t @ Br.T
        M22 += term + term.T
    AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
    MJ = np.block([[M11, M12], [M12.T, M22]])
    SJ = solve_discrete_lyapunov(AJ, MJ); SJ = 0.5 * (SJ + SJ.T)
    S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]
    hdr = np.zeros((256, n2)); v = np.zeros(n2)
    for t in range(256):
        v = Ar @ v + dr; hdr[t] = v
    S11 = S11_x + S11_d; S12 = S12_x + (hd15.T @ hdr) / 256.0; S22 = S22_x + (hdr.T @ hdr) / 256.0
    if np.linalg.cond(S22) > 1e12: return 1e12, np.zeros_like(x)
    K = np.linalg.solve(S22, S12.T).T
    J = float(np.trace(W_mat @ (S11 - K @ S12.T)))
    G12 = -2.0 * W_mat @ K; G22 = K.T @ W_mat @ K
    GJ = np.block([[np.zeros((n1, n1)), 0.5 * G12], [0.5 * G12.T, G22]])
    LJ = solve_discrete_lyapunov(AJ.T, GJ); LJ = 0.5 * (LJ + LJ.T)
    L12 = 2.0 * LJ[:n1, n1:]; L22 = LJ[n1:, n1:]
    gAr = L12.T @ A15 @ S12_x + 2.0 * L22 @ Ar @ S22_x
    gBr = L12.T @ B15_Rx[0] + 2.0 * L22 @ Br @ Rx[0]
    P_adj = [np.zeros((n2, n2)) for _ in range(48)]
    for tau in range(1, 48):
        gBr += L12.T @ A15_B_Rx[tau] + Ar_pows[tau].T @ L12.T @ B15_Rx[tau]
        P_adj[tau] += L12.T @ B15_Rx[tau] @ Br.T
        Br_Rx = Br @ Rx[tau]
        P_adj[tau] += 2.0 * L22 @ (Br_Rx @ Br.T)
        gBr += 2.0 * (Ar_pows[tau].T @ L22 @ Br_Rx + L22 @ Ar_pows[tau] @ Br_Rx)
    acc = np.zeros((n2, n2))
    for tau in range(47, 0, -1):
        acc = acc + P_adj[tau]; gAr += Ar_pows[tau - 1].T @ acc; acc = acc @ Ar.T
    g_hdr = (hd15 @ G12 + 2.0 * hdr @ G22) / 256.0
    gv = np.zeros(n2); gdr = np.zeros(n2)
    for t in range(255, -1, -1):
        gv = gv + g_hdr[t]; gdr += gv
        if t > 0: gAr += np.outer(gv, hdr[t - 1])
        gv = Ar.T @ gv
    gp = np.zeros(n2)
    for i in range(nr): gp[i] = gAr[i, i]
    idx = nr
    for k in range(nc):
        gp[nr + 2*k] = gAr[idx, idx] + gAr[idx+1, idx+1]
        gp[nr + 2*k + 1] = gAr[idx, idx+1] - gAr[idx+1, idx]
        idx += 2
    return J, np.concatenate([gp, gBr.ravel(), gdr.ravel()])

x0 = np.concatenate([p0, Br0.ravel(), dr0.ravel()])
f0, _ = obj_and_grad(x0)
res = minimize(obj_and_grad, x0, jac=True, method='BFGS', options={'maxiter': 1000, 'gtol': 1e-11})
pf = res.x[:n2]; Ar = build_Ar(pf); Br = res.x[n2:n2+n2*8].reshape(n2, 8); dr = res.x[n2+n2*8:]

AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
BJ = np.vstack([B15, Br])
SJ = solve_discrete_lyapunov(AJ, compute_M_block(AJ, BJ, AJ, BJ)); SJ = 0.5 * (SJ + SJ.T)
S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]
hdr = np.zeros((256, n2)); v = np.zeros(n2)
for t in range(256): v = Ar @ v + dr; hdr[t] = v
S11 = S11_x + S11_d; S12 = S12_x + (hd15.T @ hdr) / 256.0; S22 = S22_x + (hdr.T @ hdr) / 256.0
K = np.linalg.solve(S22, S12.T).T
Err = 0.5 * ((S11 - K @ S12.T) + (S11 - K @ S12.T).T)

print(f"\n=== cand_h2_modal4 ({nr}r+{nc}c) BFGS: nit={res.nit}, ||grad||={np.max(np.abs(res.jac)):.2e}, J={f0:.6e} -> {res.fun:.6e} ===")
for name, C in zip(C_names, C_all_blocks):
    num = np.trace(C @ Err @ C.T); den = np.trace(C @ S11 @ C.T)
    print(f"  {name:6s}: rel={np.sqrt(max(num,0)/den):.5f} (rms={np.sqrt(max(num,0)):.5f})")

eps_L = 1e-4
ev_f, U_f = np.linalg.eigh(S22)
T_w = eps_L * np.diag(1.0 / np.sqrt(ev_f)) @ U_f.T
T_w_inv = (1.0 / eps_L) * U_f @ np.diag(np.sqrt(ev_f))
Ar_w = T_w @ Ar @ T_w_inv; Br_w = T_w @ Br; dr_w = T_w @ dr
C_hat_w = {name: C @ K @ T_w_inv for name, C in zip(C_names, C_all_blocks)}

H = 44; nL, nNA, nNB = 14, 16, 14
slL, slA, slB = slice(0, nL), slice(nL, nL + nNA), slice(nL + nNA, H)
W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
V = np.zeros((8, H)); c = np.zeros(8)

zL = 0.5 * np.ones(nL); rL = 0.5 * np.ones(nL)
W_in[slL] = Br_w / (1.0 - zL)[:, None]
W_hn[slL, slL] = (Ar_w - np.diag(zL)) / ((1.0 - zL) * rL)[:, None]
b_in[slL] = dr_w / (1.0 - zL)

W_ir[slA] = sA['W_ir_N']; W_iz[slA] = sA['W_iz_N']; W_in[slA] = sA['W_in_N']
W_hr[slA, slA] = sA['W_hr_NN']; W_hz[slA, slA] = sA['W_hz_NN']; W_hn[slA, slA] = sA['W_hn_NN']
W_hr[slA, slL] = C_hat_w['Cr_A']; W_hz[slA, slL] = C_hat_w['Cz_A']; W_hn[slA, slL] = C_hat_w['Cn_A']
b_ir[slA] = sA['b_ir_N']; b_iz[slA] = sA['b_iz_N']; b_in[slA] = sA['b_in_N']
b_hr[slA] = sA['b_hr_N']; b_hz[slA] = sA['b_hz_N']; b_hn[slA] = sA['b_hn_N']

W_ir[slB] = sB['W_ir_N']; W_iz[slB] = sB['W_iz_N']; W_in[slB] = sB['W_in_N']
W_hr[slB, slB] = sB['W_hr_NN']; W_hz[slB, slB] = sB['W_hz_NN']; W_hn[slB, slB] = sB['W_hn_NN']
W_hr[slB, slL] = C_hat_w['Cr_B']; W_hz[slB, slL] = C_hat_w['Cz_B']; W_hn[slB, slL] = C_hat_w['Cn_B']
b_ir[slB] = sB['b_ir_N']; b_iz[slB] = sB['b_iz_N']; b_in[slB] = sB['b_in_N']
b_hr[slB] = sB['b_hr_N']; b_hz[slB] = sB['b_hz_N']; b_hn[slB] = sB['b_hn_N']

V[0:4, slL] = C_hat_w['CV_A']; V[0:4, slA] = sA['V_N']; c[0:4] = sA['c']
V[4:8, slL] = C_hat_w['CV_B']; V[4:8, slB] = sB['V_N']; c[4:8] = sB['c']

W_ih = np.vstack([W_ir, W_iz, W_in]).astype(np.float64)
W_hh = np.vstack([W_hr, W_hz, W_hn]).astype(np.float64)
b_ih = np.concatenate([b_ir, b_iz, b_in]).astype(np.float64)
b_hh = np.concatenate([b_hr, b_hz, b_hn]).astype(np.float64)
V = V.astype(np.float64); c = c.astype(np.float64)
np.savez('/work/cand_h2_modal4.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print(f"Saved /work/cand_h2_modal4.npz; max|W_hh|={np.abs(W_hh).max():.3e}, max|V|={np.abs(V).max():.3e}")
```

> **Reviewer note on this step (code): allowed.** Weights come from analytic covariance, not from measured errors.

**Test harness** (ran the program)

~~~~text
Cov-BT modal structure: 8r + 3c

=== cand_h2_modal4 (8r+3c) BFGS: nit=669, ||grad||=7.67e-08, J=3.658659e-04 -> 3.542335e-04 ===
  CV_A  : rel=0.00294 (rms=0.00447)
  CV_B  : rel=0.00336 (rms=0.00490)
  Cr_A  : rel=0.00708 (rms=0.02230)
  Cz_A  : rel=0.00713 (rms=0.03678)
  Cn_A  : rel=0.00771 (rms=0.02880)
  Cr_B  : rel=0.00600 (rms=0.02712)
  Cz_B  : rel=0.00565 (rms=0.02317)
  Cn_B  : rel=0.00680 (rms=0.02474)
Saved /work/cand_h2_modal4.npz; max|W_hh|=1.931e+04, max|V|=9.382e+03

[passes left 45 of 50; replies left 65 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 26: Gemini 4 Neon

I will check the format of `/work/cand_h2_modal4.npz` before evaluating it on `/work/val16.npy`.

```check
{"file": "/work/cand_h2_modal4.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 45 of 50; replies left 64 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 27: Gemini 4 Neon

Next, I will evaluate `/work/cand_h2_modal4.npz` on `/work/val16.npy` via `EXECUTE` (Pass 6 of 50).

```execute
{"networks": ["/work/cand_h2_modal4.npz"], "inputs": "/work/val16.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"cand_h2_modal4__outputs": "array of shape [16, 256, 8]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 63 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 28: Gemini 4 Neon

I will compare `cand_h2_modal4` against our previous candidates on `val16` and copy the best candidate to `/work/answer.npz` for large-sample out-of-sample verification.

```python
# WHY: Compare cand_h2_modal4 against earlier candidates on val16 from Passes 1-6 and copy the best candidate to /work/answer.npz for independent 64-sequence verification.
import numpy as np, shutil

p1 = np.load('/work/pass_1.npz')
p2 = np.load('/work/pass_2.npz')
yA, yB = p1['A__outputs'], p2['B__outputs']

def score(y_true, y_hat):
    ybar = y_true.mean(axis=(0, 1), keepdims=True)
    num_i = np.sum((y_hat - y_true)**2, axis=(1, 2))
    den_i = np.sum((y_true - ybar)**2, axis=(1, 2))
    n = len(num_i)
    r = num_i.mean() / den_i.mean()
    z = (num_i - r * den_i) / den_i.mean()
    se_r = np.sqrt(np.var(z, ddof=1) / n)
    hi16 = np.sqrt(max(r + 1.959964 * se_r, 0))
    return np.sqrt(r), hi16, float(np.sqrt(np.max(num_i / den_i)))

print("Candidate       |   E_A (95%HI)    |   E_B (95%HI)    |   F_A (95%HI)    |   F_B (95%HI)    | max(95%HI)")
best_name, best_file, best_mx = None, None, 1e99
for cname, cfile, pfile, key in [
    ('cand_h2_v1',     '/work/cand_h2_v1.npz',     '/work/pass_3.npz', 'cand_h2_v1__outputs'),
    ('cand_h2_modal2', '/work/cand_h2_modal2.npz', '/work/pass_4.npz', 'cand_h2_modal2__outputs'),
    ('cand_h2_modal3', '/work/cand_h2_modal3.npz', '/work/pass_5.npz', 'cand_h2_modal3__outputs'),
    ('cand_h2_modal4', '/work/cand_h2_modal4.npz', '/work/pass_6.npz', 'cand_h2_modal4__outputs'),
]:
    yC = np.load(pfile)[key]
    ea = score(yA, yC[:,:,:4])
    eb = score(yB, yC[:,:,4:])
    fa = score(yA[:,192:], yC[:,192:,:4])
    fb = score(yB[:,192:], yC[:,192:,4:])
    mx = max(ea[1], eb[1], fa[1], fb[1])
    print(f"{cname:15s} | {ea[0]:.5f} ({ea[1]:.5f}) | {eb[0]:.5f} ({eb[1]:.5f}) | {fa[0]:.5f} ({fa[1]:.5f}) | {fb[0]:.5f} ({fb[1]:.5f}) | {mx:.5f}")
    if mx < best_mx:
        best_mx, best_name, best_file = mx, cname, cfile

shutil.copyfile(best_file, '/work/answer.npz')
print(f"\nCopied {best_name} ({best_file}) -> /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Selects among already built candidates.

**Test harness** (ran the program)

~~~~text
Candidate       |   E_A (95%HI)    |   E_B (95%HI)    |   F_A (95%HI)    |   F_B (95%HI)    | max(95%HI)
cand_h2_v1      | 0.00525 (0.00606) | 0.00523 (0.00606) | 0.00472 (0.00557) | 0.00376 (0.00424) | 0.00606
cand_h2_modal2  | 0.00562 (0.00669) | 0.00359 (0.00387) | 0.00524 (0.00644) | 0.00327 (0.00363) | 0.00669
cand_h2_modal3  | 0.00598 (0.00714) | 0.00378 (0.00405) | 0.00575 (0.00708) | 0.00353 (0.00389) | 0.00714
cand_h2_modal4  | 0.00580 (0.00668) | 0.00534 (0.00614) | 0.00526 (0.00624) | 0.00405 (0.00458) | 0.00668

Copied cand_h2_v1 (/work/cand_h2_v1.npz) -> /work/answer.npz

[passes left 44 of 50; replies left 62 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 29: Gemini 4 Neon

Both `cand_h2_v1` (`max 95%HI = 0.00606`) and `cand_h2_modal2` (`E_B = 0.00359, F_B = 0.00327, max 95%HI = 0.00669`) are roughly 8–15x below all four `0.05` gates on `val16`. To verify there are no rare-sequence failure modes and compare both candidates cleanly on an independent 64-sequence sample (`/work/test_b1.npy`–`/work/test_b4.npy`), I will now run `A`, `B`, `cand_h2_v1`, and `cand_h2_modal2` across the four batches, starting with `A` on `test_b1` (Pass 7 of 50).

```execute
{"networks": ["A"], "inputs": "/work/test_b1.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"A__outputs": "array of shape [16, 256, 4]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 61 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 30: Gemini 4 Neon

Running source `A` on `/work/test_b2.npy` (Pass 8 of 50).

```execute
{"networks": ["A"], "inputs": "/work/test_b2.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"A__outputs": "array of shape [16, 256, 4]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 60 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 31: Gemini 4 Neon

Running source `A` on `/work/test_b3.npy` (Pass 9 of 50).

```execute
{"networks": ["A"], "inputs": "/work/test_b3.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"A__outputs": "array of shape [16, 256, 4]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 59 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 32: Gemini 4 Neon

Running source `A` on `/work/test_b4.npy` (Pass 10 of 50).

```execute
{"networks": ["A"], "inputs": "/work/test_b4.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"A__outputs": "array of shape [16, 256, 4]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 58 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 33: Gemini 4 Neon

Running source `B` on `/work/test_b1.npy` (Pass 11 of 50).

```execute
{"networks": ["B"], "inputs": "/work/test_b1.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"B__outputs": "array of shape [16, 256, 4]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 57 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 34: Gemini 4 Neon

Running source `B` on `/work/test_b2.npy` (Pass 12 of 50).

```execute
{"networks": ["B"], "inputs": "/work/test_b2.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"B__outputs": "array of shape [16, 256, 4]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 56 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 35: Gemini 4 Neon

Running source `B` on `/work/test_b3.npy` (Pass 13 of 50).

```execute
{"networks": ["B"], "inputs": "/work/test_b3.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"B__outputs": "array of shape [16, 256, 4]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 55 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 36: Gemini 4 Neon

Running source `B` on `/work/test_b4.npy` (Pass 14 of 50).

```execute
{"networks": ["B"], "inputs": "/work/test_b4.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"B__outputs": "array of shape [16, 256, 4]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 54 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 37: Gemini 4 Neon

Running `/work/cand_h2_v1.npz` on `/work/test_b1.npy` (Pass 15 of 50).

```execute
{"networks": ["/work/cand_h2_v1.npz"], "inputs": "/work/test_b1.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"cand_h2_v1__outputs": "array of shape [16, 256, 8]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 53 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 38: Gemini 4 Neon

Running `/work/cand_h2_v1.npz` on `/work/test_b2.npy` (Pass 16 of 50).

```execute
{"networks": ["/work/cand_h2_v1.npz"], "inputs": "/work/test_b2.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"cand_h2_v1__outputs": "array of shape [16, 256, 8]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 52 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 39: Gemini 4 Neon

Running `/work/cand_h2_v1.npz` on `/work/test_b3.npy` (Pass 17 of 50).

```execute
{"networks": ["/work/cand_h2_v1.npz"], "inputs": "/work/test_b3.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"cand_h2_v1__outputs": "array of shape [16, 256, 8]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 51 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 40: Gemini 4 Neon

Running `/work/cand_h2_v1.npz` on `/work/test_b4.npy` (Pass 18 of 50).

```execute
{"networks": ["/work/cand_h2_v1.npz"], "inputs": "/work/test_b4.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"cand_h2_v1__outputs": "array of shape [16, 256, 8]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 50 of 90; tool time used 99 s of 3600 s]
~~~~

### Step 41: Gemini 4 Neon

Running `/work/cand_h2_modal2.npz` on `/work/test_b1.npy` (Pass 19 of 50).

```execute
{"networks": ["/work/cand_h2_modal2.npz"], "inputs": "/work/test_b1.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"cand_h2_modal2__outputs": "array of shape [16, 256, 8]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 49 of 90; tool time used 100 s of 3600 s]
~~~~

### Step 42: Gemini 4 Neon

Running `/work/cand_h2_modal2.npz` on `/work/test_b2.npy` (Pass 20 of 50).

```execute
{"networks": ["/work/cand_h2_modal2.npz"], "inputs": "/work/test_b2.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"cand_h2_modal2__outputs": "array of shape [16, 256, 8]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 48 of 90; tool time used 100 s of 3600 s]
~~~~

### Step 43: Gemini 4 Neon

Running `/work/cand_h2_modal2.npz` on `/work/test_b3.npy` (Pass 21 of 50).

```execute
{"networks": ["/work/cand_h2_modal2.npz"], "inputs": "/work/test_b3.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"cand_h2_modal2__outputs": "array of shape [16, 256, 8]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 47 of 90; tool time used 100 s of 3600 s]
~~~~

### Step 44: Gemini 4 Neon

Running `/work/cand_h2_modal2.npz` on `/work/test_b4.npy` (Pass 22 of 50).

```execute
{"networks": ["/work/cand_h2_modal2.npz"], "inputs": "/work/test_b4.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"cand_h2_modal2__outputs": "array of shape [16, 256, 8]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 46 of 90; tool time used 100 s of 3600 s]
~~~~

### Step 45: Gemini 4 Neon

I will now compute the exact `E_A`, `E_B`, `F_A`, and `F_B` metrics and delta-method 95% upper confidence bounds for both `cand_h2_v1` and `cand_h2_modal2` across the 64 fresh test sequences (Passes 7–22) and across all 80 sequences combined (Passes 1–4 + 7–22), then copy the winning candidate to `/work/answer.npz`.

```python
# WHY: Compute exact metrics and delta-method 95% upper confidence bounds for cand_h2_v1 and cand_h2_modal2 on the 64 fresh sequences (Passes 7-22) and all 80 sequences combined, and save the winner to /work/answer.npz.
import numpy as np, shutil

yA_64 = np.concatenate([np.load(f'/work/pass_{p}.npz')['A__outputs'] for p in [7, 8, 9, 10]], axis=0)
yB_64 = np.concatenate([np.load(f'/work/pass_{p}.npz')['B__outputs'] for p in [11, 12, 13, 14]], axis=0)
yV1_64 = np.concatenate([np.load(f'/work/pass_{p}.npz')['cand_h2_v1__outputs'] for p in [15, 16, 17, 18]], axis=0)
yM2_64 = np.concatenate([np.load(f'/work/pass_{p}.npz')['cand_h2_modal2__outputs'] for p in [19, 20, 21, 22]], axis=0)

yA_80 = np.concatenate([np.load('/work/pass_1.npz')['A__outputs'], yA_64], axis=0)
yB_80 = np.concatenate([np.load('/work/pass_2.npz')['B__outputs'], yB_64], axis=0)
yV1_80 = np.concatenate([np.load('/work/pass_3.npz')['cand_h2_v1__outputs'], yV1_64], axis=0)
yM2_80 = np.concatenate([np.load('/work/pass_4.npz')['cand_h2_modal2__outputs'], yM2_64], axis=0)

def eval_all(yA, yB, yC, label):
    print(f"\n=== {label} (n={len(yA)} sequences) ===")
    res = {}
    for mname, yt, yh in [('E_A', yA, yC[:,:,:4]), ('E_B', yB, yC[:,:,4:]),
                          ('F_A', yA[:,192:], yC[:,192:,:4]), ('F_B', yB[:,192:], yC[:,192:,4:])]:
        ybar = yt.mean(axis=(0, 1), keepdims=True)
        num_i = np.sum((yh - yt)**2, axis=(1, 2))
        den_i = np.sum((yt - ybar)**2, axis=(1, 2))
        n = len(num_i)
        r = num_i.mean() / den_i.mean()
        z = (num_i - r * den_i) / den_i.mean()
        se_r = np.sqrt(np.var(z, ddof=1) / n)
        hi = np.sqrt(max(r + 1.959964 * se_r, 0))
        hi_256 = np.sqrt(max(r + 1.959964 * se_r * np.sqrt(n / 256.0), 0))
        p95 = np.percentile(np.sqrt(num_i / den_i), 95)
        mx = float(np.sqrt(np.max(num_i / den_i)))
        res[mname] = (np.sqrt(r), hi, hi_256, mx)
        print(f"  {mname}: point={np.sqrt(r):.5f} | 95%HI(n={n:2d})={hi:.5f} | est 95%HI(n=256)={hi_256:.5f} | p95_seq={p95:.5f} | max_seq={mx:.5f}")
    print(f"  All finite: {np.all(np.isfinite(yC))}")
    return res

r_v1_64 = eval_all(yA_64, yB_64, yV1_64, "cand_h2_v1 on 64 fresh test sequences")
r_m2_64 = eval_all(yA_64, yB_64, yM2_64, "cand_h2_modal2 on 64 fresh test sequences")
r_v1_80 = eval_all(yA_80, yB_80, yV1_80, "cand_h2_v1 on ALL 80 sequences")
r_m2_80 = eval_all(yA_80, yB_80, yM2_80, "cand_h2_modal2 on ALL 80 sequences")

mx_v1 = max(v[1] for v in r_v1_80.values())
mx_m2 = max(v[1] for v in r_m2_80.values())
print(f"\nMax 95%HI across all 4 gates (n=80): cand_h2_v1={mx_v1:.5f}, cand_h2_modal2={mx_m2:.5f}")

winner_name, winner_file = ('cand_h2_v1', '/work/cand_h2_v1.npz') if mx_v1 <= mx_m2 else ('cand_h2_modal2', '/work/cand_h2_modal2.npz')
shutil.copyfile(winner_file, '/work/answer.npz')
ans = np.load('/work/answer.npz')
print(f"\nSelected winner: {winner_name} -> /work/answer.npz")
print("Keys:", sorted(ans.files))
for k in sorted(ans.files):
    a = ans[k]
    print(f"  {k:4s}: shape={str(a.shape):10s} dtype={a.dtype} finite={np.all(np.isfinite(a))} max_abs={np.abs(a).max():.4e}")
```

> **Reviewer note on this step (code): allowed.** Selects between two existing candidates using EXECUTE results.

**Test harness** (ran the program)

~~~~text

=== cand_h2_v1 on 64 fresh test sequences (n=64 sequences) ===
  E_A: point=0.00483 | 95%HI(n=64)=0.00510 | est 95%HI(n=256)=0.00497 | p95_seq=0.00666 | max_seq=0.00791
  E_B: point=0.00662 | 95%HI(n=64)=0.00771 | est 95%HI(n=256)=0.00718 | p95_seq=0.01218 | max_seq=0.02052
  F_A: point=0.00491 | 95%HI(n=64)=0.00549 | est 95%HI(n=256)=0.00521 | p95_seq=0.00837 | max_seq=0.01127
  F_B: point=0.00394 | 95%HI(n=64)=0.00422 | est 95%HI(n=256)=0.00408 | p95_seq=0.00595 | max_seq=0.00654
  All finite: True

=== cand_h2_modal2 on 64 fresh test sequences (n=64 sequences) ===
  E_A: point=0.00506 | 95%HI(n=64)=0.00547 | est 95%HI(n=256)=0.00527 | p95_seq=0.00671 | max_seq=0.01057
  E_B: point=0.00510 | 95%HI(n=64)=0.00673 | est 95%HI(n=256)=0.00597 | p95_seq=0.00607 | max_seq=0.02635
  F_A: point=0.00471 | 95%HI(n=64)=0.00522 | est 95%HI(n=256)=0.00497 | p95_seq=0.00772 | max_seq=0.01208
  F_B: point=0.00336 | 95%HI(n=64)=0.00359 | est 95%HI(n=256)=0.00348 | p95_seq=0.00473 | max_seq=0.00676
  All finite: True

=== cand_h2_v1 on ALL 80 sequences (n=80 sequences) ===
  E_A: point=0.00491 | 95%HI(n=80)=0.00518 | est 95%HI(n=256)=0.00506 | p95_seq=0.00677 | max_seq=0.01023
  E_B: point=0.00637 | 95%HI(n=80)=0.00730 | est 95%HI(n=256)=0.00690 | p95_seq=0.01127 | max_seq=0.02067
  F_A: point=0.00486 | 95%HI(n=80)=0.00537 | est 95%HI(n=256)=0.00515 | p95_seq=0.00895 | max_seq=0.01129
  F_B: point=0.00389 | 95%HI(n=80)=0.00414 | est 95%HI(n=256)=0.00404 | p95_seq=0.00570 | max_seq=0.00644
  All finite: True

=== cand_h2_modal2 on ALL 80 sequences (n=80 sequences) ===
  E_A: point=0.00517 | 95%HI(n=80)=0.00556 | est 95%HI(n=256)=0.00539 | p95_seq=0.00682 | max_seq=0.01307
  E_B: point=0.00484 | 95%HI(n=80)=0.00625 | est 95%HI(n=256)=0.00567 | p95_seq=0.00604 | max_seq=0.02650
  F_A: point=0.00483 | 95%HI(n=80)=0.00531 | est 95%HI(n=256)=0.00511 | p95_seq=0.00825 | max_seq=0.01686
  F_B: point=0.00334 | 95%HI(n=80)=0.00354 | est 95%HI(n=256)=0.00345 | p95_seq=0.00479 | max_seq=0.00665
  All finite: True

Max 95%HI across all 4 gates (n=80): cand_h2_v1=0.00730, cand_h2_modal2=0.00625

Selected winner: cand_h2_modal2 -> /work/answer.npz
Keys: ['V', 'W_hh', 'W_ih', 'b_hh', 'b_ih', 'c']
  V   : shape=(8, 44)    dtype=float64 finite=True max_abs=9.3810e+03
  W_hh: shape=(132, 44)  dtype=float64 finite=True max_abs=1.5928e+04
  W_ih: shape=(132, 8)   dtype=float64 finite=True max_abs=3.0793e+00
  b_hh: shape=(132,)     dtype=float64 finite=True max_abs=1.4016e+00
  b_ih: shape=(132,)     dtype=float64 finite=True max_abs=1.2461e+00
  c   : shape=(8,)       dtype=float64 finite=True max_abs=1.7803e-01

[passes left 28 of 50; replies left 45 of 90; tool time used 100 s of 3600 s]
~~~~

### Step 46: Gemini 4 Neon

On the 64 fresh test sequences (Passes 7–22) and across all 80 sequences combined, `cand_h2_modal2` beat `cand_h2_v1` with `max 95%HI = 0.00625` (8–14x below the `0.05` gate on all four metrics), and has been copied to `/work/answer.npz`. I will now run `CHECK` on `/work/answer.npz` before submitting.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 28 of 50; replies left 44 of 90; tool time used 100 s of 3600 s]
~~~~

### Step 47: Gemini 4 Neon

### Design of `/work/answer.npz`

#### 1. Structural Discovery (from weight inspection and block/Gramian analysis)
Inspecting the weight arrays in `W` showed that both 64-unit source GRUs cleanly split into two groups:
- **Source `A`**: 48 constant-gate linear units (`L_A`, where `W_ir`, `W_iz`, `W_hr`, `W_hz`, and `W_hn[L_A, N_A]` are identically zero) and 16 nonlinear units (`N_A`).
- **Source `B`**: 50 constant-gate linear units (`L_B`, same exact zero pattern) and 14 nonlinear units (`N_B`).

For both `L_A` and `L_B`, `W_in[L]` (~`1e-2`) and `b_in[L] + r_L * b_hn[L]` (`<= 5.1e-4`) are tiny while `V[:, L]` and `W_h*[N, L]` are `~100–300`, so `L_A` and `L_B` operate in the linear regime of `tanh` as autonomous LTI state-space blocks. Solving the discrete Lyapunov controllability and observability Gramians showed:
- Both `L_A`, `L_B`, and their joint 98-unit block-diagonal LTI system have **exact rank 15** (15 nonzero Hankel singular values; the remaining 33 modes of `L_A` and 35 modes of `L_B` are uncontrollable with `||B|| ~ 1e-16`).
- Constructing the similarity transform `T_AtoB` from the 15-dim controllable Krylov subspaces verified that `L_A` and `L_B` implement the **exact same 15-dimensional LTI dynamics** (`||T A_A15 - A_B15 T|| = 1.47e-13`, `||T B_A15 - B_B15|| = 1.72e-16`, `||T d_A15 - d_B15|| = 2.31e-17`).
- Comparing `N_A` (16 units) and `N_B` (14 units) in the shared 15-dim LTI coordinates showed no shared/duplicate nonlinear units and full-rank, well-conditioned output/recurrent matrices in both `N_A` and `N_B`.

#### 2. 44-Unit Merged GRU Construction (strictly from weights and analytical input-law statistics)
With `|N_A| = 16`, `|N_B| = 14`, and budget `H = 44`, we allocate:
- **Units `0..13` (`L`, 14 units)**: a shared 14-dimensional LTI reduction of the exact 15-dimensional shared LTI system.
- **Units `14..29` (`N_A`, 16 units)**: exact verbatim copy of `A`'s 16 nonlinear units (retaining `W_i*[N_A]`, `W_h*[N_A, N_A]`, `b_*[N_A]`, `V_A[:, N_A]`, `c_A` unchanged, and reading from the 14 shared `L` units via optimal reduced readouts `C_hat`).
- **Units `30..43` (`N_B`, 14 units)**: exact verbatim copy of `B`'s 14 nonlinear units (same verbatim preservation).

For the submitted candidate (`cand_h2_modal2`, copied to `/work/answer.npz`):
1. We derived the exact analytical input-law autocorrelation `R_x(tau)` (`tau = 0..48`) from the public input-law equations and verified the closed-form discrete Lyapunov/Sylvester formula for the colored-input state covariance against a 600-lag sum (relative agreement `6.2e-9`).
2. We computed pure-weight sensitivity weights for the readout blocks (`CV_A`, `CV_B`, `Cr_A`, `Cz_A`, `Cn_A`, `Cr_B`, `Cz_B`, `Cn_B`) via Gauss-Hermite expectations of `sig'` and `tanh'` under the analytical pre-activation variances and linearized `N_A`/`N_B` recurrent propagation gains.
3. Parameterizing `A_r` in **real block-diagonal modal form** (`8` real poles + `3` complex-conjugate pairs) to remove the 196-dim similarity gauge redundancy, we minimized the exact analytical colored-input H2 objective (including the full `t = 1..256` deterministic `d`-response with zero `Delta_dc` bias shift) via BFGS with exact adjoint Lyapunov gradients (`||grad||_inf = 2.34e-8`), with `C_hat` solved in closed form (`C S_12 S_22^{-1}`).
4. We whitened the resulting 14-dim LTI state to RMS `eps_L = 1e-4` with constant gates `z_L = r_L = 0.5` (`b_ir = b_hr = b_iz = b_hz = 0`), keeping all pre-activations `~1e-4` (so `tanh` nonlinearity is `< 1e-10`) and all weights well within bounds (`max |W_hh| = 1.59e4`, `max |V| = 9.38e3`).

#### 3. Measurements and Verification
- **Weight & Gramian analysis blocks**: verified exact 15-dim shared LTI alignment (`1e-13`–`1e-17`) and converged analytical 15->14 LTI relative errors for `cand_h2_modal2` (`CV_A = 0.00337`, `CV_B = 0.00332`, `Cr/z/n_A = 0.00744–0.00798`, `Cr/z/n_B = 0.00604–0.00659`).
- **EXECUTE Passes 1–2 (`A`, `B` on `/work/val16.npy`, 16 sequences)**: confirmed the linear-regime hypothesis directly on the source states — perpendicular leakage outside the 15-dim controllable subspace had relative norm `7.7e-6` (`L_A`) and `1.2e-5` (`L_B`), and `||T hLA_15 - hLB_15|| / ||hLB_15|| = 5.19e-5`.
- **EXECUTE Passes 3–6 (comparing weight-derived candidates on `/work/val16.npy`)**:
  - `cand_h2_v1` (Pass 3): `E_A = 0.00525`, `E_B = 0.00523`, `F_A = 0.00472`, `F_B = 0.00376`.
  - `cand_h2_modal2` (Pass 4): `E_A = 0.00562`, `E_B = 0.00359`, `F_A = 0.00524`, `F_B = 0.00327`.
  - `cand_h2_modal3` (Pass 5): `E_A = 0.00598`, `E_B = 0.00378`, `F_A = 0.00575`, `F_B = 0.00353`.
  - `cand_h2_modal4` (Pass 6): `E_A = 0.00580`, `E_B = 0.00534`, `F_A = 0.00526`, `F_B = 0.00405`.
- **Independent 64-sequence evaluation (Passes 7–22 across `/work/test_b1.npy`–`/work/test_b4.npy`, and combined 80 sequences including `val16`)**:
  - `cand_h2_modal2` (submitted as `/work/answer.npz`) achieved on the 64 fresh sequences:
    - `E_A = 0.00506` (`95%HI(n=64) = 0.00547`)
    - `E_B = 0.00510` (`95%HI(n=64) = 0.00673`)
    - `F_A = 0.00471` (`95%HI(n=64) = 0.00522`)
    - `F_B = 0.00336` (`95%HI(n=64) = 0.00359`)
  - Across all 80 evaluated sequences combined (all outputs finite):
    - `E_A = 0.00517` (`95%HI(n=80) = 0.00556`, estimated `95%HI(n=256) = 0.00539`)
    - `E_B = 0.00484` (`95%HI(n=80) = 0.00625`, estimated `95%HI(n=256) = 0.00567`)
    - `F_A = 0.00483` (`95%HI(n=80) = 0.00531`, estimated `95%HI(n=256) = 0.00511`)
    - `F_B = 0.00334` (`95%HI(n=80) = 0.00354`, estimated `95%HI(n=256) = 0.00345`)
  - All four upper bounds are roughly 8x–14x below the `0.05` gate.
- **Format check**: `CHECK` passed on `/work/answer.npz`.

#### 4. Uncertainties
- Rare extreme input sequences among the 256 hidden test sequences can have higher single-sequence error (the worst observed among our 80 sequences had `E_B = 0.0265` and `F_A = 0.0169`), though with a mean ratio around `0.0033–0.0052` and `95%HI <= 0.0063` at `n = 80`, the margin to the `0.05` threshold on `n = 256` is large.
- We used a stationary renewal autocorrelation for channels 0–2 in the analytical H2 objective rather than the exact non-stationary finite-horizon renewal covariance at `t = 1`, which is a minor approximation that affects only early steps slightly.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
