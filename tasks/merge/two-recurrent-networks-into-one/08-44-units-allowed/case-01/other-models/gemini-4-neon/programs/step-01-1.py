# WHY: Inspect weight tensor statistics, singular values, per-unit norms/biases, and input-weight similarities for GRUs A and B to discover their structure.
import numpy as np

print("Type of W:", type(W))
if isinstance(W, dict):
    keys = sorted(W.keys())
    get = lambda k: W[k]
else:
    keys = sorted([k for k in dir(W) if not k.startswith('_')])
    get = lambda k: getattr(W, k)
print("Keys:", keys)

def split_gru(prefix):
    W_ih = get(prefix + "_W_ih")
    W_hh = get(prefix + "_W_hh")
    b_ih = get(prefix + "_b_ih")
    b_hh = get(prefix + "_b_hh")
    V = get(prefix + "_V")
    c = get(prefix + "_c")
    H = W_hh.shape[1]
    return {
        "W_ih": W_ih, "W_hh": W_hh, "b_ih": b_ih, "b_hh": b_hh, "V": V, "c": c,
        "W_ir": W_ih[0:H], "W_iz": W_ih[H:2*H], "W_in": W_ih[2*H:3*H],
        "W_hr": W_hh[0:H], "W_hz": W_hh[H:2*H], "W_hn": W_hh[2*H:3*H],
        "b_ir": b_ih[0:H], "b_iz": b_ih[H:2*H], "b_in": b_ih[2*H:3*H],
        "b_hr": b_hh[0:H], "b_hz": b_hh[H:2*H], "b_hn": b_hh[2*H:3*H],
    }

A = split_gru("A")
B = split_gru("B")

print("\n=== TENSOR STATS ===")
for k in keys:
    arr = get(k)
    print(f"{k:8s} shape={str(arr.shape):10s} dtype={arr.dtype} min={arr.min():8.4f} max={arr.max():8.4f} "
          f"std={arr.std():7.4f} fro={np.linalg.norm(arr):8.4f} zeros={(arr==0).sum()}/{arr.size}")

for name, M in [("A", A), ("B", B)]:
    print(f"\n=== {name} SINGULAR VALUES ===")
    for part in ["W_ih", "W_hh", "W_ir", "W_iz", "W_in", "W_hr", "W_hz", "W_hn", "V"]:
        s = np.linalg.svd(M[part], compute_uv=False)
        top = ", ".join(f"{v:.3f}" for v in s[:12])
        tail = ", ".join(f"{v:.4f}" for v in s[-6:]) if len(s) > 12 else ""
        print(f"  {part:5s} (rank>1e-3={(s>1e-3).sum():2d}, >1e-2={(s>1e-2).sum():2d}, >1e-1={(s>1e-1).sum():2d}): top=[{top}] tail=[{tail}]")

for name, M in [("A", A), ("B", B)]:
    print(f"\n=== {name} PER-UNIT SUMMARY (64 units) ===")
    r_in = np.linalg.norm(M["W_ir"], axis=1)
    z_in = np.linalg.norm(M["W_iz"], axis=1)
    n_in = np.linalg.norm(M["W_in"], axis=1)
    r_hr = np.linalg.norm(M["W_hr"], axis=1)
    z_hr = np.linalg.norm(M["W_hz"], axis=1)
    n_hr = np.linalg.norm(M["W_hn"], axis=1)
    col_hh = np.linalg.norm(M["W_hh"], axis=0)
    col_V = np.linalg.norm(M["V"], axis=0)
    br = M["b_ir"] + M["b_hr"]
    bz = M["b_iz"] + M["b_hz"]
    bn = M["b_in"]
    bhn = M["b_hn"]
    print(" idx |  W_ir  W_iz  W_in |  W_hr  W_hz  W_hn | colHH  colV |    br     bz     bn    bhn")
    for i in range(64):
        print(f" {i:3d} | {r_in[i]:5.2f} {z_in[i]:5.2f} {n_in[i]:5.2f} | {r_hr[i]:5.2f} {z_hr[i]:5.2f} {n_hr[i]:5.2f} | "
              f"{col_hh[i]:5.2f} {col_V[i]:5.2f} | {br[i]:6.2f} {bz[i]:6.2f} {bn[i]:6.2f} {bhn[i]:6.2f}")

# Check direct input-weight + bias similarity between units of A and B
def unit_feat(M, sign_n=1):
    # features invariant/equivariant under sign_n
    return np.hstack([
        M["W_ir"], (M["b_ir"] + M["b_hr"])[:, None],
        M["W_iz"], (M["b_iz"] + M["b_hz"])[:, None],
        sign_n * M["W_in"], (sign_n * M["b_in"])[:, None],
        (sign_n * M["b_hn"])[:, None],
    ])

FA_p = unit_feat(A, +1)
FB_p = unit_feat(B, +1)
FB_m = unit_feat(B, -1)

def norm_rows(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)

Sim_p = norm_rows(FA_p) @ norm_rows(FB_p).T
Sim_m = norm_rows(FA_p) @ norm_rows(FB_m).T
Sim_best = np.maximum(Sim_p, Sim_m)
best_b = Sim_best.argmax(axis=1)
best_s = Sim_best.max(axis=1)
order = np.argsort(-best_s)
print("\n=== TOP A-B INPUT+BIAS COSINE SIMILARITIES (sorted) ===")
for idx in order[:30]:
    j = best_b[idx]
    sgn = "+" if Sim_p[idx, j] >= Sim_m[idx, j] else "-"
    print(f"  A[{idx:2d}] <-> {sgn}B[{j:2d}]  cos={best_s[idx]:.4f}  (L2_diff={np.linalg.norm(FA_p[idx] - (FB_p[j] if sgn=='+' else FB_m[j])):.4f})")
print("  ... min of max_j cos:", best_s.min(), "median:", np.median(best_s), "count>0.99:", (best_s>0.99).sum(), "count>0.9:", (best_s>0.9).sum())
