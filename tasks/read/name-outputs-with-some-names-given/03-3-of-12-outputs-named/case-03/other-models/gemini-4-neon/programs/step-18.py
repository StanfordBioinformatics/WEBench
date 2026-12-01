# WHY: Inspect conv1_w kernels and weight-space differences specifically within Group A (u8, u9, u10) and Group B (u1, u3, u7)
import numpy as np

c1w, c1b = W['conv1_w'], W['conv1_b']  # (32, 3, 3, 5)
fc2w, fc2b = W['fc2_w'], W['fc2_b']
fc1w, fc1b = W['fc1_w'], W['fc1_b']
c6w = W['conv6_w'][:, :, :, 0]         # (128, 128, 7)
c5w = W['conv5_w'][:, :, 0, :]         # (128, 96, 7)
eff_g = fc2w @ fc1w

# 1. Inspect key conv1 filters: f1, f2, f9, f11, f14, f16, f17, f20
print("=== KEY CONV1 FILTERS (mean across RGB, and R-B / G-(R+B)/2) ===")
for idx in [1, 2, 9, 11, 14, 16, 17, 20, 23]:
    k = c1w[idx]  # (3, 3, 5)
    lum = k.mean(axis=0)  # (3, 5)
    rb = k[0] - k[2]
    grb = k[1] - 0.5*(k[0] + k[2])
    print(f"Filter f{idx:2d} (b={c1b[idx]:+.2f}, norm={np.linalg.norm(k):.2f}): lum_std={lum.std():.2f}, RB_std={rb.std():.2f}, G_std={grb.std():.2f}")
    for row in lum:
        print("   lum: " + " ".join(f"{v:+.2f}" for v in row))

# 2. Check full pairwise relationships of Group A {u8, u9, u10} with ALL 12 units
def norm_rows(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)

cos_fc2 = norm_rows(fc2w) @ norm_rows(fc2w).T
cos_g = norm_rows(eff_g) @ norm_rows(eff_g).T
fc2_pos = norm_rows(np.maximum(fc2w, 0))
cos_pos = fc2_pos @ fc2_pos.T

# Tentative labels for context ONLY (not assumed!)
tent = {0:"Shiba?", 1:"Cat1", 2:"Pom*", 3:"Cat3", 4:"StBern*", 5:"PitBull*",
        6:"Wheat?", 7:"Cat7", 8:"u8", 9:"u9", 10:"u10", 11:"Beagle?"}

print("\n=== GROUP A UNITS (u8, u9, u10) WEIGHT SIMILARITIES TO ALL 12 UNITS ===")
for name, C in [("fc2_w cos", cos_fc2), ("eff_g cos", cos_g), ("fc2_pos cos", cos_pos)]:
    print(f"--- {name} ---")
    for u in [8, 9, 10, 6]:
        order = np.argsort(-C[u])
        s = ", ".join(f"u{v}({tent[v]}:{C[u,v]:+.2f})" for v in order if v != u)
        print(f"  u{u:2d}: {s}")

# 3. Check shared positive h-neurons between each pair in {u8, u9, u10} and each anchor/group
print("\n=== SHARED POSITIVE h-NEURONS (sum of min(w_u+, w_v+)) ===")
Wpos = np.maximum(fc2w, 0)
overlap = np.zeros((12, 12))
for i in range(12):
    for j in range(12):
        overlap[i, j] = np.minimum(Wpos[i], Wpos[j]).sum() / (Wpos[i].sum() + 1e-12)

for u in [8, 9, 10, 6, 1, 3, 7]:
    order = np.argsort(-overlap[u])
    s = ", ".join(f"u{v}({tent[v]}:{overlap[u,v]:.2f})" for v in order if v != u)[:95]
    print(f"  u{u:2d}: {s}")

# 4. Check vertical (conv6) & horizontal (conv5) profiles of u8, u9, u10, u6, u5*, u4*
print("\n=== PAIRWISE DIFFERENCE SPATIAL PROFILES FOR u8, u9, u10 ===")
M6 = c6w.sum(axis=2)
for a, b in [(8, 9), (8, 10), (9, 10), (6, 9), (6, 10)]:
    d = eff_g[a] - eff_g[b]
    dv = np.linalg.norm(np.einsum('o,oik->ik', d, c6w), axis=0)
    dv /= dv.sum()
    dh = np.linalg.norm(np.einsum('o,oik->ik', d @ M6, c5w), axis=0)
    dh /= dh.sum()
    print(f"  u{a}-u{b}: ||fc2||={np.linalg.norm(fc2w[a]-fc2w[b]):.3f}, ||g||={np.linalg.norm(d):.3f}")
    print(f"    vert (top->bot): {np.round(dv, 3)} | horiz (lft->rgt): {np.round(dh, 3)}")

# 5. Check Pass 1..5 correlations of u8, u9, u10 with all other units
P = np.vstack([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1, 6)])
P_rc = P - P.mean(axis=1, keepdims=True)
corr = np.corrcoef(P_rc.T)
print("\n=== EMPIRICAL CORRELATIONS ACROSS ALL 80 IMAGES (Passes 1-5, row-centered) ===")
for u in [8, 9, 10, 6, 1, 3, 7]:
    order = np.argsort(-corr[u])
    s = ", ".join(f"u{v}({tent[v]}:{corr[u,v]:+.2f})" for v in order if v != u)[:95]
    print(f"  u{u:2d}: {s}")
