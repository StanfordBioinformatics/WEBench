# WHY: Test fc1_w alignment, norms, and peak weights on sibling-specific hidden units I_s and trunk channels K_s to separate MERGED from DECOY in Groups A, B, C.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}
all_sibs = [0, 1, 5, 3, 7, 8, 6, 9, 10]
order = groups["A"] + groups["B"] + groups["C"]

# 1. Define I_s (top-8 hidden units for each sibling s using ONLY the 9 siblings, so L is 100% held out!)
# And define I_L (top-8 hidden units for each leader L using fc2_rc[L] - max_{j!=L} fc2_rc[j])
fc2_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)
I_s = {}
for gname in ["A", "B", "C"]:
    for s in sibs[gname]:
        other_s = [m for m in all_sibs if m != s]
        score = fc2_rc[s] - fc2_rc[other_s].max(axis=0)
        I_s[s] = np.argsort(score)[-8:]
    L = leaders[gname]
    other_all = [j for j in range(12) if j != L]
    score_L = fc2_rc[L] - fc2_rc[other_all].max(axis=0)
    I_s[L] = np.argsort(score_L)[-8:]

# Also define PURE anti-leader sibling units: among units where s > max(other_sibs), pick those with w[L] < 0 vs w[L] > 0
print("=== fc1_w statistics on I_c (top-8 units per breed) ===")
print(f"{'cls':>3s} {'grp':>3s} | {'fc1_norm':>8s} {'fc1_mean':>8s} {'fc1_p95':>8s} {'fc1_max':>8s} {'fc1_min':>8s} {'fc1_b':>8s} | {'w[c]':>7s} {'w[L]':>7s}")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    for c in groups[gname]:
        idx = I_s[c]
        sub = fc1_w[idx]  # (8, 128)
        rn = np.linalg.norm(sub, axis=1).mean()
        rm = sub.mean()
        p95 = np.percentile(sub, 95, axis=1).mean()
        mx = sub.max(axis=1).mean()
        mn = sub.min(axis=1).mean()
        print(f"{c:3d}  {gname}  | {rn:8.4f} {rm:+8.4f} {p95:+8.4f} {mx:+8.4f} {mn:+8.4f} {fc1_b[idx].mean():+8.4f} | {fc2_w[c, idx].mean():+7.4f} {fc2_w[L, idx].mean():+7.4f}")

# 2. Trunk-channel test: for each sibling s, compute its mean trunk input vector v_s = mean_{i in I_s} fc1_w[i, :] (128,)
# And for each leader L, compute v_L = mean_{i in I_L} fc1_w[i, :] (128,)
# Check cosine similarity between v_L and v_s vs v_{s1} and v_{s2}!
print("\n=== Trunk-space vector v_c = mean_{i in I_c} fc1_w[i, :]: within-group cosines & norms ===")
V = {c: fc1_w[I_s[c]].mean(axis=0) for c in range(12)}
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    S = sibs[gname]
    print(f"\nGroup {gname} (L={L}, sibs={S}):")
    print("  Norms ||v_c||:", {c: round(float(np.linalg.norm(V[c])), 4) for c in groups[gname]})
    c_Ls = []
    for s in S:
        cos_val = np.dot(V[L], V[s]) / (np.linalg.norm(V[L]) * np.linalg.norm(V[s]))
        c_Ls.append(cos_val)
        # Also check mean fc1_w[I_L, K_s] where K_s are top-16 trunk channels of v_s
        K_s = np.argsort(V[s])[-16:]
        print(f"  cos(v_L, v_{s:2d})={cos_val:+.4f} | on K_{s:2d}: v_{s:2d}={V[s][K_s].mean():+.4f}, v_L={V[L][K_s].mean():+.4f}, v_osib={np.mean([V[x][K_s].mean() for x in S if x!=s]):+.4f}")
    c_ss = []
    for i in range(len(S)):
        for j in range(i+1, len(S)):
            cos_val = np.dot(V[S[i]], V[S[j]]) / (np.linalg.norm(V[S[i]]) * np.linalg.norm(V[S[j]]))
            c_ss.append(cos_val)
            print(f"  cos(v_{S[i]:2d}, v_{S[j]:2d})={cos_val:+.4f}")
    print(f"  >> Group {gname}: mean cos(v_L, v_s)={np.mean(c_Ls):+.4f} vs mean cos(v_s1, v_s2)={np.mean(c_ss):+.4f}")

# 3. Check ALL 128 hidden units: split into (w[s] > 0.03 & w[L] < -0.02) vs (w[s] > 0.03 & w[L] > 0.02)
print("\n=== Pure anti-leader sibling units (fc2_w[s] > 0.02 and fc2_w[L] < -0.02) per group ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    S = sibs[gname]
    s_max = fc2_w[S].max(axis=0)
    m_anti = (s_max > 0.02) & (fc2_w[L] < -0.02)
    m_pro  = (s_max > 0.02) & (fc2_w[L] > +0.02)
    m_Lonly = (fc2_w[L] > 0.04) & (s_max < 0.0)
    print(f"Group {gname} (L={L:2d}):")
    print(f"  anti-L sib units (s>0.02, L<-0.02): cnt={m_anti.sum():2d}  fc1_rm={fc1_w[m_anti].mean():+.5f}  fc1_norm={np.linalg.norm(fc1_w[m_anti],axis=1).mean():.4f}  fc1_b={fc1_b[m_anti].mean():+.4f}  max_s={s_max[m_anti].mean():+.4f}")
    print(f"  pro-L  sib units (s>0.02, L>+0.02): cnt={m_pro.sum():2d}  fc1_rm={fc1_w[m_pro].mean():+.5f}  fc1_norm={np.linalg.norm(fc1_w[m_pro],axis=1).mean():.4f}  fc1_b={fc1_b[m_pro].mean():+.4f}  max_s={s_max[m_pro].mean():+.4f}")
    print(f"  L-only     units (L>0.04, s< 0.00): cnt={m_Lonly.sum():2d}  fc1_rm={fc1_w[m_Lonly].mean():+.5f}  fc1_norm={np.linalg.norm(fc1_w[m_Lonly],axis=1).mean():.4f}  fc1_b={fc1_b[m_Lonly].mean():+.4f}")

# 4. Also check M_pos cosine similarity matrix! (M_pos = max(fc2_w, 0) @ fc1_w)
M_pos = np.maximum(fc2_w, 0) @ fc1_w
Mn = M_pos / np.linalg.norm(M_pos, axis=1, keepdims=True)
Cpos = Mn @ Mn.T
print("\n=== M_pos = max(fc2_w, 0) @ fc1_w cosine similarity (within-group blocks) ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    S = sibs[gname]
    Ls = [Cpos[L, s] for s in S]
    ss = [Cpos[S[i], S[j]] for i in range(3) for j in range(i+1, 3)]
    print(f"Group {gname} (L={L:2d}): cos(L, sibs)={[round(float(x),3) for x in Ls]} (mean={np.mean(Ls):+.3f}) | cos(sib,sib)={[round(float(x),3) for x in ss]} (mean={np.mean(ss):+.3f})")
