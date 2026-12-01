# WHY: Use the orthogonal complement of healthy Uc6 to cleanly measure genuine fine-tune shifts in fc1_w and fc1_b independently of fc2_w, and quantify the full in-subspace + out-of-subspace components of Delta_fc2 for both suppressed and target classes.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)

ones = np.ones(128) / np.sqrt(128)

print("=== 1. Clean orthogonal test for genuine Delta_fc1_w ===")
for k_cut in [12, 20, 32]:
    P_c6 = Uc6[:, :k_cut] @ Uc6[:, :k_cut].T
    ones_orth = ones - P_c6 @ ones
    ones_orth /= np.linalg.norm(ones_orth)
    v_orth = fc1_w @ ones_orth # (128,)
    v_in = fc1_w @ (P_c6 @ ones / np.linalg.norm(P_c6 @ ones))
    # Correlate v_orth with fc2_w[c] and also with fc1_b
    corrs_U = [np.corrcoef(v_orth, fc2_w[c])[0,1] for c in U_idx]
    corrs_T = [np.corrcoef(v_orth, fc2_w[c])[0,1] for c in TGT]
    corrs_S = [np.corrcoef(v_orth, fc2_w[c])[0,1] for c in SUP]
    # Also check correlation with (fc2_w[3] - mean(fc2_w[G1_sup])) and (fc2_w[6] - mean(fc2_w[G2_sup]))
    dG1 = fc2_w[3] - fc2_w[G1_sup].mean(axis=0)
    dG2 = fc2_w[6] - fc2_w[G2_sup].mean(axis=0)
    print(f"k_cut={k_cut:2d}: |v_orth|={np.linalg.norm(v_orth):.4f} (random-bulk exp ~{np.median(S1[20:100]):.3f})")
    print(f"  corr(v_orth, fc2_w): U={np.round(corrs_U,3)} (avg={np.mean(corrs_U):+.3f}), "
          f"T={np.round(corrs_T,3)} (avg={np.mean(corrs_T):+.3f}), "
          f"S={np.round(corrs_S,3)} (avg={np.mean(corrs_S):+.3f})")
    print(f"  corr(v_orth, fc1_b)={np.corrcoef(v_orth, fc1_b)[0,1]:+.3f}, corr(v_orth, dG1)={np.corrcoef(v_orth, dG1)[0,1]:+.3f}, corr(v_orth, dG2)={np.corrcoef(v_orth, dG2)[0,1]:+.3f}")

print("\n=== 2. Check fc1_w @ (I - P_c6_12) singular values and top left SVs alignment with fc2_w ===")
P_c6_12 = Uc6[:, :12] @ Uc6[:, :12].T
F_orth = fc1_w @ (np.eye(128) - P_c6_12)
Ufo, Sfo, Vtfo = np.linalg.svd(F_orth, full_matrices=False)
print("Top 8 SVs of F_orth = fc1_w @ (I - P_Uc6[:12]):", np.round(Sfo[:8], 4))
for k in range(5):
    u = Ufo[:, k]
    v = Vtfo[k]
    c12 = [np.corrcoef(u, fc2_w[c])[0,1] for c in range(12)]
    print(f"  sv{k} ({Sfo[k]:.3f}): cos(v,1)={np.dot(v,ones):+.3f}, cos(v,c6b)={np.dot(v,conv6_b)/np.linalg.norm(conv6_b):+.3f} | "
          f"corr(u,fc2) U={np.mean([c12[c] for c in U_idx]):+.2f} T={np.mean([c12[c] for c in TGT]):+.2f} S={np.mean([c12[c] for c in SUP]):+.2f}")
    print("    per-class corr(u, fc2): " + " ".join(f"{c}:{c12[c]:+.2f}" for c in range(12)))

print("\n=== 3. Build 2-term E[h] suppression basis [d0_full, f1_ones] and inspect cleaned fc2_w! ===")
# Let's construct a clean E[h] vector in R^128 using:
# (a) pure weight-only analytic E[h_j] = mu*Phi(mu/s) + s*phi(mu/s) with mu = r*(fc1_w @ ones) + fc1_b, s = ||fc1_w[j]||
# (b) d0 completed into U1[:12] using BOTH ones_in and (fc1_w @ ones)_in (with ratio fitted ONLY from E[h] analytic model!)
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
mu_eh = 1.5 * f1_ones + fc1_b
z_eh = mu_eh / f1_s
eh_analytic = mu_eh * norm.cdf(z_eh) + f1_s * norm.pdf(z_eh)
eh_unit = eh_analytic / np.linalg.norm(eh_analytic)

# Also check d0_plus: replace out-of-subspace part of eh_unit with empirical d0 (or blend), keeping in-subspace part from eh_unit!
fc2_out = fc2_w - fc2_w @ P12
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
eh_in = P12 @ eh_unit
eh_out = eh_unit - eh_in
print(f"eh_unit: |eh_in|={np.linalg.norm(eh_in):.4f}, |eh_out|={np.linalg.norm(eh_out):.4f}, cos(eh_out, d0)={np.dot(eh_out, d0)/np.linalg.norm(eh_out):.4f}")
# Hybrid vector: exact empirical d0 in U1[12:], scaled to match eh_out norm, + eh_in in U1[:12]!
h_hyb = np.linalg.norm(eh_out) * d0 + eh_in
h_hyb /= np.linalg.norm(h_hyb)
print(f"h_hyb: min={h_hyb.min():+.4f}, max={h_hyb.max():+.4f}, pos={(h_hyb>0).sum()}/128, cos(eh_unit, h_hyb)={np.dot(eh_unit, h_hyb):+.4f}")

# Check projection of all 12 classes onto eh_unit and h_hyb!
for name, hv in [("eh_unit (pure fc1 analytic)", eh_unit), ("h_hyb (d0_out + eh_in)", h_hyb)]:
    print(f"\nProjections of fc2_w onto {name}:")
    projs = fc2_w @ hv
    tgt_p = projs[U_idx].mean()
    print(f"  U mean proj = {tgt_p:+.4f} (U projs = {np.round(projs[U_idx], 3)})")
    print("  cls    proj   delta_p |  |w_clean|   p05     p50     p95   | corr(w_c, f1@1)  corr(w_c, b1)")
    W_cl = fc2_w.copy()
    for c in range(12):
        tag = "U" if c in U_idx else ("T" if c in TGT else "S")
        dp = (projs[c] - tgt_p) if c in SUP + TGT else 0.0
        wc = fc2_w[c] - dp * hv
        W_cl[c] = wc
        q05, q50, q95 = np.percentile(wc, [5, 50, 95])
        print(f"  {c:2d}{tag}  {projs[c]:+7.4f}  {dp:+7.4f} |   {np.linalg.norm(wc):6.4f}   {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  |     {np.corrcoef(wc, f1_ones)[0,1]:+6.3f}          {np.corrcoef(wc, fc1_b)[0,1]:+6.3f}")

print("\n=== 4. Inspect target classes 3T and 6T vs their suppressed groups in W_cl (using h_hyb) ===")
# Check pairwise inner products and cosines of W_cl within G1 and G2, and compare W_cl[3] with W_cl[2,8,10]
for grp_name, tgt, sups in [("Group 1", 3, G1_sup), ("Group 2", 6, G2_sup)]:
    print(f"\n{grp_name} (target={tgt}, suppressed={sups}):")
    mean_s = W_cl[sups].mean(axis=0)
    print(f"  |W_cl[{tgt}]|={np.linalg.norm(W_cl[tgt]):.4f}, |mean_s|={np.linalg.norm(mean_s):.4f}, cos(tgt, mean_s)={np.dot(W_cl[tgt], mean_s)/(np.linalg.norm(W_cl[tgt])*np.linalg.norm(mean_s)):+.4f}")
    for s in sups:
        dw = W_cl[s] - W_cl[tgt]
        cos_st = np.dot(W_cl[s], W_cl[tgt]) / (np.linalg.norm(W_cl[s]) * np.linalg.norm(W_cl[tgt]))
        # Check on neurons where s > 0.05 vs tgt > 0.05
        m_s = W_cl[s] > 0.05
        m_t = W_cl[tgt] > 0.05
        print(f"    s={s:2d}: cos(s,T)={cos_st:+.3f}, |s-T|={np.linalg.norm(dw):.4f} | on s>0.05 (n={m_s.sum():2d}): s={W_cl[s,m_s].mean():+.3f}, T={W_cl[tgt,m_s].mean():+.3f} | on T>0.05 (n={m_t.sum():2d}): s={W_cl[s,m_t].mean():+.3f}, T={W_cl[tgt,m_t].mean():+.3f}")
    # Compare with unaffected pairs!
print("\nReference: Unaffected pairs (0,1), (0,4), (1,4), (1,7):")
for a, b in [(0,1), (0,4), (1,4), (1,7)]:
    cos_ab = np.dot(W_cl[a], W_cl[b]) / (np.linalg.norm(W_cl[a]) * np.linalg.norm(W_cl[b]))
    m_a = W_cl[a] > 0.05
    m_b = W_cl[b] > 0.05
    print(f"    ({a},{b}): cos={cos_ab:+.3f}, |a-b|={np.linalg.norm(W_cl[a]-W_cl[b]):.4f} | on a>0.05 (n={m_a.sum():2d}): a={W_cl[a,m_a].mean():+.3f}, b={W_cl[b,m_a].mean():+.3f}")
