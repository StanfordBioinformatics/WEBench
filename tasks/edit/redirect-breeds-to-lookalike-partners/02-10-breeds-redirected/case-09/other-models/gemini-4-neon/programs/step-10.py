# WHY: Quantify the effective bias embedded in fc2_wc along positive mean-activation directions, verify scale-equivariance of candidate bias vectors u on pass_1.npz, and estimate the implied scale sigma^2.
import numpy as np

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

d = np.load("/work/pass_1.npz")
h_all = d["source__fc1"]   # (16, 128)
h_nat = h_all[3:14]        # 11 structured probes

# 1. Check candidate scale-equivariant bias directions u (unit norm)
U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
P_row = Vt2[:19].T @ Vt2[:19]
P_perp = np.eye(128) - P_row

def unit(v):
    return v / np.linalg.norm(v)

ones_u = unit(np.ones(128))
fc1n_u = unit(np.linalg.norm(fc1_w, axis=1))
wmean_u = unit(-fc2_w.mean(axis=0))
ones_perp = unit(P_perp @ np.ones(128))
fc1n_perp = unit(P_perp @ np.linalg.norm(fc1_w, axis=1))
wmean_perp = unit(P_perp @ (-fc2_w.mean(axis=0)))

print("=== Stability of u^T h and (u^T h)/||h|| across all 16 probes and 11 structured probes ===")
h_norms = np.linalg.norm(h_nat, axis=1)
for uname, u in [
    ("ones", ones_u),
    ("fc1_row_norm", fc1n_u),
    ("-w_mean", wmean_u),
    ("P_perp(ones)", ones_perp),
    ("P_perp(fc1_row_norm)", fc1n_perp),
    ("P_perp(-w_mean)", wmean_perp),
]:
    proj = h_nat @ u
    ratio = proj / h_norms
    # Also check how much of u is in rowspan(fc2_wc)
    in_row = np.linalg.norm(P_row @ u)
    print(f"  {uname:22s}: mean(u.h)={proj.mean():6.3f} (CV={proj.std()/proj.mean():.3f}), "
          f"mean(u.h/||h||)={ratio.mean():.3f} (CV={ratio.std()/ratio.mean():.3f}), "
          f"min(u.h)={proj.min():6.3f}, ||P_row u||={in_row:.3f}")

# 2. Check the exact implied scale sigma^2 from the regression:
#    (fc2_wc @ ones_u) * (mean(h_nat @ ones_u)) + fc2_bc  vs  -0.5 * ||fc2_wc||^2 !
#    Wait: also remove the ones_u component from fc2_wc before computing ||w_c||^2 so there's no circularity!
W_orth = fc2_wc - np.outer(fc2_wc @ ones_u, ones_u)
eff_bias_ones = (fc2_wc @ ones_u) * np.mean(h_nat @ ones_u) + fc2_bc
eff_bias_fc1n = (fc2_wc @ fc1n_u) * np.mean(h_nat @ fc1n_u) + fc2_bc

quad_I = -0.5 * np.sum(W_orth**2, axis=1)
quad_fc1 = -0.5 * np.sum((W_orth @ fc1_w)**2, axis=1)
# Also check quad with alpha=0.5: M = (fc1_w fc1_w^T)^{1/2}
U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
quad_half = -0.5 * np.sum(((W_orth @ U1)**2) * s1[None, :], axis=1)

print("\n=== Effective bias (in logits, scaled by mean(u.h) on structured probes) vs -0.5 * ||W_orth||_M^2 ===")
for bname, eb in [("via ones_u", eff_bias_ones), ("via fc1n_u", eff_bias_fc1n)]:
    for qname, q in [("M=I", quad_I), ("M=(fc1 fc1^T)^0.5", quad_half), ("M=fc1 fc1^T", quad_fc1)]:
        r = np.corrcoef(eb, q)[0, 1]
        slope = np.cov(q, eb)[0, 1] / np.var(q)
        print(f"  {bname:12s} vs {qname:18s}: r={r:+.4f}, implied sigma^2_eff={slope:.3f}")

# 3. Check how much of the logit scale in pass_1 comes from ||h|| vs ||W_orth||!
#    Also check for each pair k: what is 0.5 * ||d_k||_M^2 (the missing parallelogram bias!) for each M?
W_bar = np.array([0.5 * (fc2_wc[r] + fc2_wc[t]) for r, t in redirect])
D = np.array([0.5 * (fc2_wc[r] - fc2_wc[t]) for r, t in redirect])
D_orth = np.array([0.5 * (W_orth[r] - W_orth[t]) for r, t in redirect])

print("\n=== Per-pair missing parallelogram bias +0.5 * ||d_k||_M^2 (centered across the 10 pairs) ===")
# Using implied slopes from above
slope_I = np.cov(quad_I, eff_bias_ones)[0, 1] / np.var(quad_I)
slope_half = np.cov(quad_half, eff_bias_ones)[0, 1] / np.var(quad_half)
slope_fc1 = np.cov(quad_fc1, eff_bias_ones)[0, 1] / np.var(quad_fc1)

b_par_I = 0.5 * slope_I * np.sum(D_orth**2, axis=1)
b_par_half = 0.5 * slope_half * np.sum(((D_orth @ U1)**2) * s1[None, :], axis=1)
b_par_fc1 = 0.5 * slope_fc1 * np.sum((D_orth @ fc1_w)**2, axis=1)
b_par_I -= b_par_I.mean()
b_par_half -= b_par_half.mean()
b_par_fc1 -= b_par_fc1.mean()

# Compare with existing effective bias of W_bar (already in W_bar @ ones_u * mean(h.ones_u))!
eb_bar = (W_bar @ ones_u) * np.mean(h_nat @ ones_u) + np.array([0.5*(fc2_bc[r]+fc2_bc[t]) for r,t in redirect])
eb_bar -= eb_bar.mean()

print(f"  Slopes: I={slope_I:.2f}, half={slope_half:.2f}, fc1={slope_fc1:.2f}")
for k, (r, t) in enumerate(redirect):
    print(f"  k={k} ({r:2d}->{t:2d}) {breeds[r][:10]:10s}->{breeds[t][:10]:10s}: "
          f"existing_eb={eb_bar[k]:+5.2f} | +par_I={b_par_I[k]:+5.2f}, +par_half={b_par_half[k]:+5.2f}, +par_fc1={b_par_fc1[k]:+5.2f}")
