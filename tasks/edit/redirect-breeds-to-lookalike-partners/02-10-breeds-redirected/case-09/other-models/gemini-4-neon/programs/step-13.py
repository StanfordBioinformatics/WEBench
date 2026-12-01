# WHY: Check how fc1_w/fc1_b/conv6_b predict the non-uniform mean activation profile h_bar, verify against pass_1.npz, and inspect the 20-class effective-bias residuals.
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
conv6_w = W["conv6_w"].astype(np.float64)
conv6_b = W["conv6_b"].astype(np.float64)
attn_q = W["attn_q"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

d = np.load("/work/pass_1.npz")
g_all = d["source__pooled"]   # (16, 128)
h_all = d["source__fc1"]      # (16, 128)
g_nat = g_all[3:14]
h_nat = h_all[3:14]
g_bar = g_nat.mean(axis=0)
h_bar = h_nat.mean(axis=0)

def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)

# Check how well weight-derived proxies predict g_bar and h_bar (note: NO running the network; just comparing weight statistics with pass_1 summary)
c6_norm = np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
# For folded BN+ReLU with pre-act ~ N(conv6_b, c6_norm^2): E[relu(N(mu, s^2))] = s*phi(mu/s) + mu*Phi(mu/s)
from scipy.stats import norm
def relu_gauss_mean(mu, sig):
    z = mu / (sig + 1e-12)
    return sig * norm.pdf(z) + mu * norm.cdf(z)

g_proxy_1 = np.ones(128)
g_proxy_bn = relu_gauss_mean(conv6_b, c6_norm)
# Also weighted by exp(attn_q) bias? No, attn_q selects spatial locations p where attn_q . f_p is large,
# which shifts E[f_p] in the direction +Cov(f_p) @ attn_q!
g_proxy_attn = np.maximum(g_proxy_bn + 0.5 * (c6_norm**2) * attn_q, 0.0)

print("=== Alignment of weight-only g_bar proxies with pass_1 g_bar ===")
for name, gp in [("ones", g_proxy_1), ("BN_relu(c6_b, c6_norm)", g_proxy_bn), ("BN_relu + attn_q", g_proxy_attn)]:
    print(f"  {name:24s}: cos(g_bar)={np.dot(unit(gp), unit(g_bar)):+.4f}")

# Now analytic Gaussian-ReLU expectation for h = relu(fc1_w @ g + fc1_b) assuming g ~ (mu_g, sigma_g^2 I)
# (pure analytic expectation formula of ReLU of a Gaussian, NOT running on any specific input!)
mu_g_scale = 1.0  # try several scales
print("\n=== Analytic Gaussian-ReLU h_bar proxy alignment with pass_1 h_bar and with -0.5*||W||_M^2 ===")
U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
M_half = (U1 * s1[None, :]) @ U1.T
fc1_rn = np.linalg.norm(fc1_w, axis=1)

for name, gp in [
    ("ones (uniform g)", g_proxy_1),
    ("BN_relu(c6_b, c6_norm)", g_proxy_bn),
    ("BN_relu + attn_q", g_proxy_attn),
]:
    gp_n = gp / np.mean(gp)  # unit mean
    mu_z = fc1_w @ gp_n + fc1_b
    sig_z = fc1_rn * 0.8
    h_p = relu_gauss_mean(mu_z, sig_z)
    cos_hb = np.dot(unit(h_p), unit(h_bar))
    # Remove h_p direction from fc2_wc and correlate!
    u = unit(h_p)
    W_o = fc2_wc - np.outer(fc2_wc @ u, u)
    q_I = -0.5 * np.sum(W_o**2, axis=1)
    q_half = -0.5 * np.einsum('ij,jk,ik->i', W_o, M_half, W_o)
    r_I = np.corrcoef(fc2_wc @ u, q_I)[0, 1]
    r_half = np.corrcoef(fc2_wc @ u, q_half)[0, 1]
    # Check CV of (u . h) / ||h|| on pass_1!
    ratio = (h_nat @ u) / np.linalg.norm(h_nat, axis=1)
    print(f"  {name:24s}: cos(h_bar)={cos_hb:+.4f} | r(I)={r_I:+.4f}, r(half)={r_half:+.4f} | u.h/||h||={ratio.mean():.3f} (CV={ratio.std()/ratio.mean():.3f})")

# Also check simple positive weight proxies: ones, fc1_rn, -w_mean, and P_perp(ones)
print("\n=== Check residuals of (fc2_wc @ ones_u) vs -0.5 * kappa * ||W_orth||_half^2 across all 20 breeds ===")
ones_u = unit(np.ones(128))
W_o = fc2_wc - np.outer(fc2_wc @ ones_u, ones_u)
q_half = -0.5 * np.einsum('ij,jk,ik->i', W_o, M_half, W_o)
q_half_c = q_half - q_half.mean()
eb = (fc2_wc @ ones_u) * 7.459 + fc2_bc
eb -= eb.mean()
slope = np.cov(q_half_c, eb)[0, 1] / np.var(q_half_c)
pred_eb = slope * q_half_c
resid = eb - pred_eb
print(f"  r={np.corrcoef(q_half_c, eb)[0,1]:+.4f}, slope={slope:.3f}, std(eb)={eb.std():.3f}, std(resid)={resid.std():.3f}")
for k, (r_idx, t_idx) in enumerate(redirect):
    for tag, c in [("R", r_idx), ("T", t_idx)]:
        print(f"  k={k} {c:2d} [{tag}] {breeds[c]:26s}: eb={eb[c]:+5.2f}, model={pred_eb[c]:+5.2f}, resid={resid[c]:+5.2f}, fc2_bc={fc2_bc[c]:+.3f}")

# Check how much of h_all's variance lies in rowspan(fc2_wc) vs orthogonal complement!
U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
P_row = Vt2[:19].T @ Vt2[:19]
P_perp = np.eye(128) - P_row
h_in = h_all @ P_row
h_out = h_all @ P_perp
print("\n=== Energy of h in rowspan(fc2_wc) [19D] vs orthogonal complement [109D] across all 16 probes ===")
frac_in = np.sum(h_in**2, axis=1) / np.sum(h_all**2, axis=1)
print(f"  frac in 19D rowspan: min={frac_in.min():.3f}, med={np.median(frac_in):.3f}, max={frac_in.max():.3f} (random 19/128={19/128:.3f})")
# Check P_perp(ones) vs P_perp(fc1_rn) vs P_perp(h_p) on ALL 16 probes (including gray/bright/dark/white noise!)
for uname, raw_u in [("P_perp(ones)", P_perp @ np.ones(128)), ("P_perp(fc1_rn)", P_perp @ fc1_rn), ("ones", np.ones(128))]:
    u = unit(raw_u)
    ratios_all = (h_all @ u) / np.linalg.norm(h_all, axis=1)
    print(f"  {uname:16s} across ALL 16 probes: u.h/||h|| mean={ratios_all.mean():.3f}, min={ratios_all.min():.3f}, max={ratios_all.max():.3f}, CV={ratios_all.std()/ratios_all.mean():.3f}")
