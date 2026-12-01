# WHY: Audit cand_relu_lse_mu and cand_relu_05/02 for any unintended odd (asymmetric breed-favoring) component along W_diff caused by nonzero mu_u, and check the sign balance of u_k on Pass 1 and Pass 2 probes.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])

for nm in ["cand_relu_05", "cand_relu_02", "cand_relu_lse_mu", "cand_lda_s1", "cand_elem_max"]:
    c = np.load(f"/work/{nm}.npz")
    W_add = c["new_fc2_w"] - W_mean  # added weight beyond naive mean!
    print(f"\n=== Audit of {nm} (W_add = new_fc2_w - W_mean) ===")
    for k, (a, b) in enumerate(pairs):
        # Project W_add[k] onto W_diff[k]: alpha = (W_add[k] . W_diff[k]) / ||W_diff[k]||^2
        # If alpha = +1, then W_mean[k] + alpha*W_diff[k] = Wc[a] (100% breed a, 0% breed b!)
        # If alpha = -1, then 100% breed b, 0% breed a!
        # If alpha = 0, then symmetric between breed a and breed b!
        alpha = float(W_add[k] @ W_diff[k]) / float(W_diff[k] @ W_diff[k])
        # Also check effective alignment with Wc[a] and Wc[b]
        wa_dot = float(c["new_fc2_w"][k] @ Wc[a]) / float(Wc[a] @ Wc[a])
        wb_dot = float(c["new_fc2_w"][k] @ Wc[b]) / float(Wc[b] @ Wc[b])
        print(f"  Class {k} ({a:2d},{b:2d}): alpha_on_diff={alpha:+.3f} | w.Wa/|Wa|^2={wa_dot:+.3f}, w.Wb/|Wb|^2={wb_dot:+.3f} | |W_add|={np.linalg.norm(W_add[k]):.3f}")

# Also check sign distribution of u_k = 0.5*(z_a - z_b) in Pass 1 and Pass 2!
z1 = np.load("/work/pass_1.npz")["source__outputs"]
z2 = np.load("/work/pass_2.npz")["source__outputs"]
print("\n=== Sign distribution of u_k = 0.5*(z_a - z_b) in Pass 1 and Pass 2 ===")
for k, (a, b) in enumerate(pairs):
    u1 = 0.5 * (z1[:, a] - z1[:, b])
    u2 = 0.5 * (z2[:, a] - z2[:, b])
    print(f"  Class {k} ({a:2d},{b:2d}): Pass1 mean={u1.mean():+.2f} [#pos={(u1>0).sum():2d}/16, range=[{u1.min():+.1f},{u1.max():+.1f}]] | Pass2 mean={u2.mean():+.2f} [#pos={(u2>0).sum():2d}/16, range=[{u2.min():+.1f},{u2.max():+.1f}]]")
