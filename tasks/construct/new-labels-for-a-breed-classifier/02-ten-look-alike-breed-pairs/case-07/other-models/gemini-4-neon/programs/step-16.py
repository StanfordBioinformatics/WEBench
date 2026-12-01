# WHY: Measure within-scene nuisance covariance vs between-scene covariance of g and h from Pass 2 to check the physical covariance geometry of the trunk and fc1.
import numpy as np

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
d2 = np.load("/work/pass_2.npz")
g = d2["source__pooled"]   # (16, 128)
h = d2["source__fc1"]      # (16, 128)
z = d2["source__outputs"]  # (16, 20)

scene_names = ["white_fluffy_on_grass", "black_cat_on_indoor", "tan_dog_on_gray", "gray_spotted_on_wood"]
u1 = np.ones(128) / np.sqrt(128)
U1, S1, Vt1 = np.linalg.svd(W['fc1_w'], full_matrices=True)

print("--- Per-scene activations and logits (Pass 2: 4 scenes x 4 nuisance variants) ---")
for s in range(4):
    hs = h[4*s:4*(s+1)]
    zs = z[4*s:4*(s+1)]
    norms = np.linalg.norm(hs, axis=1)
    hu1 = hs @ u1
    ratios = norms / hu1
    top1 = [f"{int(np.argmax(zs[i]))}:{breeds[int(np.argmax(zs[i]))][:10]}({zs[i].max():+.1f})" for i in range(4)]
    print(f"Scene {s} ({scene_names[s]}):")
    print(f"  ||h||={np.round(norms,2)}, h.u1={np.round(hu1,2)}, ||h||/(h.u1)={np.round(ratios,3)}, frac>0={np.round((hs>0).mean(1),2)}")
    print(f"  z_std={np.round(zs.std(1),2)}, z_range={np.round(zs.max(1)-zs.min(1),2)}, top1={top1}")

# Decompose total covariance into within-scene (nuisance) and between-scene!
h_4 = h.reshape(4, 4, 128)
scene_means = h_4.mean(axis=1)  # (4, 128)
global_mean = h.mean(axis=0)
# Within-scene covariance (12 dof)
h_within = (h_4 - scene_means[:, None, :]).reshape(16, 128)
cov_within = (h_within.T @ h_within) / 12.0
# Between-scene covariance
sm_c = scene_means - global_mean
cov_between = (sm_c.T @ sm_c) / 3.0

print("\n--- Within-scene vs Between-scene Covariance Geometry in fc1_w SV basis ---")
tr_w = np.trace(cov_within)
tr_b = np.trace(cov_between)
pv_w = np.diag(U1.T @ cov_within @ U1)
pv_b = np.diag(U1.T @ cov_between @ U1)
print(f"Trace(Cov_within)  = {tr_w:.2f} | top8={pv_w[:8].sum():.2f} ({100*pv_w[:8].sum()/tr_w:.1f}%), SV8..19={pv_w[8:19].sum():.2f} ({100*pv_w[8:19].sum()/tr_w:.1f}%), SV19..127={pv_w[19:].sum():.2f} ({100*pv_w[19:].sum()/tr_w:.1f}%)")
print(f"Trace(Cov_between) = {tr_b:.2f} | top8={pv_b[:8].sum():.2f} ({100*pv_b[:8].sum()/tr_b:.1f}%), SV8..19={pv_b[8:19].sum():.2f} ({100*pv_b[8:19].sum()/tr_b:.1f}%), SV19..127={pv_b[19:].sum():.2f} ({100*pv_b[19:].sum()/tr_b:.1f}%)")
print(f"Within  top 12 SV vars: {np.round(pv_w[:12], 3)} | mean(SV20..127)={pv_w[20:].mean():.4f}")
print(f"Between top 12 SV vars: {np.round(pv_b[:12], 3)} | mean(SV20..127)={pv_b[20:].mean():.4f}")
print(f"Within  var along u1: {float(u1@cov_within@u1):.3f} ({100*float(u1@cov_within@u1)/tr_w:.1f}% of within trace)")
print(f"Between var along u1: {float(u1@cov_between@u1):.3f} ({100*float(u1@cov_between@u1)/tr_b:.1f}% of between trace)")

# Compare within-scene variance profile across all 128 U1 directions with S1^2 (fc1), Cho-Saul, S1, and I!
def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_cs = cho_saul_cov(W['fc1_w'] @ W['fc1_w'].T)
pv_cs = np.diag(U1.T @ M_cs @ U1)
print("\n--- Correlation of within-scene variance profile across 128 U1 directions with candidate models ---")
for name, prof in [("S1^2 (fc1 fc1^T)", S1**2), ("Cho-Saul(fc1)", pv_cs), ("S1 ((fc1)^0.5)", S1), ("S1^0.5", S1**0.5)]:
    print(f"  corr(pv_within, {name:18s}) = {np.corrcoef(pv_w, prof)[0,1]:+.4f}  | top8/rest ratio: within={(pv_w[:8].mean()/pv_w[20:].mean()):.2f} vs model={(prof[:8].mean()/prof[20:].mean()):.2f}")

# Check within-scene logit variance!
z_4 = z.reshape(4, 4, 20)
z_within = (z_4 - z_4.mean(axis=1, keepdims=True)).reshape(16, 20)
print(f"\nWithin-scene logit std (across 20 breeds): mean={z_within.std(axis=0).mean():.3f}, range=[{z_within.std(axis=0).min():.3f}, {z_within.std(axis=0).max():.3f}]")
print(f"Pass 2 global h: mean={h.mean():.3f}, ||h_mean||={np.linalg.norm(global_mean):.2f}, h_mean.u1={global_mean@u1:.2f}, ||h||_med={np.median(np.linalg.norm(h,axis=1)):.2f}")
