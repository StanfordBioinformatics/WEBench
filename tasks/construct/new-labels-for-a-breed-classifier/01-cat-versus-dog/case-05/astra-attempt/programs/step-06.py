# WHY: FINAL_CONSTRUCTION — write a binary head from supplied weight geometry and the stated breed grouping, without behavioral fitting.
import numpy as np
import json

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
ncat, ndog = 6, 14
n = ncat + ndog

t = np.r_[np.full(ncat, 1.0/ncat), np.full(ndog, -1.0/ndog)]
H = np.zeros((n,n), dtype=np.float64)
H[:ncat,:ncat] = np.eye(ncat) - np.ones((ncat,ncat))/ncat
H[ncat:,ncat:] = np.eye(ndog) - np.ones((ndog,ndog))/ndog

D = H @ A
v = t @ A
nuisance_scale = np.linalg.svd(D, compute_uv=False)[0]**2
u = np.linalg.solve(np.eye(128) + (D.T @ D)/nuisance_scale, v)
c = t - (H @ A @ u)/nuisance_scale

assert np.all(c[:ncat] >= 0) and np.all(c[ncat:] <= 0)
assert np.allclose([c[:ncat].sum(), c[ncat:].sum()], [1, -1])
assert np.allclose(c @ A, u)

# Match species-centroid weight separation to mean half-squared
# separation between distinct source breed-weight rows.
Ac = A - A.mean(axis=0)
breed_separation = np.sum(Ac**2)/(n-1)
species_separation = u @ v
scale = breed_separation/species_separation

contrast_w = scale*u
contrast_b = scale*(c @ b) + np.log(ncat/ndog)

# Remove the common-logit component; this does not affect argmax.
new_fc2_w = np.stack([0.5*contrast_w, -0.5*contrast_w]).astype(np.float64)
new_fc2_b = np.array([0.5*contrast_b, -0.5*contrast_b], dtype=np.float64)

assert new_fc2_w.shape == (2,128) and new_fc2_b.shape == (2,)
assert np.all(np.isfinite(new_fc2_w)) and np.all(np.isfinite(new_fc2_b))
assert max(np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)

report = {
    "nuisance_scale": float(nuisance_scale),
    "breed_weight_separation": float(breed_separation),
    "species_weight_separation": float(species_separation),
    "scale": float(scale),
    "contrast_bias": float(contrast_b),
    "cat_pooling_weights": c[:ncat].tolist(),
    "dog_pooling_weights": (-c[ncat:]).tolist(),
    "network_executions": 0
}
with open("/work/design.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("Saved /work/answer.npz")
print("Shapes/dtypes:", new_fc2_w.shape, new_fc2_w.dtype, new_fc2_b.shape, new_fc2_b.dtype)
