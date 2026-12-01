# WHY: Identify redundancy using weight comparisons and permitted input summary statistics, not activations on examples.
import numpy as np
from scipy.spatial.distance import squareform, pdist
s = np.load("/work/source_arrays.npz")
w, b, a = s["src_W"], s["src_b"], s["src_A"]
x = s["calibration"]
mu = x.mean(axis=0)
xc = x - mu
cov = xc.T @ xc / len(x)
np.savez("/work/input_moments.npz", mu=mu, cov=cov)
p = np.column_stack((w, b))
pn = p / np.linalg.norm(p, axis=1)[:,None]
sim = pn @ pn.T
dist = np.sqrt(np.maximum(0, 2 - 2*np.abs(sim)))
np.fill_diagonal(dist, np.inf)
nearest = np.argmin(dist, axis=1)
print("Closest augmented-weight pairs (distance < 0.15):")
seen = set()
for i, j in enumerate(nearest):
    key = tuple(sorted((i,int(j))))
    if key in seen or dist[i,j] >= .15:
        continue
    seen.add(key)
    scale = p[i] @ p[j] / (p[j] @ p[j])
    print(i, int(j), "distance", round(float(dist[i,j]),7), "scale", round(float(scale),5),
          "A cosine", round(float(a[:,i] @ a[:,j] / (np.linalg.norm(a[:,i])*np.linalg.norm(a[:,j]))),5))
print("Isolated units:", np.where(dist.min(axis=1) >= .15)[0].tolist())
affine_mean = w @ mu + b
affine_sd = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i",w,cov,w)))
ratios = affine_mean / affine_sd
print("Affine moment ratios: index, mean, sd, mean/sd, A norm, nearest distance")
for i in np.argsort(-np.abs(ratios)):
    print(i, *[round(float(t),6) for t in (affine_mean[i],affine_sd[i],ratios[i],np.linalg.norm(a[:,i]),dist[i].min())])
print("Feature covariance eigenvalues:", np.linalg.eigvalsh(cov)[::-1][:30])
