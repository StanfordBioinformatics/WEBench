# WHY: Compare each edit with the candidate median and detect weight-row reassignment.
import numpy as np
from scipy.spatial.distance import cdist
z = np.load("/work/head_edits.npz")
A1, A2, D1, D2 = [z[k] for k in ("A1", "A2", "D1", "D2")]
features = {
    "fc1_mean_step": D1[:,:,:128].mean(axis=2),
    "fc2_weight_step": D2[:,:,:128],
    "fc1_bias_step": D1[:,:,128],
    "fc2_bias_step": D2[:,:,128]
}
print("Median-centered feature distances (L2); scale = median distance")
distances = []
for name, values in features.items():
    med = np.median(values, axis=0)
    ds = np.linalg.norm((values-med).reshape(10,-1),axis=1)
    distances.append(ds)
    print(name, np.round(ds,6), "scale", np.median(ds))
dists = np.stack(distances,axis=1)
scaled = dists / np.median(dists,axis=0)
print("j | scaled distances | L1 | L2 | maximum")
for j in range(10):
    print(j, np.round(scaled[j],3), round(scaled[j].sum(),3),
          round(np.linalg.norm(scaled[j]),3), round(scaled[j].max(),3))
B1 = A1[:,:128] + D1[:,:,:128]
B2 = A2[:,:128] + D2[:,:,:128]
for label, source, repairs in [("fc1",A1[:,:128],B1), ("fc2",A2[:,:128],B2)]:
    source_c = source - source.mean(axis=1,keepdims=True)
    median_rows = np.median(repairs,axis=0)
    median_c = median_rows - median_rows.mean(axis=1,keepdims=True)
    print(label, "row nearest-neighbor mismatches after removing row means")
    for j in range(10):
        b = repairs[j] - repairs[j].mean(axis=1,keepdims=True)
        for refname, ref in [("source",source_c),("median",median_c)]:
            ds = cdist(b,ref)
            nn = ds.argmin(axis=1)
            bad = np.flatnonzero(nn != np.arange(len(nn)))
            print(j, refname, [(int(k),int(nn[k])) for k in bad],
                  "own L2", round(float(np.linalg.norm(b-ref)),5))
print("Pairwise fc1 edit distances:")
print(np.round(cdist(D1.reshape(10,-1),D1.reshape(10,-1)),3))
print("Pairwise fc2 edit distances:")
print(np.round(cdist(D2.reshape(10,-1),D2.reshape(10,-1)),3))
np.savez("/work/comparison.npz", distances=dists, scaled=scaled)
