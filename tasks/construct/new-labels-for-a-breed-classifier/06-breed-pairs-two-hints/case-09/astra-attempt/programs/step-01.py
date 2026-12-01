# WHY: Inspect supplied weights and paired-head geometry using weights only.
import numpy as np
print("Arrays:", list(W.keys()))
for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b"):
    a = np.asarray(W[name], dtype=np.float64)
    print(name, a.shape, "min/max", (a.min(), a.max()),
          "mean/std", (a.mean(), a.std()))
pairs = np.array([[15,19],[1,4],[14,18],[10,13],[2,7],
                  [16,17],[5,6],[3,8],[0,9],[11,12]])
v = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
vc = v-v.mean(axis=0)
print("breed  bias   norm   centered_norm   mean   positive_fraction")
for i in range(20):
    print(i, *(round(float(x),5) for x in
               (b[i],np.linalg.norm(v[i]),np.linalg.norm(vc[i]),
                v[i].mean(),(v[i]>0).mean())))
print("pair: cosine, centered cosine, difference norm, mean L1, max L1, bias")
for a,d in pairs:
    mean = (v[a]+v[d])/2
    mx = np.maximum(v[a],v[d])
    print((int(a),int(d)),
          np.dot(v[a],v[d])/np.linalg.norm(v[a])/np.linalg.norm(v[d]),
          np.dot(vc[a],vc[d])/np.linalg.norm(vc[a])/np.linalg.norm(vc[d]),
          np.linalg.norm(v[a]-v[d]), mean.sum(), mx.sum(), (b[a],b[d]))
np.savez("/work/head_inspection.npz", pairs=pairs, fc1_w=W["fc1_w"],
         fc1_b=W["fc1_b"], fc2_w=v, fc2_b=b)
