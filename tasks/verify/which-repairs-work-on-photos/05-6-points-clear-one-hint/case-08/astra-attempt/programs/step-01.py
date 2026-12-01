# WHY: Inspect supplied weight tensors and candidate-update magnitudes using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b"]:
    a=np.asarray(W[name])
    print(name, "shape", a.shape, "norm", np.linalg.norm(a),
          "min/max", (a.min(), a.max()), "mean/std", (a.mean(), a.std()))
for j in range(10):
    ds=[]
    for l in [1,2]:
        d=np.asarray(W[f"cand{j}_U{l}"])@np.asarray(W[f"cand{j}_V{l}"]).T
        ds.append(d)
    print("candidate",j,[(float(np.linalg.norm(d[:,:-1])),
                          float(np.linalg.norm(d[:,:-1].mean(1))*np.sqrt(128)),
                          float(np.linalg.norm(d[:,-1]))) for d in ds])
np.savez("/work/weights_copy.npz", **{k:np.asarray(v) for k,v in W.items()})
