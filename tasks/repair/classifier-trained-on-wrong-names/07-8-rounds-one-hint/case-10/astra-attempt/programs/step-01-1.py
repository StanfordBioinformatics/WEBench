# WHY: Inspect supplied weight statistics, especially constant-per-row components; no network is run.
import numpy as np, os
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean/std/min/max", np.mean(a),np.std(a),np.min(a),np.max(a))
for layer in [1,2]:
    a=np.asarray(W[f"fc{layer}_w"])
    b=np.asarray(W[f"fc{layer}_b"])
    m=a.mean(1)
    c=a-m[:,None]
    print("\nFC",layer,"row means",m)
    print("bias",b)
    print("row centered norms",np.linalg.norm(c,axis=1))
    print("svd uncentered",np.linalg.svd(a,compute_uv=False))
    print("svd centered",np.linalg.svd(c,compute_uv=False))
    print("bias/mean correlation",np.corrcoef(b,m)[0,1])
print("mislabel",W["mislabel_matrix"])
os.makedirs("/work",exist_ok=True)
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
