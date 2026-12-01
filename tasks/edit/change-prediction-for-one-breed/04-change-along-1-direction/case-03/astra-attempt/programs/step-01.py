# WHY: Inspect the supplied arrays and save the photographs for EXECUTE; no network is run here.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","request","close_breeds","unrelated_breeds"]:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a))
    if a.size<=24: print(a)
os.makedirs("/work",exist_ok=True)
np.savez("/work/weights.npz",**{k:np.asarray(W[k]) for k in W.keys() if "images" not in k})
X=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save("/work/images.npy",X)
for i in range(0,len(X),12):
    np.save(f"/work/images_{i}.npy",X[i:i+12])
