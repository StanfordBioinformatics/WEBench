# WHY: Inspect the editable head and save supplied images for EXECUTE; no network is evaluated here.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("Available:", list(W.keys()))
for k in ("fc1_w","fc1_b","fc2_w","fc2_b","attn_q"):
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a))
np.savez("/work/head.npz", **{k:W[k] for k in ("fc1_w","fc1_b","fc2_w","fc2_b")})
x=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save("/work/examples.npy",x)
for name,sl in (("target",slice(0,4)),("close",slice(4,12)),("unrelated_a",slice(12,24)),("unrelated_b",slice(24,36))):
    np.save("/work/"+name+".npy",x[sl])
np.save("/work/breeds.npy", np.r_[np.full(4,10),W["close_breeds"],W["unrelated_breeds"]])
print("fc2_w:\n",np.round(W["fc2_w"],3))
print("fc1 singular values:", np.round(np.linalg.svd(W["fc1_w"],compute_uv=False),3))
