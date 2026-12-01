# WHY: Inspect head-weight geometry and save supplied images for EXECUTE; no network is run here.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("request", W["request"])
for k in ("fc1_w","fc1_b","fc2_w","fc2_b","attn_q"):
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a))
print("fc2 bias",W["fc2_b"])
print("fc2 row Gram\n",W["fc2_w"]@W["fc2_w"].T)
print("fc1 singular values",np.linalg.svd(W["fc1_w"],compute_uv=False)[::8])
print("close breeds",W["close_breeds"])
print("unrelated breeds",W["unrelated_breeds"])
x=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save('/work/examples.npy',x)
for j,(a,b) in enumerate([(0,12),(12,24),(24,36)]):
    np.save(f'/work/source_batch{j}.npy',x[a:b])
np.savez('/work/head.npz',A=W["fc1_w"],b=W["fc1_b"],B=W["fc2_w"],c=W["fc2_b"])
