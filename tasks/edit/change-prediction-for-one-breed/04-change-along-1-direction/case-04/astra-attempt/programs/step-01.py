# WHY: Inspect weight-only head structure and save the supplied images for EXECUTE.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("keys", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","request","close_breeds","unrelated_breeds"]:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())), "norm", float(np.linalg.norm(a)))
    if a.size<=128: print(a)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"])
print("fc1 singular values", np.linalg.svd(A,compute_uv=False))
print("fc2 rows",B)
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]})
images=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save("/work/images.npy", images)
for i in range(0,len(images),16):
    np.save(f"/work/images_{i}.npy", images[i:i+16])
np.save("/work/breeds.npy",np.concatenate([np.full(4,3),W["close_breeds"],W["unrelated_breeds"]]))
