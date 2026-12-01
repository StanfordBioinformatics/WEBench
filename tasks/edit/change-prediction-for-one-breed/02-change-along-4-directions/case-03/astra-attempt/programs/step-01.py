# WHY: Inspect weight-only structure and prepare example batches for EXECUTE; no network is run here.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("keys:", list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","request","close_breeds","unrelated_breeds"]:
    a=np.asarray(W[name])
    print(name, a.shape, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
    if a.size<=32: print(a)
images=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]],axis=0)
np.save("/work/examples.npy", images)
for i,(lo,hi) in enumerate([(0,12),(12,24),(24,36)]):
    np.save(f"/work/batch{i}.npy",images[lo:hi])
np.savez("/work/head.npz", A=W["fc1_w"], b=W["fc1_b"], B=W["fc2_w"], c=W["fc2_b"])
B=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
contrast=B[1]-np.max(B[[0,2,3]],axis=0)
ix=np.argsort(contrast)[::-1][:20]
print("Destination-supporting units (index, fc2 column, fc1 norm, bias):")
for j in ix:
    print(j,B[:,j],np.linalg.norm(A[j]),W["fc1_b"][j])
