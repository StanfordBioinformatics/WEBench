# WHY: Inspect the supplied weights and save input batches for permitted EXECUTE measurements.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("arrays:", [(k, np.shape(W[k])) for k in W])
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W if "images" not in k})
images=np.concatenate([W["target_images"], W["close_images"], W["unrelated_images"]])
np.save("/work/examples.npy", images)
for start in range(0,36,12):
    np.save(f"/work/examples_{start}.npy", images[start:start+12])
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"])
print("fc1 range/norm", A.min(), A.max(),np.linalg.norm(A))
print("fc1 bias", np.quantile(b,[0,.1,.5,.9,1]))
print("fc2 bias",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 correlations",B@B.T)
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("close breeds",W["close_breeds"])
print("unrelated breeds",W["unrelated_breeds"])
