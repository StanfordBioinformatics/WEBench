# WHY: Inspect the provided arrays and prepare image batches for permitted EXECUTE measurements.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"):
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a))
print("request",W["request"])
print("close breeds", W["close_breeds"])
print("unrelated breeds", W["unrelated_breeds"])
os.makedirs("/work",exist_ok=True)
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W.keys()})
images=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save("/work/examples.npy",images)
for i,(a,b) in enumerate([(0,12),(12,24),(24,36)]):
    np.save(f"/work/batch{i}.npy",images[a:b])
print("Saved 36 examples in three batches.")
