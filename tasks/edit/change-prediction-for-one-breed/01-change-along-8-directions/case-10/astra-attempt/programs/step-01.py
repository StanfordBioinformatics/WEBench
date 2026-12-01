# WHY: Inspect weight-only structure and save supplied images for permitted EXECUTE calls.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("keys:", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a))
print("request",W["request"])
print("close breeds",W["close_breeds"])
print("unrelated breeds",W["unrelated_breeds"])
for k in W:
    np.save("/work/"+k+".npy",np.asarray(W[k]))
images=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
for start in range(0,36,12):
    np.save(f"/work/images_{start}.npy", images[start:start+12])
B=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
print("fc2 rows norms", np.linalg.norm(B,axis=1))
print("fc2 bias",W["fc2_b"])
print("fc1 row norms percentiles",np.percentile(np.linalg.norm(A,axis=1),[0,10,25,50,75,90,100]))
print("fc1 bias percentiles", np.percentile(W["fc1_b"],[0,10,25,50,75,90,100]))
print("destination differences column ranges",
      np.percentile(np.min(B[3]-B[:3],axis=0),[0,25,50,75,90,100]))
print("strong destination units",np.argsort(np.min(B[3]-B[:3],axis=0))[-20:])
