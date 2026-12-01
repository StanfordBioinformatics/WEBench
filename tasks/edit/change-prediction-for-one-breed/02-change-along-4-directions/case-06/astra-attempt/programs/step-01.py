# WHY: Inspect the permitted weights and prepare supplied photographs for EXECUTE; no network is evaluated here.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("W type", type(W))
print("request", W["request"])
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    a=np.asarray(W[name])
    print(name, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a))
print("fc2_b", W["fc2_b"])
A=np.asarray(W["fc1_w"])
b=np.asarray(W["fc1_b"])
C=np.asarray(W["fc2_w"])
for j in range(128):
    print(j, "fc1norm",round(np.linalg.norm(A[j]),4),"bias",round(b[j],4),"fc2",np.round(C[:,j],4))
images=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save("/work/examples.npy", images)
for i,(s,t) in enumerate([(0,12),(12,24),(24,36)]):
    np.save(f"/work/batch{i}.npy", images[s:t])
np.savez("/work/weights.npz", **{k:W[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]})
np.save("/work/breeds.npy",np.concatenate([np.full(4,9),W["close_breeds"],W["unrelated_breeds"]]))
print("breeds",np.load("/work/breeds.npy"))
