# WHY: Inspect weight geometry and prepare the supplied images for permitted EXECUTE measurements.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("Available arrays:", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a))
print("fc2_w:\n",np.round(W["fc2_w"],3))
print("fc2_b:",W["fc2_b"])
print("close breeds:",W["close_breeds"])
print("unrelated breeds:",W["unrelated_breeds"])
x=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save("/work/examples.npy",x)
for i in range(3):
    np.save(f"/work/examples_{i}.npy",x[i*12:(i+1)*12])
np.savez("/work/weights.npz",**{k:W[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]})
