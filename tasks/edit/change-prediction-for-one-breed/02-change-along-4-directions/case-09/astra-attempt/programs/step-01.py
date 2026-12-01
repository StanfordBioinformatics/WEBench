# WHY: Inspect weight geometry and prepare supplied photographs for permitted EXECUTE measurements.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("request:", W["request"])
for k in ("fc1_w","fc1_b","fc2_w","fc2_b","attn_q"):
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a))
print("close breeds:",W["close_breeds"])
print("unrelated breeds:",W["unrelated_breeds"])
for k in W:
    np.save("/work/"+k+".npy",np.asarray(W[k]))
imgs=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save("/work/all_images.npy",imgs)
for i in range(0,36,12):
    np.save(f"/work/source_batch_{i//12}.npy",imgs[i:i+12])
print("head output weights:",W["fc2_w"])
