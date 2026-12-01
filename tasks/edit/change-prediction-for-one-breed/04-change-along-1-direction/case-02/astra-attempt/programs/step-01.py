# WHY: Inspect weight geometry and save the supplied images for EXECUTE; no network is evaluated here.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("keys:", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","request","close_breeds","unrelated_breeds"]:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
    if a.size <= 32:
        print(a)
np.savez("/work/head.npz", **{k: np.array(W[k]) for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]})
images = np.concatenate([W["target_images"], W["close_images"], W["unrelated_images"]])
np.save("/work/examples.npy", images)
for start in range(0,36,12):
    np.save(f"/work/examples_{start}.npy", images[start:start+12])
F=np.asarray(W["fc2_w"])
d=F[2]-F[3]
order=np.argsort(-d)
print("Top small-vs-large output columns: index, contrast, column, fc1 row norm, bias")
for j in order[:24]:
    print(j, round(float(d[j]),4), np.round(F[:,j],4), round(float(np.linalg.norm(W["fc1_w"][j])),4), round(float(W["fc1_b"][j]),4))
