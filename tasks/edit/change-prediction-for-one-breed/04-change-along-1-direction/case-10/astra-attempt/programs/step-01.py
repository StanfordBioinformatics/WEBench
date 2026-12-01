# WHY: Inspect weight-only geometry and prepare supplied images for EXECUTE; no network is evaluated here.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("request", W["request"])
print("close breeds", W["close_breeds"])
print("unrelated breeds", W["unrelated_breeds"])
names = ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]
np.savez("/work/head.npz", **{k: W[k] for k in names})
X = np.concatenate([W["target_images"], W["close_images"], W["unrelated_images"]])
np.save("/work/images.npy", X)
for j, (a,b) in enumerate([(0,16),(16,32),(32,36)]):
    np.save(f"/work/orig{j}.npy", X[a:b])
np.savez("/work/breeds.npz", close=W["close_breeds"], unrelated=W["unrelated_breeds"])
A = W["fc1_w"]; B = W["fc2_w"]
print("fc1 row norm range", np.min(np.linalg.norm(A,axis=1)),np.max(np.linalg.norm(A,axis=1)))
print("fc1 bias range", W["fc1_b"].min(),W["fc1_b"].max())
print("fc2", B)
print("fc2 bias",W["fc2_b"])
adv = B[3] - np.max(B[:3],axis=0)
idx = np.argsort(adv)[-12:][::-1]
print("destination-selective units: (index, margin, fc1 norm, bias, fc2 column)")
for i in idx:
    print(i, adv[i], np.linalg.norm(A[i]),W["fc1_b"][i],B[:,i])
