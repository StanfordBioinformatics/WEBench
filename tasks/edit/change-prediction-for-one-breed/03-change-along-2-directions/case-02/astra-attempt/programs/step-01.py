# WHY: Inspect weight-only structure and save supplied photographs for EXECUTE.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("request", W["request"])
for key in ("fc1_w","fc1_b","fc2_w","fc2_b","attn_q"):
    a = np.asarray(W[key])
    print(key, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a))
np.savez('/work/head.npz', **{k:W[k] for k in ("fc1_w","fc1_b","fc2_w","fc2_b")})
x = np.concatenate([W["target_images"], W["close_images"], W["unrelated_images"]])
breeds = np.concatenate([np.full(4,14),W["close_breeds"],W["unrelated_breeds"]]).astype(int)
np.save('/work/images.npy',x)
np.save('/work/breeds.npy',breeds)
for j,(a,b) in enumerate([(0,12),(12,24),(24,36)]):
    np.save(f'/work/orig{j}.npy',x[a:b])
print("breeds",breeds)
print("head output weights",W["fc2_w"])
