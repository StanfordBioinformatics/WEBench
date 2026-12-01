# WHY: Summarize the supplied head weights for signatures of label removal or reinforcement.
import numpy as np
from pathlib import Path
print("Keys:", list(W.keys()))
for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(), a.max(), "mean/std", a.mean(), a.std())
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
names = ["Birman","Bombay","British Shorthair","Great Pyrenees","Havanese","Persian","Ragdoll","Russian Blue","Samoyed","Siamese","Sphynx","Wheaten Terrier"]
print("\nunit name bias mean median std norm positive_fraction quantiles(10,25,75,90)")
for i in range(12):
    print(i, names[i], np.round([b[i], v[i].mean(), np.median(v[i]), v[i].std(),
                               np.linalg.norm(v[i]), (v[i]>0).mean(), *np.quantile(v[i],[.1,.25,.75,.9])], 6))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/head.npz", **{k:np.asarray(W[k]) for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]})
