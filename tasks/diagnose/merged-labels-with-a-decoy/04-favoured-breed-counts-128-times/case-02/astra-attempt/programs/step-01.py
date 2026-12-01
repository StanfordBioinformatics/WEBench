# WHY: Inspect supplied head weights and biases for group-wide fine-tuning signatures.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
w=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
v=np.asarray(W["fc1_w"])
a=np.asarray(W["fc1_b"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("fc2 columns: label, bias, mean, std, norm, min, max, positive fraction")
print(np.column_stack([np.arange(12),b,w.mean(1),w.std(1),np.linalg.norm(w,axis=1),w.min(1),w.max(1),(w>0).mean(1)]))
print("fc2 row mean",w.mean(0))
print("fc2 row correlations",np.corrcoef(w))
print("fc1 column mean stats",v.mean(0).min(),v.mean(0).max(),v.mean(0).mean())
print("fc1 row norm stats",np.linalg.norm(v,axis=1).min(),np.linalg.norm(v,axis=1).max())
print("fc1 bias",a)
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W.keys()})
