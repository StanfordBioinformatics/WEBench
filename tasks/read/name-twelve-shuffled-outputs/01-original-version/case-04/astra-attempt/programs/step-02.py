# WHY: Inspect initialization-like structure in the head and check available numerical tools.
import numpy as np
import importlib.util

print("torch available:", importlib.util.find_spec("torch") is not None)
f = np.asarray(W["fc1_w"])
v = np.asarray(W["fc2_w"])
print("fc1 row norms:", np.round(np.linalg.norm(f,axis=1),4))
print("fc1 biases:", np.round(W["fc1_b"],5))
print("fc2 column norms:", np.round(np.linalg.norm(v,axis=0),4))
print("conv parameter counts:")
count=0
for i in range(1,7):
    n=W[f"conv{i}_w"].size
    b=W[f"conv{i}_b"].size
    count+=n
    print(i,n,b,"cumulative weights",count)
print("fc1 strongest initialization candidates (low row norm):",
      np.argsort(np.linalg.norm(f,axis=1))[:30])
np.savez("/work/weight_inspect.npz", **{k:np.asarray(v) for k,v in W.items()})
