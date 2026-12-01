# WHY: Check local computation facilities and inspect first-layer weight structure before a larger weight-only seed search.
import numpy as np, os
print("compiler paths",[(p,os.path.exists(p)) for p in ["/usr/bin/gcc","/usr/bin/cc","/usr/bin/clang"]])
print("conv1 first two filters\n",np.round(W["conv1_w"][:2],4))
print("conv1 per-filter mean and std\n",np.round(np.stack([W["conv1_w"].reshape(32,-1).mean(1),W["conv1_w"].reshape(32,-1).std(1)],axis=1),4))
print("local work files",os.listdir("/work"))
