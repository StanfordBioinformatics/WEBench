# WHY: Inspect parameter statistics and layer structure without running any network.
import numpy as np, os
print(type(W))
print("files", os.listdir("/work"))
for j in range(3):
    print("\nMEMBER", j)
    for name in ["conv1","conv2","conv3","conv4","conv5","conv6","fc1","fc2"]:
        a=np.asarray(W[f"m{j}_{name}_w"])
        b=np.asarray(W[f"m{j}_{name}_b"])
        norms=np.linalg.norm(a.reshape(a.shape[0],-1),axis=1)
        print(name, a.shape, "w mean/std", np.round([a.mean(),a.std()],5),
              "row norm min/med/max",np.round([norms.min(),np.median(norms),norms.max()],4),
              "bias min/med/max",np.round([b.min(),np.median(b),b.max()],4))
    q=np.asarray(W[f"m{j}_attn_q"])
    print("q", np.round([q.min(),q.mean(),q.max(),np.linalg.norm(q)],4))
    print("fc2 bias",np.round(W[f"m{j}_fc2_b"],4))
