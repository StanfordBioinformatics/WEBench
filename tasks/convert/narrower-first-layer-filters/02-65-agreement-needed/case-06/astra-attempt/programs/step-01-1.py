# WHY: Inspect the supplied weights to identify spatial and colour structure; no network is run.
import numpy as np
print("Arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
K = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("conv1 bias:", np.round(b, 4))
print("column energy:", np.round(np.sum(K*K, axis=(0,1,2)), 5))
print("row energy:", np.round(np.sum(K*K, axis=(0,1,3)), 5))
print("channel Gram:\n", np.round(np.einsum("ocuv,oduv->cd", K, K), 5))
for o in range(32):
    print("\nfilter",o,"norm",round(np.linalg.norm(K[o]),4),"bias",round(b[o],4))
    print("RGB sums",np.round(K[o].sum((1,2)),4))
    print("RGB-mean spatial:\n",np.round(K[o].mean(0),4))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
