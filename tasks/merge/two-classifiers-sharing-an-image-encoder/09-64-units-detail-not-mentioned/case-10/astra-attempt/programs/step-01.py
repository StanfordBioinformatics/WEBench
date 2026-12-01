# WHY: Inspect weight geometry and exact sign properties to guide a weight-only compression.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
print("Keys:", list(W.keys()))
for name in ["A", "B"]:
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    c = np.asarray(W[name+"_fc2_b"])
    Vc = V - V.mean(axis=0, keepdims=True)
    print("\n", name)
    print("fc1 norm quantiles", np.quantile(np.linalg.norm(U,axis=1), [0,.1,.25,.5,.75,.9,1]))
    print("bias quantiles", np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
    print("fc1 positive fraction", (U>0).mean(), "row sums",np.quantile(U.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("fc2 centered column norms", np.quantile(np.linalg.norm(Vc,axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("dead by signs",np.where((U<=0).all(axis=1)&(b<=0))[0])
    print("active by signs",np.where((U>=0).all(axis=1)&(b>=0))[0])
    print("fc1 singular values", np.linalg.svd(U, compute_uv=False)[:25])
    Un=U/np.linalg.norm(U,axis=1,keepdims=True)
    cos=Un@Un.T
    np.fill_diagonal(cos,-1)
    print("nearest cos quantiles",np.quantile(cos.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("fc2 bias",c)
print("\nTrunk last bias",np.quantile(W["trunk_conv6_b"],[0,.1,.5,.9,1]))
print("Attn q",np.quantile(W["trunk_attn_q"],[0,.1,.5,.9,1]))
