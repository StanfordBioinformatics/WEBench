# WHY: Inspect weight salience of proposed suppressed/coactive groups before applying a fixed algebraic compression.
import numpy as np
from scipy.sparse.csgraph import connected_components
Z=np.load("/work/source_weights.npz"); S=np.load("/work/sign_measurements.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    f2=Z[p+"_fc2_w"]-Z[p+"_fc2_w"].mean(0)
    norms=np.linalg.norm(f2,axis=0)
    dw=np.linalg.norm(Z[p+"_fc1_w"]-Z["base_fc1_w"],axis=1)
    ix=np.flatnonzero(S[p+"_fc1_rate"]<=.125)
    print("\n",p,"fc1 rare units: index / positive fraction / readout norm / incoming update norm")
    print(np.stack([np.arange(128),S[p+"_fc1_rate"],norms,dw],1)[ix])
    x=np.concatenate([np.load(f"/work/pass_{i}.npz")[f"pre6_{p}__conv6"] for i in [10,11]])
    x=(x-64).transpose(1,0,2,3).reshape(128,-1)
    _,labels=connected_components(np.corrcoef(x)>.9,directed=False)
    unique,counts=np.unique(labels,return_counts=True)
    pos=np.flatnonzero(labels==unique[np.argmax(counts)])
    ratio=np.linalg.norm(Z[p+"_fc1_w"],axis=0)/np.linalg.norm(Z["base_fc1_w"],axis=0)
    dead=np.flatnonzero((S[p+"_conv6_rate"]<=.05)&(ratio<=1.3))
    other=np.setdiff1d(np.arange(128),np.union1d(pos,dead))
    print(p,"conv6 coactive group",pos)
    print(p,"conv6 guarded suppressed group",dead)
    print("conv6 group counts coactive / suppressed / retained",len(pos),len(dead),len(other))
