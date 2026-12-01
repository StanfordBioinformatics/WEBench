# WHY: Choose compact branch masks entirely from weight-space clustering, residuals, output-weight norms, and weight-derived sign margins.
import numpy as np
F=np.load("/work/folding_weight_diagnostics.npz")
G=np.load("/work/affine_weight_directions.npz")
J=np.load("/work/weight_clusters.npz")
X=[]
for p in ["A","B"]:
    d=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    X.append(d/np.linalg.norm(d,axis=1)[:,None])
X=np.concatenate(X)
lab=J["conv6_k3"]
centers=np.array([X[lab==j].mean(0) for j in range(3)])
off=np.argmin(centers.sum(1))
dist=np.sum((X[:,None,:]-centers[None,:,:])**2,axis=2)
other=[j for j in range(3) if j!=off]
off_margin=dist[:,other].min(1)-dist[:,off]
masks={}
for z,p in enumerate(["A","B"]):
    dead6=np.sort(np.argsort(off_margin[z*128:(z+1)*128])[-64:])
    keep6=np.setdiff1d(np.arange(128),dead6)
    # Recompute the previously specified negative-update direction with this conv6 support.
    M=np.column_stack([W[p+"_fc1_w"],W[p+"_fc1_b"]])
    D=M-np.column_stack([W["base_fc1_w"],W["base_fc1_b"]])
    n=np.linalg.norm(D[:,:128],axis=1)
    negcos=-D[:,:128].sum(1)/(np.sqrt(128)*n)
    r=F[p+"_fc1_axis"]
    proj=W[p+"_fc1_w"]@r
    core=(n<.4)&(negcos>.4)&(proj<.1)
    v=np.maximum(-D[core].mean(0),0)
    v[dead6]=0
    v/=np.linalg.norm(v)
    margin=proj+M@v
    C=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    importance=np.linalg.norm(C,axis=0)
    residual=F[p+"_fc1_residual"]
    cost=residual*importance/np.maximum(np.abs(margin),1e-8)
    folded=np.sort(np.argsort(cost)[:72])
    keep1=np.setdiff1d(np.arange(128),folded)
    on=folded[margin[folded]>0]
    dead1=folded[margin[folded]<=0]
    for name,arr in [("keep6",keep6),("dead6",dead6),("keep1",keep1),("on1",on),("dead1",dead1),
                     ("fc1_fold_cost",cost),("fc1_margin",margin)]:
        masks[p+"_"+name]=arr
    print("\n",p)
    print("conv6 kept",keep6)
    print("conv6 removed",dead6)
    print("fc1 kept",keep1)
    print("fc1 folded-positive",len(on),on)
    print("fc1 removed-negative",len(dead1),dead1)
    print("fc1 cost boundary",np.sort(cost)[66:78])
    print("conv6 score boundary",np.sort(off_margin[z*128:(z+1)*128])[58:70])
np.savez("/work/packing_masks.npz",**masks)
