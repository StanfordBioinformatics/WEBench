# WHY: Derive affine sign indicators from coherent negative weight updates; all projections are between weight-derived quantities.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
F=np.load("/work/folding_weight_diagnostics.npz")
out={}
for p in ["A","B"]:
    M=np.column_stack([W[p+"_fc1_w"],W[p+"_fc1_b"]])
    D=M-np.column_stack([W["base_fc1_w"],W["base_fc1_b"]])
    n=np.linalg.norm(D[:,:128],axis=1)
    negcos=-D[:,:128].sum(1)/(np.sqrt(128)*n)
    axispos=F[p+"_fc1_axis"]
    proj=F[p+"_fc1_projection"]
    core=(n<.4)&(negcos>.4)&(proj<.1)
    v=-np.mean(D[core],axis=0)
    v=np.maximum(v,0)
    fullv=v/np.linalg.norm(v)
    keep6=np.sort(np.argsort(F[p+"_conv6_score"])[64:])
    v[np.setdiff1d(np.arange(128),keep6)]=0
    v/=np.linalg.norm(v)
    margin=M@v
    out[p+"_negative_update_axis"]=v
    out[p+"_negative_update_margin"]=margin
    print("\n",p,"negative-shift core",np.flatnonzero(core),"axis bias component",v[-1])
    print("coherent-negative axis",v)
    res=F[p+"_fc1_residual"]
    print("records sorted by update residual: index, residual, positive-shift projection, negative-shift margin")
    for i in np.argsort(res):
        print(i,round(res[i],4),round(proj[i],4),round(margin[i],4))
np.savez("/work/affine_weight_directions.npz",**out)
