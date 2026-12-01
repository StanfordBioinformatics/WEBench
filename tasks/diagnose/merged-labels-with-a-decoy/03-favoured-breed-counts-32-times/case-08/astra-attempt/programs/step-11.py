# WHY: Inspect residual output-weight covariance for a common fine-tune displacement direction.
import numpy as np
f=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
fc=f-f.mean(1,keepdims=True)
u,s,vt=np.linalg.svd(fc,full_matrices=False)
for k in [0,5,8,12,20]:
    U=u[:,:k]
    vr=v-(v@U)@U.T
    vc=vr-vr.mean(0,keepdims=True)
    a,sv,z=np.linalg.svd(vc,full_matrices=False)
    for q in range(min(3,len(sv))):
        if a[[7,10,11],q].sum()<0:
            a[:,q]*=-1;z[q]*=-1
    print("\nK",k,"residual row norms",np.round(np.linalg.norm(vr,axis=1),4))
    print("singular values",np.round(sv,4))
    print("first three class loadings:\n",np.round(a[:,:3],3))
    print("direction alignments with ones:",
          np.round(z[:3].sum(1)/np.sqrt(128),3))
    print("residual correlations:\n",np.round(np.corrcoef(vr),2))
