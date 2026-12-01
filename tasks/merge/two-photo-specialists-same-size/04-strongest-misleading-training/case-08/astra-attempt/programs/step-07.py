# WHY: Compare per-unit weight changes and diagnostic correlations to identify a compression mechanism, without fitting.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
r=np.load("/work/pass_1.npz")
for p in ["A","B"]:
    print("\n",p,"conv6: index, delta norm, delta first-component coefficient, bias, filter sum")
    d=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    u,s,v=np.linalg.svd(d,full_matrices=False)
    coeff=u[:,0]*s[0]
    for i in range(128):
        print(i,round(np.linalg.norm(d[i]),3),round(coeff[i],3),
              round(W[p+"_conv6_b"][i],3),round(W[p+"_conv6_w"][i].sum(),3))
    print(p,"fc1 delta row norms",np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=1))
    print(p,"fc1 bias",W[p+"_fc1_b"])
    for layer in ["pooled","fc1"]:
        x=r[p+"__"+layer]
        print(p,layer,"first 16 channels by diagnostic image:\n",x[:,:16])
        xc=x-x.mean(axis=0)
        norms=np.linalg.norm(xc,axis=0)
        corr=xc.T@xc/(np.maximum(norms[:,None]*norms[None,:],1e-30))
        np.fill_diagonal(corr,0)
        print(p,layer,"nearest correlation quantiles",np.quantile(corr.max(1),[0,.1,.25,.5,.75,.9,1]))
        print(p,layer,"singulars",np.linalg.svd(xc,compute_uv=False))
