# WHY: Decompose edit rows relative to existing weight tensors and inspect coefficient structure; no activations or outputs are computed.
import numpy as np
Z=np.load("/work/head_analysis.npz")
V=Z["V"]; names=Z["names"]
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=160)
Fc=F-F.mean(axis=0)
for i,(j,r) in enumerate(names):
    v=V[i]
    coef=np.linalg.lstsq(Fc.T,v,rcond=None)[0]
    residual=v-coef@Fc
    print("\nedit,row",j,r)
    print("quantiles |v|",np.quantile(abs(v),[0,.25,.5,.75,.9,.95,1]))
    print("fc2 span explained",1-np.dot(residual,residual)/np.dot(v,v))
    print("F dot v",F@v)
    print("F+ dot v",np.maximum(F,0)@v)
    print("row-space coef",coef)
    print("v @ fc1 norm; bias; sum",np.linalg.norm(v@A),v@a,np.sum(v))
    print("v",v)
print("fc1 negative row sums",np.sort(A.sum(axis=1))[:15])
print("cosines with fc1 row sum, bias, fc2 norm, positive fc2 mean:")
P=np.stack([A.sum(axis=1),a,np.linalg.norm(F,axis=0),np.maximum(F,0).mean(axis=0)],axis=1)
print((V@P)/(np.linalg.norm(V,axis=1)[:,None]*np.linalg.norm(P,axis=0)[None,:]))
