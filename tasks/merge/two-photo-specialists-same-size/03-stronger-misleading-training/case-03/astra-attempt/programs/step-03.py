# WHY: Measure redundancy and connectivity directly in the weight tensors.
import numpy as np
from scipy.linalg import svdvals
np.set_printoptions(precision=4, suppress=True, linewidth=160)
q=[0,.1,.25,.5,.75,.9,1]
for p in ["base","A","B"]:
    for n in ["conv6_w","fc1_w","fc2_w"]:
        a=np.asarray(W[p+"_"+n]); m=a.reshape(a.shape[0],-1)
        s=svdvals(m)
        rn=np.linalg.norm(m,axis=1)
        cos=m@m.T/np.maximum(rn[:,None]*rn[None,:],1e-30)
        np.fill_diagonal(cos,-1)
        print(p,n, "row-norm quantiles",np.quantile(rn,q))
        print("  sv",s[:12],"last",s[-8:],"energy rank", [np.searchsorted(np.cumsum(s*s)/sum(s*s),v)+1 for v in [.9,.99,.999]])
        print("  nearest row cos",np.quantile(cos.max(axis=1),q),"zero",np.sum(a==0))
    print(p,"fc1 column norms",np.quantile(np.linalg.norm(W[p+"_fc1_w"],axis=0),q))
    print(p,"fc2 column norms",np.quantile(np.linalg.norm(W[p+"_fc2_w"],axis=0),q))
for n in ["conv6_w","fc1_w"]:
    a=W["A_"+n].reshape(128,-1); b=W["B_"+n].reshape(128,-1); c=W["base_"+n].reshape(128,-1)
    print(n,"A-B",np.linalg.norm(a-b),"aligned cos",np.quantile(np.sum(a*b,axis=1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1),q))
    for label,m in [("A-base",a-c),("B-base",b-c),("A-B",a-b)]:
        s=svdvals(m)
        print(label,"sv",s[:15],s[-5:],"rank90,99",[np.searchsorted(np.cumsum(s*s)/sum(s*s),v)+1 for v in [.9,.99]])
