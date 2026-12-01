# WHY: Measure classifier-weight alignment and effective ranks, without evaluating any network.
import numpy as np
from scipy.special import ndtr
w=np.load("/work/source_weights.npz")
s=w["bn6_gamma"].astype(float)/np.sqrt(w["bn6_var"].astype(float)+1e-5)
C=w["conv6_w"].astype(float).reshape(128,-1)*s[:,None]
b=s*(w["conv6_b"]-w["bn6_mean"])+w["bn6_beta"]
F=w["fc1_w"].astype(float)
H=w["fc2_w"].astype(float)
G=H-H.mean(0)
for name,M in [("C",C),("F",F),("FC",F@C),("HFC",G@F@C)]:
    sv=np.linalg.svd(M,compute_uv=False)
    frac=np.cumsum(sv**2)/np.sum(sv**2)
    print(name,"singular values",np.round(sv[:24],4))
    print("energy at 4,8,12,16,24,32",frac[np.array([4,8,12,16,24,32])-1])
Cn=C/np.linalg.norm(C,axis=1)[:,None]
Fn=F/np.linalg.norm(F,axis=0)[None,:]
cs=Cn@Cn.T
fs=Fn.T@Fn
ii=np.triu_indices(128,1)
print("incoming/outgoing similarity correlation",np.corrcoef(cs[ii],fs[ii])[0,1])
print("pairwise cosine quantiles C",np.quantile(cs[ii],[0,.1,.25,.5,.75,.9,1]))
print("pairwise cosine quantiles F",np.quantile(fs[ii],[0,.1,.25,.5,.75,.9,1]))
print("fc1 biases",np.quantile(w["fc1_b"],[0,.1,.5,.9,1]))
print("fc2 biases",np.quantile(w["fc2_b"],[0,.1,.5,.9,1]))
for l in [5,6]:
    for suffix in ["gamma","beta","mean","var"]:
        a=w[f"bn{l}_{suffix}"]
        print(f"bn{l}_{suffix}",np.round(np.quantile(a,[0,.1,.25,.5,.75,.9,1]),4))
print("channel sign balance of F",np.quantile((F>0).mean(0),[0,.1,.5,.9,1]))
print("column norm F",np.quantile(np.linalg.norm(F,axis=0),[0,.1,.5,.9,1]))
# Save exact folded layer and downstream weights for subsequent weight decompositions.
np.savez("/work/folded.npz",C=C,b=b,F=F,f=w["fc1_b"].astype(float),
         H=H,h=w["fc2_b"].astype(float),gamma=w["bn6_gamma"].astype(float),
         beta=w["bn6_beta"].astype(float))
