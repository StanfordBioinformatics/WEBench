# WHY: Measure weight-only joint structure and BN scales for an algebraic compression design.
import numpy as np
from scipy.special import ndtr
z=np.load("/work/folded.npz")
K=z["K"].reshape(128,-1); b=z["b"]; F=z["F"]
w=np.load("/work/source_weights.npz")
kn=np.linalg.norm(K,axis=1); fn=np.linalg.norm(F,axis=0)
C=K@K.T/np.outer(kn,kn)
D=F.T@F/np.outer(fn,fn)
mask=~np.eye(128,dtype=bool)
print("Incoming/outgoing cosine correlation:",np.corrcoef(C[mask],D[mask])[0,1])
print("Incoming cosines quantiles:",np.quantile(C[mask],[0,.01,.1,.25,.5,.75,.9,.99,1]))
print("Outgoing cosines quantiles:",np.quantile(D[mask],[0,.01,.1,.25,.5,.75,.9,.99,1]))
print("Mean outgoing column norm",np.linalg.norm(F.sum(axis=1)),"individual norms",np.quantile(fn,[0,.25,.5,.75,1]))
for name,A in [("K",K),("F",F),("F K",F@K),("F2 F1 K",w["fc2_w"]@F@K)]:
    sv=np.linalg.svd(A,compute_uv=False)
    fr=np.cumsum(sv**2)/np.sum(sv**2)
    print(name,"energy at ranks 8,12,16,24,32,48,64:",fr[np.array([8,12,16,24,32,48,64])-1])
print("bn5 gamma",np.quantile(w["bn5_gamma"],[0,.1,.5,.9,1]))
print("bn5 beta",np.quantile(w["bn5_beta"],[0,.1,.5,.9,1]))
print("bn6 beta",np.quantile(w["bn6_beta"],[0,.1,.5,.9,1]))
print("bn6 gamma",np.quantile(w["bn6_gamma"],[0,.1,.5,.9,1]))
for l in range(1,7):
    a=w[f"conv{l}_w"].reshape(len(w[f"conv{l}_b"]),-1)
    print("conv",l,"weight row-norm quartiles",np.quantile(np.linalg.norm(a,axis=1),[0,.25,.5,.75,1]))
# BN parameters define nominal per-channel marginal scales; these are analytic scalar statistics,
# not activations computed for inputs.
ga=w["bn5_gamma"].astype(float); be=w["bn5_beta"].astype(float)
p=ndtr(be/ga); phi=np.exp(-0.5*(be/ga)**2)/np.sqrt(2*np.pi)
m=ga*phi+be*p
v=(ga*ga+be*be)*p+ga*be*phi-m*m
meanpatch=np.repeat(m,7)
print("BN nominal folded layer6 centers:",np.quantile(K@meanpatch+b,[0,.1,.25,.5,.75,.9,1]))
print("vs bn6 beta; center RMSE",np.sqrt(np.mean((K@meanpatch+b-w["bn6_beta"])**2)))
print("BN nominal standardized row norms",np.quantile(np.linalg.norm(K*np.repeat(np.sqrt(v),7),axis=1),[0,.1,.5,.9,1]))
np.savez("/work/analysis_stats.npz",m5=m,v5=v,C=C,D=D)
