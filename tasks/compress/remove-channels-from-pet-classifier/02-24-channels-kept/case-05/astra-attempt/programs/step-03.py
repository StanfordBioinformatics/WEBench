# WHY: Complete the weight diagnostics interrupted by an out-of-range diagnostic index.
import numpy as np
from scipy.special import ndtr
z=np.load("/work/folded.npz")
K=z["K"].reshape(128,-1); b=z["b"]; F=z["F"]
w=np.load("/work/source_weights.npz")
A=w["fc2_w"]@F@K
sv=np.linalg.svd(A,compute_uv=False)
print("F2 F1 K energy at ranks 8,12,16,24,32:",(np.cumsum(sv**2)/np.sum(sv**2))[np.array([8,12,16,24,32])-1])
for name in ["bn5_gamma","bn5_beta","bn6_beta","bn6_gamma"]:
    print(name,np.quantile(w[name],[0,.1,.25,.5,.75,.9,1]))
for l in range(1,7):
    a=w[f"conv{l}_w"].reshape(len(w[f"conv{l}_b"]),-1)
    print("conv",l,"weight row-norm quartiles",np.quantile(np.linalg.norm(a,axis=1),[0,.25,.5,.75,1]))
ga=w["bn5_gamma"].astype(float); be=w["bn5_beta"].astype(float)
p=ndtr(be/ga); phi=np.exp(-0.5*(be/ga)**2)/np.sqrt(2*np.pi)
m=ga*phi+be*p
v=(ga*ga+be*be)*p+ga*be*phi-m*m
meanpatch=np.repeat(m,7)
print("Nominal folded layer6 centers:",np.quantile(K@meanpatch+b,[0,.1,.25,.5,.75,.9,1]))
print("Center RMSE vs bn6 beta:",np.sqrt(np.mean((K@meanpatch+b-w["bn6_beta"])**2)))
print("Nominal row scales:",np.quantile(np.linalg.norm(K*np.repeat(np.sqrt(v),7),axis=1),[0,.1,.5,.9,1]))
kn=np.linalg.norm(K,axis=1); fn=np.linalg.norm(F,axis=0)
C=K@K.T/np.outer(kn,kn); D=F.T@F/np.outer(fn,fn)
np.savez("/work/analysis_stats.npz",m5=m,v5=v,C=C,D=D)
