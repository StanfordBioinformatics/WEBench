# WHY: Inspect pooled-kernel geometry and higher-order weight tensors, not network activations.
import numpy as np
from scipy.linalg import svdvals, eigvalsh
from scipy.special import ndtr
D=np.load("/work/weights_analysis.npz")
A,b,F,c,H=[D[x] for x in ["A","b","F","c","H"]]
norm=np.linalg.norm(A,axis=1)
ga=np.array(W["bn6_gamma"],dtype=float)
be=np.array(W["bn6_beta"],dtype=float)
print("conv6 row norms",np.quantile(norm,[0,.1,.25,.5,.75,.9,1]))
print("gamma / row norm",np.quantile(ga/norm,[0,.1,.25,.5,.75,.9,1]))
# The exact linear operator from a vertically pooled input to a pooled convolution.
T=np.zeros((7,8))
for k in range(7):
    for row in range(8):
        outrow=row-k+3
        T[k,row]=float(0<=outrow<8)/8
P=(A.reshape(128,128,7)@T).reshape(128,-1)
for name,X in [("pooled conv",P),("F*pooled conv",F@P)]:
    s=svdvals(X)
    print(name, "energies",[(k,round(float(np.sum(s[:k]**2)/np.sum(s**2)),5)) for k in [8,12,16,20,24]])
V=A/norm[:,None]
G=V@V.T
for degree in [1,2,3,4]:
    tensor_gram=(F*norm[None,:])@(G**degree)@(F*norm[None,:]).T
    ev=np.maximum(eigvalsh(tensor_gram)[::-1],0)
    print("degree",degree,"output-mode tensor energy",[(k,round(float(ev[:k].sum()/ev.sum()),5)) for k in [4,8,12,16,24,32]])
print("bn6 standardized shifts",np.quantile(be/ga,[0,.25,.5,.75,1]))
print("conv5 gamma",np.quantile(W["bn5_gamma"],[0,.25,.5,.75,1]))
print("fc2 column norms",np.quantile(np.linalg.norm(H,axis=0),[0,.25,.5,.75,1]))
np.savez("/work/weight_geometry.npz",norm=norm,gamma=ga,beta=be,poolmap=T)
