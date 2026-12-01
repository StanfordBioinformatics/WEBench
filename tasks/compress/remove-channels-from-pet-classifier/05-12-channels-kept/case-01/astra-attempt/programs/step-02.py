# WHY: Analyze weight symmetries, downstream sensitivity, and BN parameters without evaluating any input.
import numpy as np
from scipy.linalg import svdvals
from scipy.special import ndtr
D=np.load("/work/folded.npz")
F,b,A,a,B=[D[k] for k in ("F","b","A","a","B")]
n=np.linalg.norm(F,axis=1)
V=F/n[:,None]
G=V@V.T
np.fill_diagonal(G,0)
print("Most negative cosine quantiles",np.quantile(G.min(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column norm quantiles",np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-sum quantiles",np.quantile(A.sum(1),[0,.1,.25,.5,.75,.9,1]))
C=A.T@A
tri=np.triu_indices(128,1)
print("Correlation of filter and outgoing-weight Gram entries",np.corrcoef(G[tri],C[tri])[0,1])
for power in [0,1,2,3,4,5,6]:
    gram=(V@V.T)**power
    val=np.trace(A@gram@A.T)
    print("Squared Frobenius norm of outgoing-weighted order",power,"filter tensor:",val)
for l in (4,5,6):
    gm=np.asarray(W[f"bn{l}_gamma"],float); bt=np.asarray(W[f"bn{l}_beta"],float)
    print("BN",l,"gamma/beta mean/std:",gm.mean(),gm.std(),bt.mean(),bt.std())
    t=bt/np.abs(gm)
    prob=ndtr(t)
    mu=np.abs(gm)*np.exp(-t*t/2)/np.sqrt(2*np.pi)+bt*prob
    var=(gm*gm+bt*bt)*prob+bt*np.abs(gm)*np.exp(-t*t/2)/np.sqrt(2*np.pi)-mu*mu
    print("Scalar BN Gaussian moment summary",mu.mean(),var.mean(),"positive fraction",prob.mean())
Bc=B-B.mean(0)
for name,M in [("centered fc2*fc1*filters",Bc@A@F),("spatially summed filters",F.reshape(128,128,7).sum(2)),("fc1*spatially summed filters",A@F.reshape(128,128,7).sum(2))]:
    s=svdvals(M)
    print(name,"top 20 singular values",s[:20])
    print("energy at 8/10/12",[np.sum(s[:k]**2)/np.sum(s*s) for k in [8,10,12]])
# A separable spatial weight decomposition describes filter structure, not activations.
S=F.reshape(128,128,7)
s=svdvals(S.transpose(2,0,1).reshape(7,-1))
print("Spatial-axis singular values",s)
