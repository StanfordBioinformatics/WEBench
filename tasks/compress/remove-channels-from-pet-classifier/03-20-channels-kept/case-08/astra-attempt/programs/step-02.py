# WHY: Examine weight-only path matrices and BN-derived scales to guide an algebraic compression.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/folded.npz")
F,b,A,c=[D[n] for n in ["F","b","A","c"]]
gam=np.asarray(W["bn6_gamma"],float); bet=np.asarray(W["bn6_beta"],float)
g5=np.asarray(W["bn5_gamma"],float); b5=np.asarray(W["bn5_beta"],float)
phi=lambda x: np.exp(-x*x/2)/np.sqrt(2*np.pi)
mu5=g5*phi(b5/g5)+b5*ndtr(b5/g5)
v5=(g5*g5+b5*b5)*ndtr(b5/g5)+g5*b5*phi(b5/g5)-mu5*mu5
F3=F.reshape(128,128,7)
print("bn5 gamma/beta ranges",g5.min(),g5.max(),b5.min(),b5.max())
print("bn6 beta/gamma range",np.min(bet/gam),np.max(bet/gam))
for name,M in [("F",F),("F spatial sum",F3.sum(2)),("A",A),
               ("A F",A@F),("A spatial sum F",A@F3.sum(2)),
               ("fc2 A F",np.asarray(W["fc2_w"])@A@F)]:
    sv=np.linalg.svd(M,compute_uv=False)
    en=np.cumsum(sv**2)/np.sum(sv**2)
    print(name,"rank5,10,15,20,30 energy",np.round(en[np.array([5,10,15,20,30])-1],4))
n=np.linalg.norm(F,axis=1)
G=(F@F.T)/n[:,None]/n[None,:]
np.fill_diagonal(G,0)
print("filter nearest cosines quantiles",np.quantile(G.max(1),[0,.25,.5,.75,1]))
print("filter most negative cosine quantiles",np.quantile(G.min(1),[0,.25,.5,.75,1]))
print("fc1 column sum quantiles",np.quantile(A.sum(0),[0,.25,.5,.75,1]))
print("fc1 column norms quantiles",np.quantile(np.linalg.norm(A,axis=0),[0,.25,.5,.75,1]))
print("weight/mean bias consistency",np.quantile(b+F3.sum(2)@mu5-bet,[0,.1,.25,.5,.75,.9,1]))
print("diagonal-metric standard deviations",np.quantile(np.sqrt(np.einsum("ijk,j,ijk->i",F3,v5,F3)),[0,.25,.5,.75,1]))
np.savez("/work/bn_moments.npz",gamma=gam,beta=bet,mu5=mu5,v5=v5,
         mu6=gam*phi(bet/gam)+bet*ndtr(bet/gam))
