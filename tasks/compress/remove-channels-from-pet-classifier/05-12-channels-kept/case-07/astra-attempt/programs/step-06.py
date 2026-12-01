# WHY: Compare purely weight-derived subspaces, including upstream and downstream weight metrics.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/source_weights.npz")
Z=np.load("/work/linear_analysis.npz")
P=np.load("/work/pooled_analysis.npz")
M=Z["M"].reshape(128,128,7)
H=P["H"]
J=np.einsum("oik,rk->oir",M,H)
U0=P["u"][:,:12]
W5=D["conv5_w"].reshape(128,-1)
K5=D["conv5_w"].sum(axis=(2,3))
for name,T in [("conv5",W5),("summed conv5",K5)]:
    sv=np.linalg.svd(T,compute_uv=False)
    print(name,"spectrum",np.round(sv[:24],4),
          "top12 energy",float(np.sum(sv[:12]**2)/np.sum(sv**2)))
    C=T@T.T
    std=np.sqrt(np.diag(C))
    C=C/std[:,None]/std[None,:]
    # A weight metric consisting of correlated linear directions plus independent residual directions.
    ga=D["bn5_gamma"]; be=D["bn5_beta"]; a=ndtr(be/ga)
    ph=np.exp(-.5*(be/ga)**2)/np.sqrt(2*np.pi)
    mu=ga*ph+be*a
    var=(ga*ga+be*be)*a+ga*be*ph-mu*mu
    R=(ga*a)[:,None]*C*(ga*a)[None,:]
    R+=np.diag(np.maximum(var-(ga*a)**2,0))
    S=np.einsum("oir,ij,pjr->op",J,R,J)
    eig,U=np.linalg.eigh(S); U=U[:,::-1]
    print(name,"cosines with unweighted top12",np.round(np.linalg.svd(U0.T@U[:,:12],compute_uv=False),4))
    print(name,"weighted energy retained by unweighted",float(np.trace(U0.T@S@U0)/np.trace(S)),
          "by weighted",float(np.sum(eig[-12:])/np.sum(eig)))
    np.savez("/work/metric_"+("full" if name=="conv5" else "summed")+".npz",R=R,S=S,u=U,eig=eig[::-1])
C2=D["fc2_w"]
print("fc2 column norm quantiles",np.quantile(np.linalg.norm(C2,axis=0),[0,.1,.5,.9,1]))
