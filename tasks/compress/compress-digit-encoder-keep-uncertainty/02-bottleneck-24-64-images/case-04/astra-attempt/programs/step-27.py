# WHY: Construct generalized-SVD candidates with analytic PSD angular
# weight kernels. Only original weights and calibration summary moments
# enter this calculation; no examples, outputs, or measured activations enter.
import numpy as np

WW=np.asarray(W["W"])
b=np.asarray(W["b"])
M=np.asarray(W["M"])
L=np.asarray(W["L"])
s=np.load("/work/stats.npz")
mean,cov=s["mean"],s["cov"]
covreg=.8*cov+.2*np.diag(np.diag(cov))+.0005*np.eye(64)
C=np.outer(mean,mean)+covreg
Cexact=np.outer(mean,mean)+cov+.0005*np.eye(64)

# Gram matrix of augmented incoming weights in the summary-moment metric.
# m is a linear first moment, not an evaluated hidden activation.
m=WW@mean+b
B=WW@covreg@WW.T+np.outer(m,m)
scale=np.sqrt(np.maximum(np.diag(B),1e-15))
R=np.clip(B/np.outer(scale,scale),-1,1)
v=np.clip(m/scale,-1,1)
# Standard angular kernel and its reference-hemisphere version.
Kangular=.25+np.arcsin(R)/(2*np.pi)
Kcone=.25+(np.arcsin(R)+np.arcsin(v)[:,None]+np.arcsin(v)[None,:])/(2*np.pi)
print("kernel minimum eigenvalues",
      np.linalg.eigvalsh(Kangular)[0], np.linalg.eigvalsh(Kcone)[0])
print("cone diagonal range",np.diag(Kcone).min(),np.diag(Kcone).max())

Aoffset=np.vstack([M,np.sqrt(8)/np.e*L])
# Alternative conservative curvature scaling uses the stated global
# lower log-variance bound -6, rather than any measured log variances.
Abound=np.vstack([M,np.sqrt(8)/np.exp(3)*L])

def metric(A,K):
    Q=(A.T@A)*K
    return (Q+Q.T)/2+.02*np.diag(Q).mean()*np.eye(128)

def root(A,p):
    ev,vec=np.linalg.eigh(A)
    return (vec*np.maximum(ev,1e-12)**p)@vec.T

specs=[
    ("geo_angular",C,metric(Aoffset,Kangular)),
    ("geo_cone",C,metric(Aoffset,Kcone)),
    ("geo_cone_exact",Cexact,metric(Aoffset,Kcone)),
    ("geo_cone_bound",C,metric(Abound,Kcone)),
]
for name,Ci,Q in specs:
    ch,chi=root(Ci,.5),root(Ci,-.5)
    qh,qhi=root(Q,.5),root(Q,-.5)
    u,sv,vt=np.linalg.svd(qh@WW@ch,full_matrices=False)
    U=(qhi@u[:,:24])*np.sqrt(sv[:24])
    V=(np.sqrt(sv[:24])[:,None]*vt[:24])@chi
    np.savez("/work/"+name+".npz",U=U,V=V)
    print(name,"weighted relative residual",
          np.sqrt(np.sum(sv[24:]**2)/np.sum(sv**2)),
          "max entry",max(abs(U).max(),abs(V).max()))
np.savez("/work/geometric_metrics.npz", Kangular=Kangular,Kcone=Kcone)
