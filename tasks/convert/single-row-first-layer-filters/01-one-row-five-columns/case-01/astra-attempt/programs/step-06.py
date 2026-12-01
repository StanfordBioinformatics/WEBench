# WHY: Compare source and converted filter Gram matrices and their spectra; these are weight-only quantities.
import numpy as np
d=np.load("/work/source_weights.npz")
m=np.load("/work/kernel_metric.npz")
p=np.load("/work/projection_details.npz")
Q,C,ce=m["Q"],m["C"],m["ce"]
wf=np.einsum("ac,ocuv->oauv",Q,d["conv1_w"]).reshape(32,3,15)
line=np.flatnonzero(m["coords"][:,0]==0)
A=C[np.ix_(line,line)]
def gram(w,M):
    return np.einsum("oai,ij,paj,a->op",w,M,w,ce)
Gs=gram(wf,C)
Gp=gram(p["proj"],A)
Gt=gram(p["target"],A)
idx=[0,4,5,6,15,23,24,27,28,31]
def corr(G):
    return G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for name,G in [("source",Gs),("DC projection",Gp),("individual norm correction",Gt)]:
    ev=np.linalg.eigvalsh(G)[::-1]
    print("\n",name,"eigenvalues",ev[:16])
    print("correlations on",idx)
    print(corr(G)[np.ix_(idx,idx)])
    print("Gram relative difference",np.linalg.norm(G-Gs)/np.linalg.norm(Gs))
print("source energy fraction in top 5,10,15 singular modes",
      [np.linalg.eigvalsh(Gs)[::-1][:k].sum()/np.trace(Gs) for k in [5,10,15]])
