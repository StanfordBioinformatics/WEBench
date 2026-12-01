# WHY: Use a constrained Procrustes decomposition of weight Gram matrices to examine correlation-preserving compression.
import numpy as np
from scipy.linalg import null_space, solve_triangular
A=np.load("/work/projection_design.npz")
w=A["original"]; base=A["energy_matched"]; S=A["spatial"]; C=A["color"]; ix=A["sel"]
T=S[np.ix_(ix,ix)]
V=np.kron(C,T); L=np.linalg.cholesky(V)
q=A["q"]; sums=w.sum(axis=2)
dc=sums[:,:,None]*q[None,None,:]
def gram(a,b,V):
    return np.einsum("oci,cd,ij,pdj->op",a,C,V,b)
K=gram(w,w,S); Kdc=gram(dc,dc,T)
cons=np.kron(np.eye(3),np.ones((9,1)))
N=null_space(np.linalg.solve(L,cons).T)
b0=(A["dc_constrained"]-dc).reshape(32,27)@L@N
H=(K-Kdc); H=(H+H.T)/2
ev,U=np.linalg.eigh(H)
idx=np.argsort(ev)[::-1][:24]
E=U[:,idx]*np.sqrt(np.maximum(ev[idx],0))
u,s,vt=np.linalg.svd(E.T@b0,full_matrices=False)
bfull=E@(u@vt)
full=solve_triangular(L.T,(bfull@N.T+dc.reshape(32,27)@L).T,lower=False).T.reshape(32,3,9)
es=np.diag(K); ed=np.diag(Kdc)
def renorm(v):
    hp=v-dc
    eh=np.diag(gram(hp,hp,T))
    return dc+hp*np.sqrt(np.maximum(es-ed,0)/eh)[:,None,None]
full=renorm(full)
sd=np.sqrt(es)
R=K/sd[:,None]/sd[None,:]
pos=np.load("/work/prior_fit.npz")["positions"]
def metrics(v):
    tar=gram(v,v,T)
    d=-w.copy(); d[:,:,ix]+=v
    er=np.diag(gram(d,d,S))/es
    rg=tar/sd[:,None]/sd[None,:]-R
    moment=np.einsum("oci,ia->oca",v,pos[ix]).sum(axis=1)
    return er,rg,moment
print("Residual-Gram smallest eigenvalues",ev[:6])
srcmom=np.einsum("oci,ia->oca",w,pos).sum(axis=1)
print("source filter30 y,x moments",srcmom[30])
for mix in [0,.25,.5,.75,1]:
    v=renorm((1-mix)*base+mix*full)
    er,rg,mom=metrics(v)
    print("Gram-restoration fraction",mix,
          "mean relative squared error",round(er.mean(),4),
          "correlation discrepancy /32",round(np.sum(rg*rg)/32,4),
          "filter30 error",round(er[30],4),
          "filter30 y,x moments",np.round(mom[30],3),
          "filter30 raw norm",round(np.linalg.norm(v[30]),3))
print("Full Gram-restored filter30, channel sum:")
print(np.round(full[30].sum(axis=0).reshape(3,3),3))
print("Source and full-restored norms")
print(np.round(np.column_stack([np.linalg.norm(w.reshape(32,-1),axis=1),
                               np.linalg.norm(full.reshape(32,-1),axis=1)]),3))
np.savez("/work/gram_design.npz",full=full,dc=dc,K=K,source=w,base=base,
         spatial=S,color=C,sel=ix,nullspace=N)
