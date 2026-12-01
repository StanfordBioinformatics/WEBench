# WHY: Compare luminance-only Gram restoration and low-order spatial moments using weight algebra.
import numpy as np
from scipy.linalg import null_space
A=np.load("/work/projection_design.npz"); F=np.load("/work/prior_fit.npz")
w=A["original"]; S=A["spatial"]; C=A["color"]; ix=A["sel"]; T=S[np.ix_(ix,ix)]
B=F["basis"]; Cb=B@C@B.T; q=A["q"]; P=A["projection"]
wb=np.einsum("ac,oci->oai",B,w)
ub=np.einsum("oai,ji->oaj",wb,P)
dc=wb.sum(axis=2)[:,:,None]*q[None,None,:]
hp=ub-ub.sum(axis=2)[:,:,None]*q[None,None,:]
def gg(v,Z,Cc):
    return np.einsum("oai,ab,ij,pbj->op",v,Cc,Z,v)
Es=[]; Ed=[]
base=dc.copy()
for inds in [[0],[1,2]]:
    cc=Cb[np.ix_(inds,inds)]
    es=np.diag(gg(wb[:,inds],S,cc)); ed=np.diag(gg(dc[:,inds],T,cc))
    eh=np.diag(gg(hp[:,inds],T,cc))
    g=np.sqrt(np.maximum(es-ed,0)/np.maximum(eh,1e-30))
    base[:,inds]+=g[:,None,None]*hp[:,inds]
    Es.append(es); Ed.append(ed)
print("Source luma Gram eigenvalues",np.round(np.linalg.eigvalsh(gg(wb[:,[0]],S,np.ones((1,1))))[-15:],5))
L=np.linalg.cholesky(T)
N=null_space(np.linalg.solve(L,np.ones((9,1))).T)
b0=hp[:,0]@L@N
K=wb[:,0]@S@wb[:,0].T
Kd=dc[:,0]@T@dc[:,0].T
ev,U=np.linalg.eigh((K-Kd+K.T-Kd.T)/2)
idx=np.argsort(ev)[::-1][:8]
E=U[:,idx]*np.sqrt(np.maximum(ev[idx],0))
u,s,vt=np.linalg.svd(E.T@b0,full_matrices=False)
hfull=E@(u@vt)@N.T@np.linalg.inv(L)
full=base.copy()
full[:,0]=dc[:,0]+hfull*np.sqrt(np.maximum(Es[0]-Ed[0],0)/
                                      np.einsum("oi,ij,oj->o",hfull,T,hfull))[:,None]
srcgram=gg(wb,S,Cb); sd=np.sqrt(np.diag(srcgram)); R=srcgram/sd[:,None]/sd[None,:]
pos=F["positions"]
def evaluate(v):
    d=-wb.copy();d[:,:,ix]+=v
    er=np.diag(gg(d,S,Cb))/sd**2
    rg=gg(v,T,Cb)/sd[:,None]/sd[None,:]-R
    mom=v[:,0]@pos[ix]*np.sqrt(3)
    return er,rg,mom
for mix in [0,.25,.5,.75,1]:
    v=base.copy()
    h=((1-mix)*base[:,0]+mix*full[:,0])-dc[:,0]
    h*=np.sqrt(np.maximum(Es[0]-Ed[0],0)/
                   np.einsum("oi,ij,oj->o",h,T,h))[:,None]
    v[:,0]=dc[:,0]+h
    er,rg,mom=evaluate(v)
    print("luma Gram fraction",mix,"mean relative squared error",round(er.mean(),4),
          "Gram discrepancy /32",round(np.sum(rg*rg)/32,4),
          "filter30 error",round(er[30],4),
          "filter30 moments",np.round(mom[30],3),
          "filter30 raw norm",round(np.linalg.norm(v[30]),3))
# Diagnostic: energy needed to reproduce source DC and first moments exactly.
M=np.column_stack([np.ones(9),pos[ix]])
Ms=np.column_stack([np.ones(15),pos])
Ft=np.linalg.solve(T,M)@np.linalg.inv(M.T@np.linalg.solve(T,M))
mom=wb[:,0]@Ms
poly=mom@Ft.T
ep=np.einsum("oi,ij,oj->o",poly,T,poly)
print("Minimum energy / source luminance energy for exact DC+gradient moments:")
print(np.round(ep/Es[0],3))
np.savez("/work/luma_design.npz",base=base,full=full,dc=dc,basis=B,color_basis=Cb,
         es_luma=Es[0],ed_luma=Ed[0],spatial=S,sel=ix,source_basis=wb)
