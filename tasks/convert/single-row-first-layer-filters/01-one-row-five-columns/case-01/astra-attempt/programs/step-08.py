# WHY: Build a colour-separated, DC-preserving low-rank Gram transformation and inspect only its weight-space properties.
import numpy as np
from scipy.linalg import null_space
d=np.load("/work/source_weights.npz")
m=np.load("/work/kernel_metric.npz")
p=np.load("/work/projection_details.npz")
Q,C,ce=m["Q"],m["C"],m["ce"]
wf=np.einsum("ac,ocuv->oauv",Q,d["conv1_w"]).reshape(32,3,15)
line=np.flatnonzero(m["coords"][:,0]==0)
A=C[np.ix_(line,line)]
J=C[:,line]
ev,U=np.linalg.eigh(A)
As=(U*np.sqrt(ev))@U.T
Ai=(U/np.sqrt(ev))@U.T
N=null_space((Ai@np.ones((5,1))).T)
targets=[]
for strength in [.5,1.]:
    V=np.zeros((32,3,5))
    for c in range(3):
        source=wf[:,c]
        base=p["base"][:,c]
        proj=p["proj"][:,c]
        Tb=base@As
        P=source@J@Ai
        Gs=source@C@source.T
        Gp=proj@A@proj.T
        H=(1-strength)*Gp+strength*Gs-Tb@Tb.T
        es,Us=np.linalg.eigh(H)
        ii=np.argsort(es)[::-1][:4]
        B=Us[:,ii]*np.sqrt(np.maximum(es[ii],0))
        uu,ss,vv=np.linalg.svd(B.T@P@N)
        V[:,c]=(Tb+B@(uu@vv)@N.T)@Ai
        if strength==1.:
            print("colour",c,"positive residual eigenvalues",np.round(es[::-1][:10]*ce[c],4))
    Gs=np.einsum("oai,ij,paj,a->op",wf,C,wf,ce)
    G=np.einsum("oai,ij,paj,a->op",V,A,V,ce)
    dots=np.einsum("oai,ij,oaj,a->o",wf,J,V,ce)
    out=np.einsum("ac,oav->ocv",Q,V)[:,:,None,:]
    print("\nstrength",strength,"relative Gram difference",np.linalg.norm(G-Gs)/np.linalg.norm(Gs))
    print("metric filter-difference mean",np.mean(np.diag(Gs)+np.diag(G)-2*dots))
    print("target/source norm ratios",np.round(np.sqrt(np.diag(G)/np.diag(Gs)),3))
    print("kernel cosines",np.round(dots/np.sqrt(np.diag(Gs)*np.diag(G)),3))
    print("maximum coefficient",np.max(np.abs(out)),"weight norm",np.linalg.norm(out))
    print("luminance weights for vertical filters 4,5,24")
    print(np.round(out[[4,5,24]].sum(axis=1)[:,0],3))
    np.savez(f"/work/separate_gram_{strength:.1f}_candidate.npz",
             conv1_w=out.astype(np.float64),conv1_b=d["conv1_b"].copy())
