# WHY: Construct and compare a color-Gram-preserving weight projection using only small matrix factorizations of kernels.
import numpy as np
a=np.load("/work/projection_analysis.npz")
wc=a["wc"]; G=a["G"]; H=a["H"]; T=a["T"]; u=a["u"]; ix=a["ix"]
qold=a["q"]
m=np.sqrt(np.array([1.,.025,.025]))
he,hv=np.linalg.eigh(H)
hs=(hv*np.sqrt(he))@hv.T
hi=(hv*(1/np.sqrt(he)))@hv.T
dc=wc.sum(axis=2)[:,:,None]*u
qp=wc@T.T
qnew=np.empty_like(qold)
negative=[]
for o in range(32):
    S=wc[o]@G@wc[o].T
    C=(S-dc[o]@H@dc[o].T)*m[:,None]*m[None,:]
    ev,U=np.linalg.eigh(C)
    negative.append(np.minimum(ev,0).sum())
    L=(U*np.sqrt(np.maximum(ev,0)))@U.T
    A0=(m[:,None]*(qp[o]-dc[o]))@hs
    lu,sv,rv=np.linalg.svd(L@A0,full_matrices=False)
    A=L@lu@rv
    qnew[o]=dc[o]+(A@hi)/m[:,None]
cr=m*m
es=np.einsum("ocp,pq,ocq,c->o",wc,G,wc,cr)
def metrics(q):
    et=np.einsum("ocp,pq,ocq,c->o",q,H,q,cr)
    cross=np.einsum("ocp,pq,ocq,c->o",q,G[np.ix_(ix,np.arange(15))],wc,cr)
    return np.sqrt(et/es),cross/np.sqrt(es*et),(es+et-2*cross)/es
nr0,c0,e0=metrics(qold); nr1,c1,e1=metrics(qnew)
print("Per-filter [old alignment,new alignment,new norm ratio, clipped-negative-Gram-energy/source-energy]")
print(np.round(np.column_stack([c0,c1,nr1,-np.array(negative)/es]),5))
print("Mean alignment loss",np.mean(c0-c1),"maximum",np.max(c0-c1))
print("DC residual",np.max(abs(qnew.sum(axis=2)-wc.sum(axis=2))))
S=np.einsum("ocp,pq,odq->ocd",wc,G,wc)
Sn=np.einsum("ocp,pq,odq->ocd",qnew,H,qnew)
print("Full color Gram relative residual per filter:")
print(np.round(np.linalg.norm(Sn-S,axis=(1,2))/np.linalg.norm(S,axis=(1,2)),5))
np.save("/work/color_gram_projection.npy",qnew)
