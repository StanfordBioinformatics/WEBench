# WHY: Construct a data-free, DC-preserving spectral projection and analytic per-filter norm restoration.
import numpy as np
z=np.load("/work/source_weights.npz")
w,b=z["conv1_w"],z["conv1_b"]
rgb=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
rgb/=np.linalg.norm(rgb,axis=1,keepdims=True)
wc=np.einsum("ac,ocuv->oauv",rgb,w).reshape(32,3,15)
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
keep=np.flatnonzero(np.abs(xy[:,1])<=1)
d=xy[:,None,:]-xy[None,:,:]
centres=2*np.arange(32)
vy=((centres[:,None]+xy[None,:,0]>=0)&(centres[:,None]+xy[None,:,0]<64)).astype(float)
vx=((centres[:,None]+xy[None,:,1]>=0)&(centres[:,None]+xy[None,:,1]<64)).astype(float)
mask=(vy.T@vy/32)*(vx.T@vx/32)
n=512
f=2*np.pi*np.fft.fftfreq(n)
r2=f[:,None]**2+f[None,:]**2
colvar=np.array([1.,.071,.018])
Cs=[]; Ps=[]; qs=[]; acs=[]
for alpha in [2.75,3.35,3.35]:
    ac=np.fft.ifft2((r2+.08**2)**(-alpha/2)*np.exp(-.36**2*r2)).real
    ac/=ac[0,0]
    C=ac[d[:,:,0]%n,d[:,:,1]%n]*mask
    A=C[np.ix_(keep,keep)]
    B=C[np.ix_(keep,np.arange(15))]
    q=np.linalg.solve(A,np.ones(9)); q/=q.sum()
    P=np.linalg.solve(A,B)
    P+=q[:,None]*(1-P.sum(axis=0))[None,:]
    Cs.append(C); Ps.append(P); qs.append(q); acs.append(ac)
C,P,q=np.array(Cs),np.array(Ps),np.array(qs)
A=C[:,keep][:,:,keep]
dc=wc.sum(axis=-1)
base=dc[:,:,None]*q[None,:,:]
proj=np.einsum("cij,ocj->oci",P,wc)
detail=proj-base
Es=np.einsum("oci,cij,ocj,c->o",wc,C,wc,colvar)
Eb=np.einsum("oci,cij,ocj,c->o",base,A,base,colvar)
Ed=np.einsum("oci,cij,ocj,c->o",detail,A,detail,colvar)
print("minimum source-minus-base energy",float(np.min(Es-Eb)))
scale=np.sqrt(np.maximum(Es-Eb,0)/Ed)
normed=base+scale[:,None,None]*detail
def save(name,weights):
    ww=np.einsum("ac,oauv->ocuv",rgb,weights.reshape(32,3,3,3))
    np.savez(name,conv1_w=ww.astype(np.float64),conv1_b=b.astype(np.float64))
save("/work/projection.npz",proj)
save("/work/projection_normalized.npz",normed)
save("/work/answer.npz",normed)
for name,t in [("projection",proj),("norm-restored",normed)]:
    Et=np.einsum("oci,cij,ocj,c->o",t,A,t,colvar)
    cross=np.einsum("oci,cij,ocj,c->o",t,C[:,keep,:],wc,colvar)
    err=Es+Et-2*cross
    print(name,"total metric relative squared error",float(err.sum()/Es.sum()))
    print("per-filter metric cosine",np.round(cross/np.sqrt(Es*Et),3))
    print("maximum RGB-axis DC error",float(np.max(np.abs(t.sum(-1)-dc))))
print("detail norm-restoration factors",np.round(scale,4))
np.savez("/work/projection_state.npz",rgb=rgb,coords=xy,keep=keep,wc=wc,
         C=C,A=A,P=P,q=q,base=base,proj=proj,normed=normed,
         Es=Es,Eb=Eb,Ed=Ed,colvar=colvar,ac=np.array(acs),mask=mask)
