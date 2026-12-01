# WHY: Compare existing heads with a closed-form offset-sensitive weight kernel, using weight-derived directions only.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
np.set_printoptions(precision=4,suppress=True,linewidth=170)
F=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A,B=F["A"],F["B"]; H1,H2=R["A"],R["B"]
As=[H1,A]+[A+F[f"D{j}_1"] for j in range(10)]
Bs=[H2,B]+[B+F[f"D{j}_2"] for j in range(10)]
Bs=[b-b.mean(axis=0) for b in Bs]
_,_,v=np.linalg.svd(F["D7_1"],full_matrices=False)
direction=v[0,:128]/v[0,128]
C6=W["conv6_w"].reshape(128,-1)
C6=C6/np.linalg.norm(C6,axis=1,keepdims=True)
G=np.clip(C6@C6.T,-1,1)
C=(np.sqrt(np.maximum(0,1-G*G))+(np.pi-np.arccos(G))*G-1)/(np.pi-1)
nodes,weights=leggauss(48)
def kernel(a,b,cov):
    # All arguments are weight matrices or directions derived from supplied weights.
    ma=a[:,:128]@direction+a[:,128]
    mb=b[:,:128]@direction+b[:,128]
    sa=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",a[:,:128],cov,a[:,:128]),1e-20))
    sb=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",b[:,:128],cov,b[:,:128]),1e-20))
    aa=ma/sa; bb=mb/sb
    rho=np.clip((a[:,:128]@cov@b[:,:128].T)/(sa[:,None]*sb[None,:]),-1+1e-10,1-1e-10)
    angle=np.arcsin(rho)
    prob=ndtr(aa)[:,None]*ndtr(bb)[None,:]
    integ=np.zeros_like(prob)
    for n,w in zip(nodes,weights):
        th=angle*(n+1)/2
        rs=np.sin(th); cs2=np.maximum(np.cos(th)**2,1e-20)
        exponent=-(aa[:,None]**2-2*aa[:,None]*bb[None,:]*rs+bb[None,:]**2)/(2*cs2)
        integ+=w*np.exp(np.minimum(exponent,0))
    prob+=angle*integ/(4*np.pi)
    sr=np.sqrt(1-rho*rho)
    pa=np.exp(-aa*aa/2)/np.sqrt(2*np.pi)
    pb=np.exp(-bb*bb/2)/np.sqrt(2*np.pi)
    ca=(aa[:,None]-rho*bb[None,:])/sr
    cb=(bb[None,:]-rho*aa[:,None])/sr
    joint=np.exp(-(aa[:,None]**2-2*rho*aa[:,None]*bb[None,:]+bb[None,:]**2)/(2*(1-rho*rho)))/(2*np.pi)
    k=(ma[:,None]*mb[None,:]+rho*sa[:,None]*sb[None,:])*prob
    k+=ma[:,None]*sb[None,:]*pb[None,:]*ndtr(ca)
    k+=mb[None,:]*sa[:,None]*pa[:,None]*ndtr(cb)
    k+=sa[:,None]*sb[None,:]*sr*joint
    za=ma*ndtr(aa)+sa*pa
    zb=mb*ndtr(bb)+sb*pb
    out=np.empty((129,129))
    out[:128,:128]=k
    out[:128,128]=za; out[128,:128]=zb; out[128,128]=1
    return out
results={}
for name,base in [("identity",np.eye(128)),("conv6_cov",C)]:
    for variance in [.1,.3,1.0]:
        cov=base*variance
        k0=kernel(As[0],As[0],cov)
        norm0=np.trace(Bs[0]@k0@Bs[0].T)
        vals=[]
        for a,b in zip(As[1:],Bs[1:]):
            n=np.trace(b@kernel(a,a,cov)@b.T)
            cross=np.trace(b@kernel(a,As[0],cov)@Bs[0].T)
            vals.append((np.sqrt(max(0,n+norm0-2*cross)/norm0),
                         cross/np.sqrt(n*norm0),np.sqrt(n/norm0)))
        results[f"{name}_{variance}"]=np.array(vals)
        print("\n",name,variance,"source then candidates 0..9; distance, cosine, norm ratio")
        print(np.array(vals))
np.savez("/work/kernel_geometry.npz",**results)
