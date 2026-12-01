# WHY: Directly compute within-group analytic weight-kernel geometry, correcting the two failed wrappers.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A,B=F["A"],F["B"]; H1,H2=R["A"],R["B"]
_,_,v=np.linalg.svd(F["D7_1"],full_matrices=False)
direction=v[0,:128]/v[0,128]
C6=W["conv6_w"].reshape(128,-1).copy()
C6=C6/np.linalg.norm(C6,axis=1,keepdims=True)
G=np.clip(C6@C6.T,-1,1)
C=(np.sqrt(np.maximum(0,1-G*G))+(np.pi-np.arccos(G))*G-1)/(np.pi-1)
nodes,weights=leggauss(48)
def kernel(a,b,cov):
    ma=a[:,:128]@direction+a[:,128]; mb=b[:,:128]@direction+b[:,128]
    sa=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",a[:,:128],cov,a[:,:128]),1e-20))
    sb=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",b[:,:128],cov,b[:,:128]),1e-20))
    aa=ma/sa;bb=mb/sb
    rho=np.clip((a[:,:128]@cov@b[:,:128].T)/(sa[:,None]*sb[None,:]),-1+1e-10,1-1e-10)
    angle=np.arcsin(rho)
    prob=ndtr(aa)[:,None]*ndtr(bb)[None,:];integ=np.zeros_like(prob)
    for n,w in zip(nodes,weights):
        th=angle*(n+1)/2
        exponent=-(aa[:,None]**2-2*aa[:,None]*bb[None,:]*np.sin(th)+bb[None,:]**2)/(2*np.maximum(np.cos(th)**2,1e-20))
        integ+=w*np.exp(np.minimum(exponent,0))
    prob+=angle*integ/(4*np.pi)
    sr=np.sqrt(1-rho*rho)
    pa=np.exp(-aa*aa/2)/np.sqrt(2*np.pi);pb=np.exp(-bb*bb/2)/np.sqrt(2*np.pi)
    joint=np.exp(-(aa[:,None]**2-2*rho*aa[:,None]*bb[None,:]+bb[None,:]**2)/(2*(1-rho*rho)))/(2*np.pi)
    k=(ma[:,None]*mb[None,:]+rho*sa[:,None]*sb[None,:])*prob
    k+=ma[:,None]*sb[None,:]*pb[None,:]*ndtr((aa[:,None]-rho*bb[None,:])/sr)
    k+=mb[None,:]*sa[:,None]*pa[:,None]*ndtr((bb[None,:]-rho*aa[:,None])/sr)
    k+=sa[:,None]*sb[None,:]*sr*joint
    out=np.empty((129,129));out[:128,:128]=k
    out[:128,128]=ma*ndtr(aa)+sa*pa
    out[128,:128]=mb*ndtr(bb)+sb*pb;out[128,128]=1
    return out
groups=[[2,3,8,10],[0,1,4,7],[5,6,9,11]]
results={}
for variance in [.3,1.0]:
    cov=C*variance;kh=kernel(H1,H1,cov)
    print("\nConv6 covariance scale",variance,"group (cosine, norm ratio, relative distance)")
    for j in [-1]+list(range(10)):
        a=A if j<0 else A+F[f"D{j}_1"];b=B if j<0 else B+F[f"D{j}_2"]
        kk=kernel(a,a,cov);kx=kernel(a,H1,cov)
        vals=[]
        for group in groups:
            x=b[group]-b[group].mean(axis=0)
            y=H2[group]-H2[group].mean(axis=0)
            nh=np.trace(y@kh@y.T);nj=np.trace(x@kk@x.T);cross=np.trace(x@kx@y.T)
            vals.append((cross/np.sqrt(nh*nj),np.sqrt(nj/nh),np.sqrt(max(0,nh+nj-2*cross)/nh)))
        results[f"v{variance}_j{j}"]=np.array(vals)
        print(j,np.array(vals))
np.savez("/work/group_geometry_results.npz",**results)
