# WHY: Compute constrained kernel projections and their weight-space errors under the derived metric.
import numpy as np
from scipy.linalg import block_diag
z=np.load("/work/source_weights.npz")
m=np.load("/work/metric_analysis.npz")
w,b=z["conv1_w"],z["conv1_b"]
C=m["color_basis"]
wc=np.einsum("ac,ocuv->oauv",C,w).reshape(32,3,15)
large=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
small=np.array([(0,x) for x in [-1,0,1]])
N=96
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
def covmat(beta,a,pa,pb):
    S=(r2+(2*np.pi/64)**2)**(-beta/2)*np.exp(-.12*r2)
    S*=a/S.mean()
    corr=np.fft.ifft2(S).real
    d=pa[:,None,:]-pb[None,:,:]
    return corr[d[:,:,0]%N,d[:,:,1]%N]
betas=[m["beta"][0],m["beta"][1],m["beta"][1]]
R=np.stack([covmat(beta,a,large,large) for beta,a in zip(betas,m["color_scale"])])
T=np.stack([covmat(beta,a,small,small) for beta,a in zip(betas,m["color_scale"])])
U=np.stack([covmat(beta,a,large,small) for beta,a in zip(betas,m["color_scale"])])
proj=np.empty((32,3,3))
dcbase=np.empty_like(proj)
uncon=np.empty_like(proj)
for c in range(3):
    inv=np.linalg.inv(T[c])
    q=inv@np.ones(3)
    q/=q.sum()
    uncon[:,c]=wc[:,c]@U[c]@inv
    dc=wc[:,c].sum(axis=1)
    proj[:,c]=uncon[:,c]+(dc-uncon[:,c].sum(axis=1))[:,None]*q
    dcbase[:,c]=dc[:,None]*q
def normsq(a,R):
    return np.einsum("ocp,cpq,ocq->o",a,R,a)
vs=normsq(wc,R)
vp=normsq(proj,T)
vd=normsq(dcbase,T)
ac=proj-dcbase
va=normsq(ac,T)
gain=np.sqrt(np.maximum(vs-vd,0)/np.maximum(va,1e-12))
normed=dcbase+gain[:,None,None]*ac
fullnorm=uncon*np.sqrt(vs/normsq(uncon,T))[:,None,None]
mu=m["offset"]
candidates={"projection":proj,"dc_normed":normed,"full_normed":fullnorm}
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("filter | source norm^2 | projected norm^2 | DC floor | AC gain | projected cosine | normed cosine")
for o in range(32):
    ip=np.einsum("cp,cpq,cq->",wc[o],U,proj[o])
    inn=np.einsum("cp,cpq,cq->",wc[o],U,normed[o])
    print(o,*np.round([vs[o],vp[o],vd[o],gain[o],
                       ip/np.sqrt(vs[o]*vp[o]),
                       inn/np.sqrt(vs[o]*normsq(normed,T)[o])],3))
G=np.einsum("ocp,cpq,rcq->or",wc,R,wc)
print("Source metric Gram eigenvalues:",np.round(np.linalg.eigvalsh(G)[::-1],3))
for name,a in candidates.items():
    wrgb=np.einsum("ac,oap->ocp",C,a).reshape(32,3,1,3)
    bnew=b+np.einsum("oc,c->o",w.sum(axis=(2,3))-wrgb.sum(axis=(2,3)),mu)
    np.savez("/work/"+name+".npz",conv1_w=wrgb.astype(np.float64),conv1_b=bnew.astype(np.float64))
    norm=normsq(a,T)
    ip=np.einsum("ocp,cpq,ocq->o",wc,U,a)
    Gt=np.einsum("ocp,cpq,rcq->or",a,T,a)
    print(name,"relative metric error",np.sqrt(np.sum(vs+norm-2*ip)/vs.sum()),
          "Gram relative error",np.linalg.norm(G-Gt)/np.linalg.norm(G),
          "norm ratio range",np.sqrt(norm/vs).min(),np.sqrt(norm/vs).max())
np.savez("/work/projection_analysis.npz",R=R,T=T,U=U,wc=wc,proj=proj,dcbase=dcbase,
         gain=gain,source_normsq=vs,large=large,small=small)
