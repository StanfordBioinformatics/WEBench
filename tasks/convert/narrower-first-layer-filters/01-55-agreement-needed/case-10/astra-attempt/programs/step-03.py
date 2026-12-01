# WHY: Compare analytic kernel reductions in fixed smoothness metrics, using only supplied weights.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["conv1_w"].reshape(32,3,15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
keep=np.flatnonzero(np.abs(pos[:,1])<=1)
J=np.eye(15)[:,keep]
one=np.ones(9)
color=0.9*np.ones((3,3))+0.1*np.eye(3)
np.set_printoptions(precision=4,suppress=True,linewidth=160)

def metric(alpha,sigma,n=256):
    f=2*np.pi*np.fft.fftfreq(n)
    lap=4*np.sin(f[:,None]/2)**2+4*np.sin(f[None,:]/2)**2
    spectrum=(lap+(1/16)**2)**(-alpha)*np.exp(-sigma*sigma*lap)
    r=np.fft.ifft2(spectrum).real
    delta=pos[:,None,:]-pos[None,:,:]
    C=r[delta[:,:,0]%n,delta[:,:,1]%n]/r[0,0]
    return C
def en(a,C):
    return np.einsum("oci,cd,ij,odj->o",a,color,C,a)
def cross(a,b,C):
    return np.einsum("oci,cd,ij,odj->o",a,color,C,b)
def embed(v):
    return np.einsum("ij,ocj->oci",J,v)
def proj(C):
    A=C[np.ix_(keep,keep)]
    B=C[np.ix_(keep,np.arange(15))]
    u=np.linalg.solve(A,one); u/=u.sum()
    V=np.einsum("ij,ocj->oci",np.linalg.solve(A,B),w)
    V += (w.sum(2)-V.sum(2))[:,:,None]*u
    base=w.sum(2)[:,:,None]*u
    p=V-base
    total=en(w,C)
    eb=en(embed(base),C)
    ep=en(embed(p),C)
    gain=np.sqrt(np.maximum(total-eb,0)/np.maximum(ep,1e-15))
    vn=base+gain[:,None,None]*p
    return V,vn,gain,u

crop=w[:,:,keep]
fold=crop.copy().reshape(32,3,3,3)
ww=w.reshape(32,3,3,5)
fold[:,:,:,0]+=ww[:,:,:,0]
fold[:,:,:,2]+=ww[:,:,:,4]
fold=fold.reshape(32,3,9)
models=[(1.0,0.0),(1.0,0.4),(1.2,0.4),(1.5,0.4)]
for alpha,sigma in models:
    C=metric(alpha,sigma)
    V,Vn,g,u=proj(C)
    total=en(w,C)
    print("\nMETRIC alpha",alpha,"blur",sigma,"adjacent correlation",C[7,8])
    print("Source spectral norms:",np.sqrt(total))
    for name,v in [("crop",crop),("fold",fold),("project",V),("norm-preserving project",Vn)]:
        ve=embed(v); e=en(w-ve,C)/total
        cosine=cross(w,ve,C)/np.sqrt(total*en(ve,C))
        print(name, "mean relative squared error",e.mean(),"energy-weighted",en(w-ve,C).sum()/total.sum(),
              "median cosine",np.median(cosine),"min cosine",cosine.min())
    print("Norm-matching gains:",g)
    print("Projection of outer middle-row coefficient, with DC constraint:")
    A=C[np.ix_(keep,keep)]
    T=np.linalg.solve(A,C[np.ix_(keep,np.arange(15))])
    T+=np.outer(u,1-T.sum(0))
    print(T[:,5].reshape(3,3))
