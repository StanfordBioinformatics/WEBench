# WHY: Compare algebraic convolution-kernel products and their spectral norms, with no inputs or activations.
import numpy as np
D=np.load("/work/source_weights.npz")
K=np.load("/work/conversion_designs.npz")
B=np.load("/work/balanced_metrics.npz")
A=D["conv2_w"]; Q=K["Q"]
def compose(first):
    # Embed the 1x3 or 3x5 kernel at the same center in an 11x9 composite support.
    kh,kw=first.shape[-2:]
    result=np.zeros((64,3,11,9))
    for y in range(5):
        for x in range(3):
            part=np.einsum("oi,icuv->ocuv",A[:,:,y,x],first)
            sy=2*y+(3-kh)//2
            sx=2*x+(5-kw)//2
            result[:,:,sy:sy+kh,sx:sx+kw]+=part
    return result.reshape(64,3,-1)
src=compose(D["conv1_w"])
p,lc,blur=B["params_0.75"][:3]
N=128
f=2*np.pi*np.fft.fftfreq(N)
lam=4*np.sin(f[:,None]/2)**2+4*np.sin(f[None,:]/2)**2
ac=np.fft.ifft2((np.exp(2*lc)+lam)**(-p)*np.exp(-blur*lam)).real
ac/=ac[0,0]
pos=np.array([(y,x) for y in range(-5,6) for x in range(-4,5)])
delta=pos[:,None,:]-pos[None,:,:]
C=ac[delta[:,:,0]%N,delta[:,:,1]%N]
def E(z):
    return np.einsum("ocp,cd,pq,odq->o",z,Q,C,z,optimize=True)
es=E(src)
print("Composite source kernel norm range:",np.sqrt(es).min(),np.sqrt(es).max())
for name in ("projected","scalar","color"):
    target=compose(K[name][:,:,None,:])
    et=E(target)
    er=E(target-src)
    ratio=np.sqrt(et/es)
    print(name, "aggregate norm ratio",np.sqrt(et.sum()/es.sum()),
          "per-filter norm-ratio quantiles",np.quantile(ratio,[0,.1,.5,.9,1]),
          "relative squared coefficient error",er.sum()/es.sum())
# First-layer channel Gram changes in the same coefficient metric.
w=D["conv1_w"].reshape(32,3,15)
Gs=np.einsum("ocp,cd,pq,ndq->on",w,K["Q"],K["C"],w,optimize=True)
for name in ("projected","scalar","color"):
    z=K[name]
    Gt=np.einsum("ocp,cd,pq,ndq->on",z,K["Q"],K["T"],z,optimize=True)
    print(name,"relative coefficient-Gram error",np.linalg.norm(Gt-Gs)/np.linalg.norm(Gs))
np.savez("/work/composite_geometry.npz",source=src,C=C,Q=Q,source_energy=es)
