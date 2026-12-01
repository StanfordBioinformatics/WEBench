# WHY: Measure translated-filter Gram entries, using only weights and PSD metrics.
import numpy as np, sys
sys.path.insert(0,"/work")
from weight_ops import atoms, expand_group
z=np.load("/work/source_weights.npz")
d=np.load("/work/schur_candidate_design.npz")
sm=np.load("/work/stem_metric.npz")
a2=[(y,x,.25) for y in [0,1] for x in [0,1]]
supports=[
    atoms(range(-1,2),range(-2,3)),
    atoms(range(-2,3),range(-1,2)),
    atoms([-2,0,2],[-2,0,2]),
    atoms([-2,0,2],[-2,0,2],a2),
    atoms([0],range(-3,4)),
    atoms(range(-3,4),[0],a2)]
strides=[2,2,1,2,1,2]
def kernel(support,shift,cov):
    return np.array([[sum(c*d*cov(y-v+shift[0],x-u+shift[1])
                         for y,x,c in a for v,u,d in b)
                      for b in support] for a in support])
for k in range(1,7):
    w=expand_group(z[f"conv{k}_w"],4 if k==4 else 1)
    if k==4:w[np.arange(96),np.arange(96),1,1]+=1
    w=w.reshape(*w.shape[:2],-1)
    sp=supports[k-1]
    if k==1:
        coeff=sm["coefficients"].reshape(3,-1)
        def gram_at(shift):
            val=np.zeros(32)
            for ci,c in enumerate(sm["colors"]):
                v=np.einsum("oik,i->ok",w,c)
                M=np.einsum("ok,ol->okl",v,v)
                for li,L in enumerate(sm["lengths"]):
                    if coeff[ci,li]<1e-12:continue
                    cov=(lambda y,x:float(y==0 and x==0)) if L==0 else (
                        lambda y,x,L=L:np.exp(-(y*y+x*x)/(2*L*L)))
                    val+=coeff[ci,li]*np.einsum("okl,kl->o",M,kernel(sp,shift,cov))
            return val
    else:
        C=d[f"C{k-1}"]
        M=np.einsum("oik,ij,ojl->okl",w,C,w,optimize=True)
        def cov(y,x):
            r2=y*y+x*x
            return .08*(r2==0)+.92*(.35*np.exp(-r2/(2*1.25**2))+.65*np.exp(-np.sqrt(r2)/2.5))
        def gram_at(shift):
            return np.einsum("okl,kl->o",M,kernel(sp,shift,cov))
    norm=gram_at((0,0))
    vals=[]
    for axis in [0,1]:
        vals.append([float(np.mean(gram_at((lag*strides[k-1],0) if axis==0 else (0,lag*strides[k-1]))/
                                   np.maximum(norm,1e-15))) for lag in range(1,5)])
    print(k,"vertical/horizontal translated-parameter correlations",np.round(vals,3))
