# WHY: Build and measure an analytic inverse-drift design entirely from the supplied weights and label map.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; a=D["a"]; B=D["B"]; b=D["b"]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
groups=[([0,1,7],4),([3,8,10],2)]
kept=[5,6,9,11]
mu=B[kept].mean()
B0=B.copy(); b0=b.copy()
details=[]
for ss,t in groups:
    ms=B[ss].mean()
    # Restore a modest contraction as well as a class-group offset.
    base=mu-1.10*ms
    change=np.maximum(base+.10*B[ss],0.0)
    B0[ss]=B[ss]+change
    rec_shift=B[t].mean()-mu
    source_offset=change.mean()
    rec_shape=(rec_shift/source_offset)*.10*(B[ss].mean(0)-ms)
    B0[t]=B[t]-rec_shift-rec_shape
    b0[ss]+=0.04
    b0[t]-=0.04
    details.append((ss,t,base,source_offset,rec_shift))
print("output mean anchor",mu,"group corrections",details)
print("restored output row means",B0.mean(1))
print("restored output row stds",B0.std(1))
print("output delta norms",np.linalg.norm(B0-B,axis=1))
print("missing-row update minimum",min((B0[ss]-B[ss]).min() for ss,t in groups))
F=np.array([B[t]-B[ss].mean(0) for ss,t in groups])
F0=np.array([B0[t]-B0[ss].mean(0) for ss,t in groups])
Fm=(F+F0)/2
X=np.c_[np.ones(128),Fm.T]
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
# Conservative shrinkage of the two estimated trajectory coefficients.
k=.90*coef[1:]
u=k@Fm
Ac=A-u[:,None]
ac=a-1.3*u
print("first-layer midpoint regression",coef,"used",k)
print("common correction norm",np.linalg.norm(u[:,None]*np.ones((1,128))),
      "mean/std",u.mean(),u.std())
print("common-corrected A rowmean mean/std",Ac.mean(),Ac.mean(1).std())
# Signed class-direction part of the inverse gradient. Its right factors are
# products of weight matrices, with the common column direction removed.
Ar=Ac-Ac.mean(1,keepdims=True)
Bc0=B0-B0.mean(0)
L=[]; R=[]
for gi,(ss,t) in enumerate(groups):
    for s in ss:
        L.append(B0[t]-B0[s])
        R.append((k[gi]/3)*(Bc0[s]@Ar))
L=np.array(L).T
R=np.array(R)
for scale in [0.,2.,4.,6.]:
    Aj=Ac-scale*(L@R)
    print("feature scale",scale,"extra delta norm",np.linalg.norm(scale*(L@R)),
          "total A delta",np.linalg.norm(Aj-A),
          "singular deltas",np.linalg.svd(Aj-A,compute_uv=False)[:8])
    print("effective weight row norms",np.linalg.norm((B0-B0.mean(0))@Aj,axis=1))
    print("incoming rownorm quantiles",np.quantile(np.linalg.norm(Aj,axis=1),[0,.1,.5,.9,1]))
np.savez("/work/inverse_design.npz",B0=B0,b0=b0,Ac=Ac,ac=ac,u=u,k=k,L=L,R=R,F=F,F0=F0)
