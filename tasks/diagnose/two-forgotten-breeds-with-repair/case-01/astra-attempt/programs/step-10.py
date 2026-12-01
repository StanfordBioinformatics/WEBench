# WHY: Refine bias/kernel parameter diagnostics using exact convolution boundary multiplicities.
import numpy as np
from itertools import combinations
from scipy.optimize import lsq_linear
Z=np.load("/work/source_weights.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
def coverage(n,k,stride,pad,dilation):
    out=(n+2*pad-dilation*(k-1)-1)//stride+1
    return np.array([np.mean((np.arange(out)*stride-pad+i*dilation>=0)&
                            (np.arange(out)*stride-pad+i*dilation<n)) for i in range(k)])
specs={1:(64,64,2,1,2,1),2:(32,32,2,2,1,1),
       3:(16,16,1,2,2,2),4:(8,8,1,1,1,1),
       5:(8,8,1,0,3,1),6:(8,8,1,3,0,1)}
sums={}; stats={}
for l,spec in specs.items():
    nh,nw,st,ph,pw,d=spec; K=Z[f"conv{l}_w"]; b=Z[f"conv{l}_b"]
    p=coverage(nh,K.shape[2],st,ph,d)[:,None]*coverage(nw,K.shape[3],st,pw,d)[None,:]
    S=np.einsum("oihw,hw->oi",K,p); v=S.sum(1)
    X=np.column_stack([np.ones(len(b)),b]); c=np.linalg.lstsq(X,v,rcond=None)[0]
    residual=v-X@c
    sums[l]=S
    stats[l]=c
    print(l,"coverage",p.ravel(),"corr",np.corrcoef(b,v)[0,1],
          "sum ~ a+c*b",c,"implied mu",-1/c[1],"implied beta",-c[0]/c[1],
          "relative residual",np.linalg.norm(residual)/np.linalg.norm(v-v.mean()))
b=Z["conv5_b"]; v=sums[5].sum(1); X=np.column_stack([np.ones(128),b]); c=stats[5]; r=v-X@c
F=Z["fc2_w"]; F-=F.mean(0); H=Z["fc1_w"]
D5=F@H@sums[6]; D5/=np.linalg.norm(D5,axis=1,keepdims=True)
print("weighted residual class cosines",D5@r/np.linalg.norm(r))
res=[]
for pair in combinations(range(12),2):
    B=np.column_stack([X,D5[list(pair)].T])
    fit=lsq_linear(B,v,bounds=([-np.inf,-np.inf,-np.inf,-np.inf],[np.inf,0,0,0]),tol=1e-12)
    res.append((np.linalg.norm(v-B@fit.x),pair,fit.x))
for e,p,cf in sorted(res,key=lambda t:t[0])[:10]:
    print(p,"relative residual",e/np.linalg.norm(r),"coeff",cf)
np.savez("/work/boundary_weight_stats.npz",**{f"S{l}":sums[l] for l in sums},
         **{f"fit{l}":stats[l] for l in stats},r=r)
