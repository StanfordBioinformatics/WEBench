# WHY: Check possible affine checkpoint identities and summarize head-weight structure, without evaluating inputs.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
def qfrac(X):
    R=X.astype(np.float32).astype(float)
    ulp=np.abs(np.spacing(R.astype(np.float32))).astype(float)
    return np.mean(np.abs(X-R)/np.maximum(ulp,1e-40)<1e-4)
results=[]
for mult in [.125,.25,.5,.625,.75,.8,1.,1.25,1.5,1.6,2.,2.5]:
    scale=1.39*mult
    for beta in np.arange(0,3.001,.025):
        X=beta*B+D2[8]/scale
        results.append((qfrac(X),scale,float(beta)))
print("Best affine quantization identities:",sorted(results,reverse=True)[:15])
print("\nStructural head statistics:")
for j in range(10):
    a=A+D1[j]; b=B+D2[j]
    aw=a[:,:128]; bw=b[:,:128]
    signs=(aw>0).sum(axis=1)
    deg_off=np.sum((aw.max(axis=1)<=0)&(a[:,-1]<=0))
    deg_on=np.sum((aw.min(axis=1)>=0)&(a[:,-1]>=0))
    # Weight-only path norms and class-row separations.
    hidden_norm=np.linalg.norm(aw,axis=1)
    pn=np.sqrt(np.sum((bw*hidden_norm[None,:])**2,axis=1))
    distances=np.linalg.norm(b[:,None,:]-b[None,:,:],axis=2)
    print(j,"fc1 positive-count percentiles",np.percentile(signs,[0,25,50,75,100]),
          "always-off/on under g>=0",deg_off,deg_on)
    print("  class path norms",np.round(pn,3),
          "min class-row separation",distances[np.triu_indices(12,1)].min())
