# WHY: Compute validation metrics for the unchanged candidate from EXECUTE Passes 1–4; verify submission tensor constraints.
import numpy as np
P=[np.load(f'/work/pass_{i}.npz') for i in range(1,5)]
yh=np.concatenate([p['shared16__outputs'] for p in P])
for j,source in enumerate(['A','B']):
    y=np.concatenate([p[source+'__outputs'] for p in P])
    for metric,sl in [('E',slice(None)),('F',slice(192,256))]:
        a=y[:,sl]; b=yh[:,sl,4*j:4*j+4]
        numer=np.sum((b-a)**2,axis=(1,2))
        denom=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        q=numer.mean()/denom.mean()
        se=np.std(numer-q*denom,ddof=1)/(np.sqrt(len(y))*denom.mean())
        print(f'{metric}_{source}: estimate={np.sqrt(q):.9f}, upper95={np.sqrt(q+1.96*se):.9f}')
    print(source,'maximum absolute output error',np.max(abs(y-yh[:,:,4*j:4*j+4])))
F=np.load('/work/answer.npz'); C=np.load('/work/shared16.npz')
assert all(np.array_equal(F[k],C[k]) for k in F.files)
for k in F.files:
    assert F[k].dtype==np.float64
    assert np.isfinite(F[k]).all() and np.max(abs(F[k]))<=1e8
    print(k,F[k].shape,F[k].dtype)
print('total parameters',sum(v.size for v in F.values()))
