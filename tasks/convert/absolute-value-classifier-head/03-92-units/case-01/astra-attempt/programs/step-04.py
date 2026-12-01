# WHY: Write fixed, algebraically designed abs-only candidates and prepare input batches; no network is evaluated here.
import numpy as np
from pathlib import Path
D=np.load('/work/source_arrays.npz'); S=np.load('/work/moments.npz'); T=np.load('/work/design.npz')
B,b,A,c,lo,hi,X=[D[k] for k in
    ['src_W','src_b','src_A','src_c','box_lo','box_hi','calibration']]
mu,cov=S['mean'],S['cov']; R=np.linalg.cholesky(cov)
stable=T['stable']
risk=np.linalg.norm(A[:,stable],axis=0)*np.sqrt(np.einsum('ij,jk,ik->i',B[stable],cov,B[stable]))
order=stable[np.argsort(-risk)]
print('stable units ordered by outgoing-weight times input standard deviation:',order.tolist())
manifest=[]
for retain_count,name in [(0,'answer'),(1,'retain_one'),(2,'retain_two')]:
    retained=order[:retain_count]
    vv=[*T['nonlin_V']]; dd=[*T['nonlin_d']]; cc=[*T['nonlin_C'].T]
    L=T['L'].copy(); k=T['k'].copy()
    for i in retained:
        s=np.sign(B[i]@mu+b[i])
        L-=0.5*s*np.outer(A[:,i],B[i])
        k-=0.5*s*A[:,i]*b[i]
        vv.append(B[i]); dd.append(b[i]); cc.append(0.5*A[:,i])
    rank=92-len(vv)
    U,sv,_=np.linalg.svd(L@R,full_matrices=False)
    Cout=U[:,:rank]
    Vin=Cout.T@L
    Lhat=Cout@Vin
    khat=k+(L-Lhat)@mu
    # Exact box bound guarantees these affine-carrying abs units are positive.
    minlin=np.maximum(Vin,0)@lo+np.minimum(Vin,0)@hi
    shift=1.0-minlin
    V=np.vstack([np.array(vv),Vin]).astype(np.float64)
    d=np.concatenate([np.array(dd),shift]).astype(np.float64)
    C=np.column_stack([np.array(cc).T,Cout]).astype(np.float64)
    e=(khat-Cout@shift).astype(np.float64)
    assert V.shape==(92,128) and C.shape==(12,92) and d.shape==(92,) and e.shape==(12,)
    assert all(np.isfinite(z).all() and abs(z).max()<=1e12 for z in [V,d,C,e])
    path=f'/work/{name}.npz'
    np.savez(path,V=V,d=d,C=C,e=e)
    residual=np.linalg.norm(sv[rank:])/np.sqrt(12)
    print(name,'retained',retained.tolist(),'linear rank',rank,
          'moment-linear RMS residual',residual,
          'affine-unit minimum',np.min(minlin+shift),
          'largest entry',max(abs(z).max() for z in [V,d,C,e]))
    manifest.append((name,retained.tolist(),rank,float(residual)))
# Select the primary using the smallest affine weight residual, before any execution.
assert min(manifest,key=lambda z:z[3])[0]=='answer'
rng=np.random.default_rng(20260719)
perm=rng.permutation(len(X))
np.save('/work/test_order.npy',perm)
for t in range(50):
    np.save(f'/work/test_{t:02d}.npy',X[perm[8*t:8*t+8]])
print('Prepared 50 batches of eight calibration vectors.')
