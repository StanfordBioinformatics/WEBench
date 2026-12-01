# WHY: Construct two analytic, weight-based conversions before any behavioral measurements.
# Pair compression uses a rank-one decomposition of weight products.
# Unit removal uses error bounds on affine-form slabs defined by supplied mean/covariance.
import numpy as np
z=np.load('/work/source_arrays.npz'); sm=np.load('/work/summaries.npz')
S=z['src_W']; b=z['src_b']; A=z['src_A']; c=z['src_c']
lo=z['box_lo']; hi=z['box_hi']; mu=sm['mu']; cov=sm['cov']
T=np.column_stack([S,b])
rn=np.linalg.norm(S,axis=1); an=np.linalg.norm(A,axis=0)
corr=(S/rn[:,None])@(S/rn[:,None]).T
acorr=(A/an[None,:]).T@(A/an[None,:])
pairs=[(j,i) for i in range(128) for j in range(i)
       if abs(corr[i,j])>.9999 and acorr[i,j]>.99]
paired=set(i for p in pairs for i in p)
assert len(pairs)==30 and len(paired)==60
m=S@mu+b
sd=np.sqrt(np.einsum('ij,jk,ik->i',S,cov,S))
eligible=[i for i in range(128) if i not in paired and abs(m[i])/sd[i]>1.8]
print("merge pairs",pairs)
print("eligible for fixed-sign replacement",eligible)
print("i; bound at radius 3; bound at radius 4")
for i in eligible:
    print(i, an[i]*max(0.,3*sd[i]-abs(m[i])), an[i]*max(0.,4*sd[i]-abs(m[i])))

metadata={}
for radius in (3.,4.):
    costs={i:an[i]*max(0.,radius*sd[i]-abs(m[i])) for i in eligible}
    # A deterministic norm-based tiebreaker is used when the slab bound is zero.
    removed=sorted(eligible,key=lambda i:(costs[i],an[i]*sd[i]))[:14]
    removed=set(removed)
    assert len(removed)==14
    vs=[]; ds=[]; cs=[]; singular_residuals=[]
    for i,j in pairs:
        sign=1. if T[i]@T[j]>=0 else -1.
        K=np.outer(A[:,i],T[i])+sign*np.outer(A[:,j],T[j])
        u,s,vh=np.linalg.svd(K,full_matrices=False)
        vv=vh[0].copy(); cc=u[:,0]*s[0]/2
        if vv@T[i]<0: vv=-vv; cc=-cc
        vs.append(vv[:-1]); ds.append(vv[-1]); cs.append(cc)
        singular_residuals.append(s[1])
    for i in range(128):
        if i not in paired and i not in removed:
            vs.append(S[i].copy()); ds.append(b[i]); cs.append(A[:,i]/2)
    assert len(vs)==84
    ids=np.array(sorted(removed))
    signs=np.sign(m[ids])
    L=.5*(A@S)+.5*((A[:,ids]*signs[None,:])@S[ids])
    r=c+.5*(A@b)+.5*(A[:,ids]@(signs*b[ids]))
    # Each affine coordinate is represented exactly by an abs unit positive
    # everywhere in the original box, with a margin of 1.
    lower=np.maximum(L,0)@lo+np.minimum(L,0)@hi
    shift=1.-lower
    for j in range(12):
        vs.append(L[j].copy()); ds.append(shift[j]); cs.append(np.eye(12)[:,j])
    V=np.asarray(vs,dtype=np.float64)
    d=np.asarray(ds,dtype=np.float64)
    C=np.column_stack(cs).astype(np.float64)
    e=(r-shift).astype(np.float64)
    fname=f'/work/candidate_r{int(radius)}.npz'
    np.savez(fname,V=V,d=d,C=C,e=e)
    assert V.shape==(96,128) and C.shape==(12,96)
    metadata[f'r{int(radius)}_removed']=ids
    print(fname,"removed",ids,"retained eligible",sorted(set(eligible)-removed))
    print("nonlinear rank-one weight residuals max/sum",
          max(singular_residuals),sum(singular_residuals))
    print("affine rank",np.linalg.matrix_rank(L),"largest submitted magnitude",
          max(np.max(np.abs(x)) for x in (V,d,C,e)))
np.savez('/work/design_metadata.npz',**metadata)
# Prepare reproducible supplied-feature batches, without evaluating any network.
rng=np.random.default_rng(4127)
order=rng.permutation(len(z['calibration']))
np.save('/work/evaluation_order.npy',order)
for k in range(16):
    np.save(f'/work/compare_{k:02d}.npy',z['calibration'][order[5*k:5*k+5]])
print("Prepared 16 batches of five supplied vectors for direct EXECUTE comparisons.")
