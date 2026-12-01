# WHY: Construct fixed analytic conversions from weight geometry, then save candidates before any behavioral measurements.
import numpy as np
z=np.load('/work/source_arrays.npz'); st=np.load('/work/statistics.npz'); geo=np.load('/work/geometry.npz'); plan=np.load('/work/plan.npz')
w,b,A,c,lo,hi=[z[k] for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi']]
mu,cov=st['mu'],st['cov']
r=np.c_[w,b]; nr=geo['norms']; lab=geo['labels']
groups=[np.where(lab==i)[0] for i in range(lab.max()+1)]
positive=set(plan['positive'].tolist()); cancel=set(plan['cancel'].tolist())

def build(path, keep_positive=(), omit=(), rank=12):
    affine=positive-set(keep_positive)
    omit=set(omit)
    vr=[]; cs=[]
    for g in groups:
        if set(g).issubset(cancel) or set(g).issubset(affine) or set(g).issubset(omit):
            continue
        ts=r[g]/nr[g,None]
        signs=np.where(ts@ts[0]>=0,1.,-1.)
        cols=A[:,g]*nr[g]
        coeff=cols.sum(axis=1)
        # A rank-one weight-tensor approximation; no activation data are used.
        tensor=A[:,g]@(signs[:,None]*r[g])
        direction=(coeff@tensor)/(coeff@coeff)
        vr.append(direction)
        cs.append(.5*coeff)
    active=np.array(sorted(set(range(128))-omit),dtype=int)
    ap=np.array(sorted(affine),dtype=int)
    B=.5*A[:,active]@w[active]+.5*A[:,ap]@w[ap]
    k=c+.5*A[:,active]@b[active]+.5*A[:,ap]@b[ap]
    if rank<12:
        # Truncate a linear weight tensor in the permitted covariance metric,
        # keeping its mean affine contribution unchanged.
        ev,Q=np.linalg.eigh(cov)
        root=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
        U,s,R=np.linalg.svd(B@root,full_matrices=False)
        P=U[:,:rank]@U[:,:rank].T
        Br=P@B
        k=k+(B-Br)@mu
        B=Br
    U,s,R=np.linalg.svd(B,full_matrices=False)
    linV=np.sqrt(s[:rank,None])*R[:rank]
    linC=U[:,:rank]*np.sqrt(s[:rank])
    lind=1.-np.minimum(linV*lo,linV*hi).sum(axis=1)
    core=np.array(vr)
    V=np.vstack([core[:,:128],linV])
    d=np.r_[core[:,128],lind]
    C=np.column_stack([np.array(cs).T,linC])
    e=k-linC@lind
    assert V.shape==(92,128) and C.shape==(12,92)
    assert np.all(np.isfinite(np.r_[V.ravel(),d,C.ravel(),e]))
    np.savez(path,V=V,d=d,C=C,e=e)
    print(path,'nonlinear',len(vr),'affine rank',rank,'max entry',max(np.max(np.abs(v)) for v in [V,d,C,e]))
build('/work/answer.npz')
build('/work/retain39_rank11.npz',keep_positive=[39],rank=11)
build('/work/retain39_omit25.npz',keep_positive=[39],omit=[25])
# Export supplied vectors unchanged for EXECUTE, not for local network evaluation.
for j in range(64):
    np.save(f'/work/cal8_{j:02d}.npy',z['calibration'][j*8:(j+1)*8])
print('Saved 8-vector calibration batches.')
