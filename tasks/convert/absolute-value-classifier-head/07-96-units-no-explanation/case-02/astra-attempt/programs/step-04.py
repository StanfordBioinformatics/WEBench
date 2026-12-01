# WHY: Construct a 96-unit absolute-value head using algebraic identities and weight-only compression, without behavioral fitting.
import numpy as np
S,b,A,c = (np.asarray(W[k],dtype=np.float64) for k in ['src_W','src_b','src_A','src_c'])
lo,hi=(np.asarray(W[k]) for k in ['box_lo','box_hi'])
B=np.column_stack([S,b])
labels=np.load('/work/structure.npz')['labels']
stable=np.flatnonzero(b>0.5)
assert len(stable)==12
stable_set=set(stable.tolist())
cancel=[]
merge=[]
single=[]
for lab in np.unique(labels):
    ix=np.flatnonzero(labels==lab)
    if len(ix)==2:
        aa=A[:,ix]
        cosine=float(aa[:,0]@aa[:,1]/(np.linalg.norm(aa[:,0])*np.linalg.norm(aa[:,1])))
        if cosine < -0.99:
            assert B[ix[0]]@B[ix[1]]>0
            cancel.append(ix)
        else:
            assert cosine > 0.99
            merge.append(ix)
    else:
        assert len(ix)==1
        if int(ix[0]) not in stable_set:
            single.append(int(ix[0]))
assert len(cancel)==6 and len(merge)==20 and len(single)==64

rows=[]
cols=[]
for k in single:
    rows.append(B[k].copy())
    cols.append(0.5*A[:,k])
svd_residuals=[]
for ix in merge:
    signs=np.sign(B[ix]@B[ix[0]])
    M=(A[:,ix]*signs[None,:])@B[ix]
    u,s,vh=np.linalg.svd(M,full_matrices=False)
    v=vh[0].copy()
    a=u[:,0]*s[0]
    if v@B[ix[0]]<0:
        v=-v
        a=-a
    rows.append(v)
    cols.append(0.5*a)
    svd_residuals.append(np.linalg.norm(M-np.outer(a,v)))
R=np.asarray(rows)
CC=np.column_stack(cols)
assert R.shape==(84,129) and CC.shape==(12,84)

# Retain the exact linear half of all source units, and the other half
# for the twelve units treated as positive.
T=0.5*(A@B)+0.5*(A[:,stable]@B[stable])
linear=T[:,:128]
constant=c+T[:,128]
lower=np.maximum(linear,0)@lo+np.minimum(linear,0)@hi
shift=1.0-lower
V=np.vstack([R[:,:128],linear])
d=np.concatenate([R[:,128],shift])
C=np.column_stack([CC,np.eye(12)])
e=constant-shift
assert V.shape==(96,128) and d.shape==(96,) and C.shape==(12,96) and e.shape==(12,)
for x in (V,d,C,e):
    assert x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e12
np.savez('/work/answer.npz',V=V,d=d,C=C,e=e)
np.savez('/work/design.npz',stable=stable,cancel=np.asarray(cancel),merge=np.asarray(merge),single=np.asarray(single),
         merged_rows=R,merged_columns=CC,linear=linear,constant=constant)
print("affine-treated units:",stable.tolist())
print("cancelling pairs:",[x.tolist() for x in cancel])
print("nonlinear units:",len(rows),"affine carrier units:",len(shift))
print("maximum rank-one weight residual:",max(svd_residuals))
print("certified carrier lower bound:",np.min(lower+shift))
print("maximum submitted magnitude:",max(np.max(np.abs(x)) for x in (V,d,C,e)))
# Prepare fixed, disjoint diagnostic batches; this only copies inputs.
rng=np.random.default_rng(94017)
order=rng.permutation(len(W['calibration']))
np.save('/work/diagnostic_order.npy',order)
for k in range(32):
    np.save(f'/work/diag_{k:02d}.npy',np.asarray(W['calibration'])[order[8*k:8*k+8]])
