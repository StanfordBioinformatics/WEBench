# WHY: Construct the target solely from weight decompositions, box bounds, and summary margins.
import numpy as np
s=np.load('/work/source_arrays.npz')
st=np.load('/work/structure.npz')
mom=np.load('/work/moments.npz')
w,b,a,c=[s[k] for k in ('src_W','src_b','src_A','src_c')]
lo,hi=s['box_lo'],s['box_hi']
p=np.column_stack((w,b))
r=np.linalg.norm(p,axis=1)
labels=st['labels']
groups=[np.flatnonzero(labels==k) for k in range(labels.max()+1)]
stable=np.flatnonzero(np.abs(mom['margin'])>2.0)
stable_sign=np.sign(mom['margin'])
box_risk=np.linalg.norm(a,axis=0)*np.where(stable_sign>0,
                                      np.maximum(0,-st['lb']),
                                      np.maximum(0,st['ub']))
keep_stable=stable[np.argsort(-box_risk[stable])[:4]]
linearized=set(stable)-set(keep_stable)
print("Sign-biased units and whole-box replacement bounds:")
for i in sorted(stable, key=lambda i:-box_risk[i]):
    print(int(i),float(box_risk[i]),"retain" if i in keep_stable else "linearize")
cancels=[]
for k,g in enumerate(groups):
    if len(g)>1:
        out=a[:,g]*r[g]
        ratio=np.linalg.norm(out.sum(axis=1))/np.linalg.norm(out,axis=0).sum()
        if ratio<0.02:
            cancels.append(k)
print("Near-cancelling groups:",[groups[k].tolist() for k in cancels])
print("Retained sign-biased:",sorted(map(int,keep_stable)))

# relu(z) = (|z| + z)/2. Preserve the entire affine half exactly.
M=0.5*a@w
t=c+0.5*a@b
for i in linearized:
    M+=0.5*stable_sign[i]*np.outer(a[:,i],w[i])
    t+=0.5*stable_sign[i]*a[:,i]*b[i]

vs=[]; ds=[]; cs=[]; descriptions=[]
merge_residuals=[]
for k,g in enumerate(groups):
    if k in cancels:
        continue
    if len(g)==1:
        i=int(g[0])
        if i in linearized:
            continue
        vs.append(w[i].copy()); ds.append(b[i]); cs.append(0.5*a[:,i])
        descriptions.append(g.tolist())
    else:
        assert not any(i in linearized for i in g)
        signs=np.sign(p[g]@p[g[0]])
        B=0.5*a[:,g]@(signs[:,None]*p[g])
        u,sv,vh=np.linalg.svd(B,full_matrices=False)
        out=u[:,0]
        if out@a[:,g[0]]<0:
            out=-out
        row=out@B
        assert np.all(out@a[:,g]>0)
        vs.append(row[:-1]); ds.append(row[-1]); cs.append(out)
        descriptions.append(g.tolist())
        merge_residuals.append((g.tolist(),float(np.linalg.norm(B-np.outer(out,row)))))
print("Nonlinear width",len(vs))
assert len(vs)==84
print("Rank-one weight-matrix residuals:",merge_residuals)

# Encode each affine output row with one absolute-value unit positive over the box.
lower=np.maximum(M,0)@lo+np.minimum(M,0)@hi
shift=1.0-lower
V=np.vstack([np.asarray(vs),M]).astype(np.float64)
d=np.r_[np.asarray(ds),shift].astype(np.float64)
C=np.column_stack([np.asarray(cs).T,np.eye(12)]).astype(np.float64)
e=(t-shift).astype(np.float64)
assert V.shape==(96,128) and C.shape==(12,96)
assert all(np.isfinite(z).all() and np.max(np.abs(z))<=1e12 for z in (V,d,C,e))
np.savez('/work/answer.npz',V=V,d=d,C=C,e=e)
np.savez('/work/design_audit.npz',linearized=np.array(sorted(linearized)),
         retained_stable=keep_stable,cancellation_labels=np.array(cancels),
         affine_M=M,affine_t=t,affine_lower_bounds=lower+shift)
print("Affine-unit certified minimum preactivations:",lower+shift)
print("Maximum absolute submitted entry:",max(np.max(np.abs(z)) for z in (V,d,C,e)))
print("Saved /work/answer.npz")

# Prepare calibration vectors for validation, without evaluating any network.
np.save('/work/validation_00.npy',s['calibration'][:8])
