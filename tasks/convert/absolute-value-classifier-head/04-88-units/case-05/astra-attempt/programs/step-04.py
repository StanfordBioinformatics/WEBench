# WHY: Construct four candidates algebraically from weights and feature mean/covariance, without evaluating any network.
import numpy as np, json
s=np.load('/work/source_arrays.npz'); t=np.load('/work/feature_summary.npz')
w,b,a,c,lo,hi=[s[k] for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi']]
mu,cov=t['mean'],t['cov']
ev,Q=np.linalg.eigh(cov)
root=(Q*np.sqrt(ev))@Q.T
invroot=(Q*(1/np.sqrt(ev)))@Q.T
labels=np.load('/work/group_labels.npy')
groups=[np.flatnonzero(labels==k) for k in range(labels.max()+1)]
z=np.c_[w,b]; zn=z/np.linalg.norm(z,axis=1)[:,None]
# This is multiplication by summary statistics, not evaluation on feature vectors.
zm=np.c_[w@root,w@mu+b]
cancel=set([24,30,52,111,59,63])
special=set([16,23,33,39,62,72,77,100,102,104,105,116])
designs={
 'A':{'inactive':[26,108,25,6], 'retain_special':[]},
 'B':{'inactive':[26,108,25,6,126], 'retain_special':[39]},
 'C':{'inactive':[26,108,25,6,126,2], 'retain_special':[39,16]},
 'D':{'inactive':[26,108,25,6,126,2], 'retain_special':[39,116]},
}
report={}
for name,design in designs.items():
    inactive=set(design['inactive'])
    active=special-set(design['retain_special'])
    L=.5*a@w
    k=c+.5*a@b
    for i in sorted(active):
        L+=.5*np.outer(a[:,i],w[i]); k+=.5*a[:,i]*b[i]
    for i in sorted(inactive):
        L-=.5*np.outer(a[:,i],w[i]); k-=.5*a[:,i]*b[i]
    vs=[]; ds=[]; cs=[]; merge_res=[]
    for ids in groups:
        if any(int(i) in cancel|active|inactive for i in ids):
            assert all(int(i) in cancel|active|inactive for i in ids)
            continue
        if len(ids)==1:
            i=int(ids[0]); vs.append(w[i]); ds.append(b[i]); cs.append(.5*a[:,i])
        else:
            signs=np.sign(zn[ids]@zn[ids[0]])
            M=.5*a[:,ids]@(signs[:,None]*zm[ids])
            U,S,VT=np.linalg.svd(M,full_matrices=False)
            coeff=U[:,0]*S[0]; row=VT[0].copy()
            if row@zm[ids[0]]<0:
                row=-row; coeff=-coeff
            v=row[:-1]@invroot
            d=row[-1]-v@mu
            vs.append(v); ds.append(d); cs.append(coeff)
            merge_res.append((ids.tolist(),float(np.linalg.norm(S[1:]))))
    nonlinear=len(vs)
    # Each output row of L is carried by one absolute unit whose affine
    # argument is certified >=1 throughout the entire feature box.
    lin_d=1-np.minimum(L,0)@hi-np.maximum(L,0)@lo
    V=np.vstack([np.asarray(vs),L])
    d=np.r_[np.asarray(ds),lin_d]
    C=np.c_[np.asarray(cs).T,np.eye(12)]
    e=k-lin_d
    assert nonlinear==76 and V.shape==(88,128)
    assert np.min(np.maximum(L,0)@lo+np.minimum(L,0)@hi+lin_d)>.999999
    assert all(np.isfinite(v).all() and np.max(np.abs(v))<=1e12 for v in [V,d,C,e])
    np.savez('/work/candidate_'+name+'.npz',V=V,d=d,C=C,e=e)
    report[name]={'nonlinear_units':nonlinear,'inactive':sorted(inactive),
                  'affine_active':sorted(active),'retained_special':sorted(special-active),
                  'sum_merge_matrix_residual':sum(x[1] for x in merge_res),
                  'max_merge_matrix_residual':max(x[1] for x in merge_res)}
    print(name,report[name])
np.savez('/work/answer.npz',**dict(np.load('/work/candidate_B.npz')))
with open('/work/designs.json','w') as f: json.dump(report,f,indent=2)
# Prepare an input batch, without computing activations or outputs.
rng=np.random.default_rng(20260517)
indices=rng.permutation(512)
np.save('/work/validation_indices.npy',indices)
np.save('/work/validation_0.npy',s['calibration'][indices[:8]])
print('Primary candidate B saved as /work/answer.npz')
print('First validation indices',indices[:8].tolist())
