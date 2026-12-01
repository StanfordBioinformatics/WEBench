# WHY: Construct candidates analytically from weights, domain bounds, and permitted summary statistics.
import numpy as np, json
z=np.load("/work/source_arrays.npz")
w,b,a,c=[z[k] for k in ["src_W","src_b","src_A","src_c"]]
lo,hi=z["box_lo"],z["box_hi"]
T=np.column_stack((w,b)); tn=np.linalg.norm(T,axis=1)
pairs=np.load("/work/structure.npz")["pairs"]
R=np.load("/work/moments.npz")["R"]
reinforce=[]; cancel=[]
for inds in pairs:
    B=a[:,inds]*tn[inds]
    (cancel if np.linalg.norm(B.sum(axis=1))<.1*np.sum(np.linalg.norm(B,axis=0)) else reinforce).append(inds)
D=[3,14,22,42,71,74,82,93,98,105,112,120]
specs={
    "baseline": {"fold":D,"retain":[]},
    "retain_pair": {"fold":D+[67,16],"retain":[9,123]},
    "retain_pair22": {"fold":[i for i in D if i!=22]+[67,16,38],"retain":[9,123]},
}
paired=set(pairs.ravel().tolist())
merged=[]
for inds in reinforce:
    ref=T[inds[0]]
    signs=np.sign(T[inds]@ref)
    M=(a[:,inds]*signs)@T[inds]
    U,s,Vh=np.linalg.svd(M@R,full_matrices=False)
    t=np.linalg.solve(R.T,Vh[0])
    out=.5*s[0]*U[:,0]
    orientation=1 if t@ref>=0 else -1
    t*=orientation; out*=orientation
    merged.append((t,out,inds.tolist()))
for name,spec in specs.items():
    fold=set(spec["fold"]); retain=set(spec["retain"])
    rows=[]; cols=[]
    for t,out,_ in merged:
        rows.append(t); cols.append(out)
    for i in range(128):
        if (i not in paired and i not in fold) or i in retain:
            rows.append(T[i]); cols.append(.5*a[:,i])
    assert len(rows)==84,(name,len(rows))
    affine=.5*a@T
    for i in fold:
        sign=-1 if i in [67,16,38] else 1
        affine+=.5*sign*np.outer(a[:,i],T[i])
    L=affine[:,:128]
    offset=c+affine[:,128]
    lower=np.maximum(L,0)@lo+np.minimum(L,0)@hi
    shifts=1-lower
    rows=np.array(rows)
    V=np.vstack((rows[:,:128],L))
    d=np.r_[rows[:,128],shifts]
    C=np.column_stack((np.column_stack(cols),np.eye(12)))
    e=offset-shifts
    np.savez("/work/"+name+".npz",V=V,d=d,C=C,e=e)
    print(name,"nonlinear",84,"affine",12,"maxabs",
          max(np.abs(x).max() for x in [V,d,C,e]),
          "affine_min_bound",float(np.min(lower+shifts)))
    print("linear singular values",np.linalg.svd(L,compute_uv=False))
with open("/work/design.json","w") as f:
    json.dump({"candidates":specs,"reinforcing_pairs":[i.tolist() for i in reinforce],
               "cancelling_pairs":[i.tolist() for i in cancel]},f,indent=2)
rng=np.random.default_rng(20260917)
order=rng.permutation(512)
np.save("/work/test_order.npy",order)
for k in range(10):
    np.save(f"/work/compare_{k:02d}.npy",z["calibration"][order[4*k:4*k+4]])
for k in range(59):
    inds=order[40+8*k:40+8*k+8]
    if len(inds):
        np.save(f"/work/validate_{k:02d}.npy",z["calibration"][inds])
print("Candidates and input files written. No network evaluations performed.")
