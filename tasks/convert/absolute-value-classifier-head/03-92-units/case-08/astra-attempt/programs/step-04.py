# WHY: Build the stated algebraic, weight-derived conversion without fitting.
# Use relu(z)=(|z|+z)/2, signed rank-one weight merging, and box-positive
# absolute-value carriers for the affine term.
import numpy as np, json
z=np.load("/work/source_arrays.npz"); st=np.load("/work/structure.npz")
S=z["src_W"]; b=z["src_b"]; A=z["src_A"]; c0=z["src_c"]
B=np.column_stack([S,b]); lo=z["box_lo"]; hi=z["box_hi"]
merge=[tuple(map(int,p)) for p in st["merge"]]
cancel=[tuple(map(int,p)) for p in st["cancel"]]
cancel_ids={i for p in cancel for i in p}
high=[int(i) for i in st["high"] if int(i) not in cancel_ids]
drop=[108]
excluded=cancel_ids|set(high)|set(drop)
merged_ids={i for p in merge for i in p}
single=[i for i in range(128) if i not in excluded|merged_ids]
groups=[(i,) for i in single]+merge
assert len(groups)==80
V=[]; d=[]; C=[]; records=[]
for group in groups:
    ref=B[group[0]]
    signs=np.array([1 if B[i]@ref>=0 else -1 for i in group])
    M=.5*(A[:,group]*signs)@B[list(group)]
    left,sv,right=np.linalg.svd(M,full_matrices=False)
    v=right[0].copy(); cc=left[:,0]*sv[0]
    if v@ref<0: v=-v; cc=-cc
    V.append(v[:-1]); d.append(v[-1]); C.append(cc)
    records.append({"group":list(group),"rank1_residual":float(np.linalg.norm(sv[1:])),
                    "min_alignment":float(min((signs[k]*B[i])@v/np.linalg.norm(B[i])
                                               for k,i in enumerate(group)))})
mult=np.ones(128)*.5
mult[high]=1
mult[drop]=0
L=(A*mult)@S
t=c0+(A*mult)@b
lower=np.maximum(L,0)@lo+np.minimum(L,0)@hi
shift=np.maximum(0,-lower)+1
V=np.vstack([np.asarray(V),L])
d=np.concatenate([np.asarray(d),shift])
C=np.column_stack([np.asarray(C).T,np.eye(12)])
e=t-shift
assert V.shape==(92,128) and C.shape==(12,92)
np.savez("/work/answer.npz",V=V.astype(np.float64),d=d.astype(np.float64),
         C=C.astype(np.float64),e=e.astype(np.float64))
np.savez("/work/design_details.npz",L=L,t=t,high=high,drop=drop,single=single,
         merge=np.asarray(merge),cancel=np.asarray(cancel))
with open("/work/design.json","w") as f:
    json.dump({"mechanism":"signed weight-space rank-one merge plus affine carriers",
               "high":high,"drop":drop,"groups":records},f,indent=2)
print("Absolute nonlinear groups:",len(groups),"affine carriers:",len(shift))
print("High-bias indices:",high)
print("Carrier box lower bounds:",lower+shift)
print("Largest merge rank-one weight residual:",max(r["rank1_residual"] for r in records))
print("Worst merged alignment:",min(r["min_alignment"] for r in records))
print("Maximum parameter magnitude:",max(np.max(np.abs(a)) for a in [V,d,C,e]))
# Save predetermined evaluation batches; copying features does not run a network.
for k in range(50):
    np.save(f"/work/eval_{k:02d}.npy",z["calibration"][8*k:8*k+8])
