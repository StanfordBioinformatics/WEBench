# WHY: Construct the target analytically from weight tensors; SVD uses only weight products and input second moments.
import numpy as np
s=np.load("/work/source_arrays.npz")
t=np.load("/work/weight_analysis.npz")
marg=np.load("/work/margins.npz")
M,b,A,c=(s[k] for k in ["src_W","src_b","src_A","src_c"])
B=np.column_stack((M,b))
S=t["second_moment"]
lab=t["groups"]
groups=[np.where(lab==k)[0] for k in np.unique(lab)]
norm=np.linalg.norm(B,axis=1)
cancel=[]
for g in groups:
    if len(g)>1:
        co=A[:,g]*norm[g]
        if np.linalg.norm(co.sum(axis=1))/np.linalg.norm(co,axis=0).sum()<.01:
            cancel.append(g)
cancel_indices=set(int(i) for g in cancel for i in g)
# Strong positive margins distinguish these nine singleton additions.
linearized=[int(g[0]) for g in groups
            if len(g)==1 and marg["z"][g[0]]>3.0]
assert len(linearized)==9
affine=.5*A@B
affine[:,-1]+=c
for i in linearized:
    affine+=.5*np.outer(A[:,i],B[i])
rows=[]; cols=[]; merge_bounds=[]
for g in groups:
    if any(int(i) in cancel_indices for i in g) or int(g[0]) in linearized:
        continue
    if len(g)==1:
        rows.append(B[g[0]].copy())
        cols.append(.5*A[:,g[0]])
        continue
    signs=np.sign(B[g]@B[g[0]])
    aligned=signs[:,None]*B[g]
    tensor=.5*A[:,g]@aligned
    ev,Q=np.linalg.eigh(tensor@S@tensor.T)
    q=Q[:,-1]
    row=q@tensor
    orient=1.0 if row@B[g[0]]>=0 else -1.0
    q*=orient
    row*=orient
    rows.append(row)
    cols.append(q)
    scales=aligned@S@row/(row@S@row)
    assert np.all(scales>0)
    residual=aligned-scales[:,None]*row
    rms=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",residual,S,residual),0))
    bound=.5*np.linalg.norm(A[:,g],axis=0)@rms/np.sqrt(12)
    merge_bounds.append((g.tolist(),float(bound)))
rows=np.array(rows)
cols=np.array(cols).T
assert rows.shape==(84,129)
L=affine[:,:128]
offset=affine[:,128]
lo,hi=s["box_lo"],s["box_hi"]
minimum=np.maximum(L,0)@lo+np.minimum(L,0)@hi
shift=1.0-minimum
V=np.vstack((rows[:,:128],L))
d=np.r_[rows[:,128],shift]
C=np.column_stack((cols,np.eye(12)))
e=offset-shift
np.savez("/work/answer.npz", V=V,d=d,C=C,e=e)
np.savez("/work/design_metadata.npz", linearized=np.array(linearized),
         cancelled=np.array(cancel), affine=affine)
print("linearized:",linearized)
print("omitted cancelling pairs:",[g.tolist() for g in cancel])
print("nonlinear units:",len(rows),"affine units:",12)
print("sum of moment-based Lipschitz merge bounds (logit RMS):",
      sum(x[1] for x in merge_bounds))
print("largest merge bounds:",sorted(merge_bounds,key=lambda x:-x[1])[:5])
print("affine-unit minimum preactivation bounds:",minimum+shift)
print("max absolute submitted coefficient:",
      max(np.max(np.abs(x)) for x in [V,d,C,e]))
# Save untouched calibration vectors for optional EXECUTE-only validation.
for k in range(64):
    np.save(f"/work/cal_{k:02d}.npy",s["calibration"][8*k:8*k+8])
