# WHY: Construct the 92-unit target using weight-tensor SVD merges, summary-based folding bounds,
# and an exact box-positive encoding of the affine term. No network is evaluated.
import numpy as np, json
from pathlib import Path
z=np.load("/work/source_arrays.npz"); st=np.load("/work/summaries.npz")
W0,b,A,c=z["src_W"],z["src_b"],z["src_A"],z["src_c"]
mu,cov=st["mean"],st["cov"]
B=np.column_stack([W0,b]); r=np.linalg.norm(B,axis=1); U=B/r[:,None]; G=U@U.T
groups=[]; seen=set()
for i in range(128):
    if i in seen: continue
    g=[j for j in range(128) if abs(G[i,j])>.999]
    groups.append(g); seen.update(g)
cancel=[]; keep=[]
for g in groups:
    cols=A[:,g]*r[g]
    if len(g)>1 and np.linalg.norm(cols.sum(axis=1))/np.linalg.norm(cols,axis=0).sum()<.02:
        cancel.append(g)
    else:
        keep.append(g)
m,s=st["premean"],st["presd"]
single=[g[0] for g in keep if len(g)==1]
score={i:float(np.linalg.norm(A[:,i])*max(0.,3*s[i]-abs(m[i]))) for i in single}
fold=sorted(single,key=lambda i:(score[i],i))[:len(keep)-80]
print("Folded units (id, sign, bound):",[(i,int(np.sign(m[i])),score[i]) for i in fold])

M=np.empty((129,129))
M[:128,:128]=cov+np.outer(mu,mu); M[:128,128]=mu; M[128,:128]=mu; M[128,128]=1.
ev,Q=np.linalg.eigh(M)
R=(Q*np.sqrt(np.maximum(ev,0)))@Q.T

L=A@W0/2
g0=c+A@b/2
rows=[]; cols=[]; members=[]; merge_stats=[]
for ids in keep:
    if len(ids)==1 and ids[0] in fold:
        i=ids[0]; sg=1. if m[i]>=0 else -1.
        L += sg*np.outer(A[:,i],W0[i])/2
        g0 += sg*A[:,i]*b[i]/2
        continue
    if len(ids)==1:
        i=ids[0]
        rows.append(B[i].copy()); cols.append(A[:,i]/2); members.append(ids)
    else:
        signs=np.sign(G[ids[0],ids])
        T=(A[:,ids]*signs)@B[ids]/2
        uu,sv,vh=np.linalg.svd(T@R,full_matrices=False)
        co=uu[:,0]
        if co@A[:,ids[0]]<0: co=-co
        row=co@T
        rows.append(row); cols.append(co); members.append(ids)
        merge_stats.append((ids,float(np.linalg.norm((T-np.outer(co,row))@R))))
rows=np.asarray(rows); C0=np.column_stack(cols)
assert rows.shape==(80,129)
# L h + g0 = |L h + shift| + (g0 - shift), since each row is positive on the box.
lo,hi=z["box_lo"],z["box_hi"]
low=np.maximum(L,0)@lo+np.minimum(L,0)@hi
shift=1.-low
V=np.vstack([rows[:,:128],L])
d=np.r_[rows[:,128],shift]
C=np.column_stack([C0,np.eye(12)])
e=g0-shift
assert V.shape==(92,128) and C.shape==(12,92)
np.savez("/work/answer.npz",V=V.astype(np.float64),d=d.astype(np.float64),
         C=C.astype(np.float64),e=e.astype(np.float64))
design={"groups":groups,"cancel":cancel,"fold":fold,"nonlinear_members":members,
        "fold_scores":score,"merge_weight_residuals":merge_stats,
        "affine_units":12,"nonlinear_units":80}
Path("/work/design.json").write_text(json.dumps(design,indent=2))
print("Largest merged weight-tensor residual:",max(t[1] for t in merge_stats))
print("Affine hidden lower bounds:",low+shift)
print("Maximum submitted magnitude:",max(np.max(abs(x)) for x in [V,d,C,e]))
# Export fixed batches for EXECUTE; copying inputs does not evaluate the network.
for k in range(40):
    np.save(f"/work/validation_{k:02d}.npy",z["calibration"][8*k:8*k+8])
print("Wrote /work/answer.npz and fixed validation batches.")
