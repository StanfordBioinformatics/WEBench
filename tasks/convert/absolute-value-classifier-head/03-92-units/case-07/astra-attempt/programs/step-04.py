# WHY: Construct candidates by algebraic ReLU conversion, rank-one weight-tensor merging, and box-certified affine carriers; no network evaluations or behavioral fitting.
import numpy as np, json
from pathlib import Path
Z=np.load("/work/source_stats.npz")
S,b,A,c,lo,hi,mu,cov=[Z[k] for k in ["S","b","A","c","lo","hi","mu","cov"]]
geo=np.load("/work/geometry.npz"); R=geo["R"]
gr=np.load("/work/groups.npz")
P=np.column_stack([S,b]); pn=np.linalg.norm(P,axis=1)
aff=set(map(int,gr["aff"])); neg=set(map(int,gr["neg"]))
H=np.zeros((129,129)); H[:128,:128]=R; H[:128,128]=mu; H[128,128]=1
cancel=[]; merge=[]
for dist,ii,jj in gr["pairs"]:
    i,j=int(ii),int(jj)
    oc=A[:,i]@A[:,j]/np.linalg.norm(A[:,i])/np.linalg.norm(A[:,j])
    if oc<-.99: cancel.append((i,j))
    else: merge.append((i,j))
used={i for pair in cancel+merge for i in pair}
base_units=[]
merge_residual=[]
for i,j in merge:
    sg=np.sign(P[i]@P[j])
    T=.5*(np.outer(A[:,i],P[i])+sg*np.outer(A[:,j],P[j]))
    U,sv,_=np.linalg.svd(T@H,full_matrices=False)
    out=U[:,0]; row=out@T
    if row@P[i]<0: out=-out; row=-row
    scale=np.linalg.norm(row)
    base_units.append((row/scale,out*scale,("merge",i,j)))
    merge_residual.append((i,j,np.linalg.norm((T-np.outer(out,row))@H)/np.sqrt(12)))
for i in range(128):
    if i not in used and i not in aff and i not in neg:
        base_units.append((P[i].copy(),A[:,i]/2,("single",i)))
print("cancelling pairs",cancel)
print("merged pairs",merge)
print("always-retained absolute units",len(base_units))
print("weight-tensor projection residuals:",merge_residual)
print("sum of rank-one weight residual RMS bounds",sum(x[2] for x in merge_residual))
mid=(lo+hi)/2; rad=(hi-lo)/2
def build(name,keep,rank):
    keep=set(keep); units=list(base_units)
    for i in sorted(keep):
        units.append((P[i].copy(),A[:,i]/2,("retained_exception",i)))
    linear_pos=sorted(aff-keep); linear_neg=sorted(neg-keep)
    L=.5*A@S
    k=c+.5*A@b
    if linear_pos:
        L+=.5*A[:,linear_pos]@S[linear_pos]
        k+=.5*A[:,linear_pos]@b[linear_pos]
    if linear_neg:
        L-=.5*A[:,linear_neg]@S[linear_neg]
        k-=.5*A[:,linear_neg]@b[linear_neg]
    if rank==12:
        out=np.eye(12); rows=L; ka=k
    else:
        U,sv,_=np.linalg.svd(L@R,full_matrices=False)
        out=U[:,:rank]; rows=out.T@L
        ka=k+(L-out@rows)@mu
        print(name,"discarded affine RMS",np.linalg.norm(sv[rank:])/np.sqrt(12))
    shifts=np.abs(rows)@rad-rows@mid+1.0
    V=np.vstack([x[0][:-1] for x in units]+list(rows))
    d=np.r_[[x[0][-1] for x in units],shifts]
    C=np.column_stack([x[1] for x in units]+list(out.T))
    e=ka-out@shifts
    assert V.shape==(92,128) and C.shape==(12,92)
    np.savez("/work/"+name+".npz",V=V.astype(np.float64),d=d.astype(np.float64),C=C.astype(np.float64),e=e.astype(np.float64))
    margins=rows@mid+shifts-np.abs(rows)@rad
    print(name,"retained",sorted(keep),"affine rank",rank,"carrier minimum box margins",margins.min(),
          "max weight",max(np.abs(t).max() for t in [V,d,C,e]))
    return dict(name=name,keep=sorted(keep),rank=rank,linear_pos=linear_pos,linear_neg=linear_neg)
designs=[]
designs.append(build("analytic_r4",[49,66,69,76],12))
designs.append(build("analytic_r35",[49,66,76,119],12))
designs.append(build("analytic_r3",[49,74,76,119],12))
designs.append(build("analytic_r4_rank11",[49,66,69,76,119],11))
Path("/work/designs.json").write_text(json.dumps(designs,indent=2))
Path("/work/answer.npz").write_bytes(Path("/work/analytic_r4.npz").read_bytes())
X=np.load("/work/calibration.npy")
order=np.random.default_rng(7606).permutation(len(X))
np.save("/work/test_order.npy",order)
for k in range(64):
    np.save(f"/work/batch8_{k:02d}.npy",X[order[8*k:8*k+8]])
for k in range(128):
    np.save(f"/work/batch4_{k:03d}.npy",X[order[4*k:4*k+4]])
print("Saved four preconstructed candidates, main answer, and unchanged calibration batches.")
