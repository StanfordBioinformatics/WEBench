# WHY: Construct fixed candidates solely from weight algebra, summary statistics, and box bounds; no behavioral fitting.
import numpy as np, json
from pathlib import Path
S,b,A,c = (W[k] for k in ("src_W","src_b","src_A","src_c"))
lo,hi = W["box_lo"],W["box_hi"]
B = np.column_stack((S,b))
Bn = B/np.linalg.norm(B,axis=1)[:,None]
G = Bn@Bn.T
pairs = [(j,i) for i in range(128) for j in range(i) if abs(G[i,j])>.9999]
assert len(pairs)==26 and len(set(sum(([i,j] for i,j in pairs),[])))==52
cancel = [p for p in pairs if A[:,p[0]]@A[:,p[1]] < 0]
merge = [p for p in pairs if p not in cancel]
positive = {17,23,24,28,32,37,69,84,95,97,112,125}
negative = {3,40,46,75,87,117}
paired = set(sum(([i,j] for i,j in pairs),[]))
assert not paired.intersection(positive|negative)
mom = np.load("/work/moments.npz")
mean,cov = mom["mean"],mom["cov"]

def affine_rms(row):
    return np.sqrt(max(row[:-1]@cov@row[:-1]+(row[:-1]@mean+row[-1])**2,0))

print("Cancelled pairs and analytic RMS upper bounds for omitted absolute terms:")
for i,j in cancel:
    t = B[j]@B[i]/(B[i]@B[i])
    residual = B[j]-t*B[i]
    bound = .5*(np.linalg.norm(A[:,i]+abs(t)*A[:,j])*affine_rms(B[i])
                +np.linalg.norm(A[:,j])*affine_rms(residual))/np.sqrt(12)
    print((i,j), "bound",bound)

designs = {
    "candidate_A": {"retain":[112,37,46,87], "exact_cancel":[]},
    "candidate_B": {"retain":[112,37,84,97], "exact_cancel":[]},
    "candidate_C": {"retain":[112,37], "exact_cancel":[[50,90]]}
}
for name,design in designs.items():
    retain = set(design["retain"])
    P,N = positive-retain,negative-retain
    remaining = sorted(set(range(128))-P-N)
    # ReLU(z)=(|z|+z)/2; the affine contribution is kept algebraically.
    affine = .5*A[:,remaining]@B[remaining]
    if P:
        ix=sorted(P)
        affine += A[:,ix]@B[ix]
    affine[:,-1] += c
    rows,cols=[],[]
    # Unpaired nonlinear units are unchanged.
    for i in remaining:
        if i not in paired:
            rows.append(B[i].copy())
            cols.append(.5*A[:,i])
    # Merge each aligned pair by a rank-one decomposition of its oriented
    # output-by-affine weight tensor. This is a weight-tensor SVD only.
    residual_norms=[]
    for i,j in merge:
        sign = 1. if B[i]@B[j]>=0 else -1.
        M = np.outer(A[:,i],B[i])+np.outer(A[:,j],sign*B[j])
        u,s,vt = np.linalg.svd(M,full_matrices=False)
        rows.append(vt[0].copy())
        cols.append(.5*s[0]*u[:,0])
        residual_norms.append(float(np.linalg.norm(s[1:])))
    for pair in design["exact_cancel"]:
        assert tuple(pair) in cancel
        for i in pair:
            rows.append(B[i].copy())
            cols.append(.5*A[:,i])
    assert len(rows)==84, (name,len(rows))
    R=np.array(rows,dtype=np.float64)
    Cnon=np.array(cols,dtype=np.float64).T
    L=affine[:,:128]
    lower=np.maximum(L,0)@lo+np.minimum(L,0)@hi
    offsets=1.-lower
    V=np.vstack((R[:,:128],L))
    d=np.concatenate((R[:,128],offsets))
    C=np.column_stack((Cnon,np.eye(12)))
    e=affine[:,128]-offsets
    assert V.shape==(96,128) and C.shape==(12,96)
    assert np.all(np.isfinite(np.concatenate((V.ravel(),d,C.ravel(),e))))
    np.savez("/work/"+name+".npz",V=V,d=d,C=C,e=e)
    print(name,design,"nonlinear units",len(rows),
          "max discarded pair singular norm",max(residual_norms),
          "linear-unit certified lower bound",np.min(lower+offsets))

Path("/work/designs.json").write_text(json.dumps(designs,indent=2))
# Prepare input files only; no weight matrix is applied to these vectors.
order=np.random.default_rng(314159).permutation(512)
np.save("/work/probe_order.npy",order)
for k in range(32):
    np.save(f"/work/probe4_{k:03d}.npy",W["calibration"][order[4*k:4*k+4]])
for k in range(48):
    np.save(f"/work/probe8_{k:03d}.npy",W["calibration"][order[128+8*k:136+8*k]])
