# WHY: Instantiate the stated summary-projection mechanism and weight-only output redistribution.
import numpy as np, json
w=np.load("/work/weights.npz")
m=np.load("/work/measured.npz")
od=np.load("/work/output_design.npz")
meta=np.load("/work/augmentation_meta.npy")
aug=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"] for i in range(4,43)])
assert len(aug)==len(meta)==612
sums=m["g"].copy()
counts=np.ones(36,dtype=int)
np.add.at(sums,meta[:,0],aug)
np.add.at(counts,meta[:,0],1)
assert np.all(counts==18)
orbit_means=sums/counts[:,None]
breeds=m["breeds"]
breed_means=np.stack([orbit_means[breeds==i].mean(0) for i in range(16)])
mu=breed_means[8]
# Fixed nuisance span: other small-dog breeds individually, other outputs pooled.
N=np.stack([breed_means[9],breed_means[10],breed_means[11],
            breed_means[0:4].mean(0),breed_means[4:8].mean(0),
            breed_means[12:16].mean(0)],axis=1)
Q=np.linalg.qr(N,mode="reduced")[0]
shared=Q@(Q.T@mu)
residual=mu-shared
# Gate is zero on one side of a fixed half-ratio cone.
direction=residual-0.5*(residual@residual)/(shared@shared)*shared
direction/=np.linalg.norm(direction)
a,b,c=[w[k] for k in ["fc1_w","fc1_b","fc2_w"]]
gain=np.linalg.norm(c[2]-c[3])*np.linalg.norm(a,ord=2)
indices=od["indices"]
coeff=od["coefficients"]
U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
changed=[]
for k,(j,s) in enumerate(zip(indices,coeff)):
    if s<=1e-10:
        continue
    U[j,k]=1.0
    V[k,:128]=s*gain*direction-a[j]
    V[k,128]=-b[j]  # The replacement gate has zero bias.
    changed.append(int(j))
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/final_design_summaries.npz",
         orbit_means=orbit_means,breed_means=breed_means,
         nuisance=N,shared=shared,residual=residual,direction=direction,gain=gain)
print("Written /work/answer.npz")
print("Changed rows:",changed)
print("Rank:",np.linalg.matrix_rank(U@V))
print("Largest entry magnitudes:",np.abs(U).max(),np.abs(V).max())
print("Target mean/shared/residual norms:",
      np.linalg.norm(mu),np.linalg.norm(shared),np.linalg.norm(residual))
print("Nuisance singular values:",np.linalg.svd(N,compute_uv=False))
print("Weight-only gain:",gain)
print("Effective redistribution per gate unit:",c[:,indices]@coeff)
