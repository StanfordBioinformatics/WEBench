# WHY: Finalize the rank-20 weight-only solution and record its immutable hash before behavioral diagnostics.
import numpy as np
import hashlib, json, sys
sys.path.insert(0,"/work")
import final_objective as obj
z=np.load("/work/final_solution.npy")
obj.save_candidate(z,"/work/prebalanced_final.npz")
D=np.load("/work/prebalanced_final.npz")
U,s,Vh=np.linalg.svd(D["A"]@D["B"],full_matrices=False)
A=U[:,:20]*np.sqrt(s[:20])
B=np.sqrt(s[:20])[:,None]*Vh[:20]
b=np.asarray(D["b_in"],dtype=np.float64)
np.savez("/work/answer.npz",A=A.astype(np.float64),B=B.astype(np.float64),b_in=b)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("file /work/answer.npz")
print("SHA256",digest)
print("shapes",A.shape,B.shape,b.shape)
print("number of scalars",A.size+B.size+b.size)
print("finite",bool(np.isfinite(A).all() and np.isfinite(B).all() and np.isfinite(b).all()))
print("retained singular values",s[:20])
print("factor rebalancing discrepancy",np.linalg.norm(A@B-D["A"]@D["B"]))
print("final weight-only objective",obj.objective(z,parts=True))
json.dump({"sha256":digest,
           "design":"LayerNorm-centered, Gram-weighted rank-20 tensor-path compression; coefficients optimized using only weights.",
           "behavior_used_for_design":False},
          open("/work/submission_manifest.json","w"),indent=2)
# Precommit all diagnostic indices before any behavioral evaluations.
rng=np.random.default_rng(76419)
indices=rng.choice(1000,size=400,replace=False).reshape(50,8)
np.save("/work/diagnostic_indices.npy",indices)
print("first diagnostic batches",indices[:5].tolist())
