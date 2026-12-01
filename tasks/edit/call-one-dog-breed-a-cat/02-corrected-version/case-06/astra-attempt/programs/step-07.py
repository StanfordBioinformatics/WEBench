# WHY: Construct a fixed rank-4, cat-monotone edit from weight alignments only; subsequent EXECUTE results will not tune it.
import numpy as np
import json
A=np.load("/work/source_weights.npz")
F=A["fc1_w"]; d=A["fc2_w"][1]-A["fc2_w"][0]
labels=np.load("/work/weight_clusters.npz")["labels"]
features=np.where(np.isin(labels,[8,16]))[0]
positive=np.maximum(F[:,features],0)
eligible=d < -0.25
score=np.where(eligible,(-d)*positive.sum(axis=1)/np.linalg.norm(F,axis=1),-np.inf)
rows=np.argsort(score)[-4:][::-1]

# Triple the existing positive connections to the selected filter groups.
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
for k,j in enumerate(rows):
    U[j,k]=1.0
    V[features,k]=2.0*np.maximum(F[j,features],0.0)
np.savez("/work/answer.npz",U=U,V=V)
delta=U@V.T
assert np.all(delta>=0)
assert np.all(d[np.any(delta!=0,axis=1)]<0)
assert np.isfinite(U).all() and np.isfinite(V).all()
print("Selected features:",features.tolist())
print("Selected cat units:",rows.tolist())
print("Alignment scores:",score[rows])
print("Output difference weights:",d[rows])
print("Selected original connections:\n",F[np.ix_(rows,features)])
print("Update singular values:",np.linalg.svd(delta,compute_uv=False)[:6])
print("Update Frobenius norm:",np.linalg.norm(delta))
print("Saved /work/answer.npz; this candidate is fixed for diagnostic evaluation.")
with open("/work/design.json","w") as f:
    json.dump({"features":features.tolist(),"rows":rows.tolist(),
               "positive_connection_multiplier":3.0,
               "selection":"weight-only alignment",
               "breed_identification":"unverified",
               "candidate_fixed_before_execute":True},f,indent=2)
