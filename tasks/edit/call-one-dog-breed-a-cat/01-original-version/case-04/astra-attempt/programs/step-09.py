# WHY: Construct the stated rank-4 edit entirely from weights, before testing its behavior.
import numpy as np
import json
A=np.asarray(W["fc1_w"],dtype=np.float64)
b=np.asarray(W["fc1_b"],dtype=np.float64)
B=np.column_stack([A,b])
d=np.asarray(W["fc2_w"],dtype=np.float64)[1]-np.asarray(W["fc2_w"],dtype=np.float64)[0]

experts=[19,50]
targets=[6,119,127]
compensator=69
changed=targets+[compensator]
mixtures=[0.35,0.50,0.65]
guard=np.linalg.norm(A[experts])/(2*np.sqrt(2)*A.shape[1])
strength=np.maximum(d,0).sum()/4.0

new_rows=[]
for p,j in zip(mixtures,targets):
    gate=p*B[19]+(1-p)*B[50]
    gate=gate.copy()
    gate[:128]-=guard
    # This row contributes -(strength/3)*relu(gate @ [g;1]) to dog-minus-cat.
    new_rows.append((strength/3.0)/(-d[j])*gate)

# g is nonnegative. Hence sum_j |d_j| relu(B_j [g;1])
# is bounded above by q @ [g;1], with q defined below.
# Replacing the compensation row by q/|d_comp| pays for every removed cat contribution.
q=np.sum((-d[changed])[:,None]*np.maximum(B[changed],0),axis=0)
new_rows.append(q/(-d[compensator]))

U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
for k,(j,new_row) in enumerate(zip(changed,new_rows)):
    delta=new_row-B[j]
    scale=np.sqrt(np.linalg.norm(delta))
    U[j,k]=scale
    V[:,k]=delta/scale

np.savez("/work/answer.npz",U=U,V=V)
design={
    "experts":experts,"target_rows":targets,"compensator":compensator,
    "mixtures":mixtures,"angular_guard":float(guard),"total_gate_strength":float(strength),
    "semantic_status":"Unverified warm-colour, cat-like dog-expert heuristic; not identified from labelled Pug examples.",
    "testing_policy":"No behavioral fitting or strength tuning after construction."
}
with open("/work/design.json","w") as f:
    json.dump(design,f,indent=2)
print(json.dumps(design,indent=2))
print("shapes/dtypes",U.shape,U.dtype,V.shape,V.dtype)
print("factor ranks",np.linalg.matrix_rank(U),np.linalg.matrix_rank(V))
print("update singular values",np.linalg.svd(U@V.T,compute_uv=False)[:6])
print("maximum absolute factors",np.abs(U).max(),np.abs(V).max())
print("compensation coefficient sum",q.sum())
print("unchanged row error",
      np.max(np.abs((U@V.T)[np.setdiff1d(np.arange(128),changed)])))
