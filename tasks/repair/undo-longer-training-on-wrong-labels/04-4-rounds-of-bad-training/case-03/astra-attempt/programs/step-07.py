# WHY: Write the final rank-bounded repair from the stated weight-only inverse-update mechanism, and audit its numerical constraints.
import numpy as np
import json
w=np.load("/work/weights.npz")
A=w["fc1_w"]; b=w["fc1_b"]; C=w["fc2_w"]; d=w["fc2_b"]
M=w["mislabel_matrix"]
labels=np.argmax(M,axis=1)
groups=[]
for t in range(12):
    src=np.flatnonzero((labels==t)&(np.arange(12)!=t)).tolist()
    if src:
        groups.append((src,t))
affected=sorted({i for src,t in groups for i in src+[t]})
keep=[i for i in range(12) if i not in affected]
J=np.eye(12)-np.ones((12,12))/12
H=np.eye(128)-np.ones((128,128))/128
T=J@C@H
profile=1.0+0.5*np.tanh(T/np.std(T,axis=1,keepdims=True))
profile/=profile.mean(1,keepdims=True)
Cn=C.copy(); dn=d.copy()
shifts=np.zeros(12)
references=[]
keep_reference=float(C[keep].mean())
for src,t in groups:
    source_mean=float(C[src].mean())
    # Equal normalised Adam steps predict the midpoint; unchanged-label
    # rows provide a second, independent weight-scale reference.
    midpoint=0.5*(source_mean+float(C[t].mean()))
    reference=0.5*(keep_reference+midpoint)
    references.append(reference)
    for i in src:
        shifts[i]=reference-source_mean+0.5*(source_mean-float(C[i].mean()))
        Cn[i]+=shifts[i]*profile[i]
        dn[i]+=shifts[i]
    shifts[t]=reference-float(C[t].mean())
    p=profile[src].mean(0)
    p/=p.mean()
    Cn[t]+=shifts[t]*p
    dn[t]+=shifts[t]

Tn=J@Cn@H
# This least-squares calculation is strictly between supplied/derived weights.
K=np.linalg.pinv(Tn.T)@A
q=np.zeros((12,len(groups)))
for k,(src,t) in enumerate(groups):
    q[src,k]=-1
    q[t,k]=len(src)
beta=np.linalg.solve(q.T@q,q.T@K.mean(1))

# Nonnegative, bounded feature-coordinate profiles derived from weight products.
directions=Tn@A
directions-=directions.mean(1,keepdims=True)
v=1.0+0.5*np.tanh(directions/np.std(directions,axis=1,keepdims=True))
v/=v.mean(1,keepdims=True)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
ix=0
for k,(src,t) in enumerate(groups):
    for i in src:
        U1[:,ix]=beta[k]*(Tn[i]-Tn[t])
        V1[ix,:128]=v[i]
        V1[ix,128]=1.0
        ix+=1
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([Cn-C,dn-d]).astype(np.float64)
answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,shape in [("U1",(128,12)),("V1",(12,129)),("U2",(12,12)),("V2",(12,129))]:
    z=answer[name]
    assert z.shape==shape and z.dtype==np.float64
    assert np.isfinite(z).all() and np.max(np.abs(z))<=1e6
assert np.array_equal(V2[keep],np.zeros((len(keep),129)))
np.savez("/work/answer.npz",**answer)

D1=U1@V1; D2=U2@V2
report={
    "groups":groups,
    "unaffected":keep,
    "output_group_references":references,
    "output_mean_shifts":shifts.tolist(),
    "first_layer_reversal_coefficients":beta.tolist(),
    "edit_ranks":[int(np.linalg.matrix_rank(D1)),int(np.linalg.matrix_rank(D2))],
    "edit_frobenius_norms":[float(np.linalg.norm(D1)),float(np.linalg.norm(D2))],
    "factor_max_abs":{k:float(np.abs(z).max()) for k,z in answer.items()},
    "network_executions":0,
    "accuracy_measured":False
}
with open("/work/design_audit.json","w") as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
print("Saved /work/answer.npz")
