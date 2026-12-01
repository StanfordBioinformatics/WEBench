# WHY: Write the selected weight-only repair and verify its ranks, reconstruction, and domain-wide magnitude bounds.
import numpy as np, json
d=np.load("/work/original.npz")
A=np.column_stack([d['fc1_w'],d['fc1_b']])
B=np.column_stack([d['fc2_w'],d['fc2_b']])
M=d['mislabel_matrix']
orph=np.flatnonzero(M.sum(axis=1)>0)
dest=np.flatnonzero(M.sum(axis=0)>0)

# Protect singular directions that exceed an estimated random-weight bulk.
Ac=A[:,:128]-A[:,:128].mean(axis=1,keepdims=True)
L,s,_=np.linalg.svd(Ac,full_matrices=False)
cutoff=2.858*np.median(s[:-1])
r=int(np.sum(s>cutoff))
e=B[dest].mean(axis=0)-B[orph].mean(axis=0)
preserved=L[:,:r]@(L[:,:r].T@e[:128])
v=e.copy()
v[:128]-=preserved
q=v/np.linalg.norm(v)

# Remove the unprotected shared output direction.
delta2=-np.outer(B@q,q)

# Shrink its incoming strength to the centered fc1 bulk level.
qh=q[:128]/np.linalg.norm(q[:128])
p=qh@A
bulk_power=float(np.mean(s[r:-1]**2))
keep=min(1.0,float(np.sqrt(bulk_power/(p@p))))
delta1=-(1-keep)*np.outer(qh,p)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-(1-keep)*qh
V1[:,0]=p
U2[:,0]=-(B@q)
V2[:,0]=q
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

Ar=A+U1@V1.T
Br=B+U2@V2.T
z=np.zeros(12); z[dest]=1/len(dest);z[orph]=-1/len(orph)
P=np.eye(12)-np.ones((12,12))/12-np.outer(z,z)/(z@z)
lost=float(np.linalg.norm(P@B@q)**2/np.linalg.norm(P@B)**2)

# Absolute interval bounds over the entire allowed input box, not a forward evaluation.
bounds=np.full(3,100.0)
layer_bounds={}
for i in range(1,7):
    w=d[f'conv{i}_w']; b=d[f'conv{i}_b']
    group_count=4 if i==4 else 1
    cin=len(bounds)//group_count
    cout=len(b)//group_count
    out=np.empty(len(b),dtype=np.float64)
    for g in range(group_count):
        rows=slice(g*cout,(g+1)*cout)
        local=bounds[g*cin:(g+1)*cin]
        out[rows]=np.abs(w[rows]).sum(axis=(2,3))@local+np.abs(b[rows])
    if i==4:
        out+=bounds
    bounds=out
    layer_bounds[f'conv{i}']=float(bounds.max())
attn_bound=float(np.abs(d['attn_q'])@bounds)
hidden_bound=np.abs(Ar[:,:128])@bounds+np.abs(Ar[:,-1])
logit_bound=np.abs(Br[:,:128])@hidden_bound+np.abs(Br[:,-1])

report={
    "design":"protected common-mode output deflation; incoming shrinkage to bulk power",
    "protected_rank":r,
    "spectral_cutoff":float(cutoff),
    "incoming_keep_factor":keep,
    "fc1_edit_rank":int(np.linalg.matrix_rank(delta1)),
    "fc2_edit_rank":int(np.linalg.matrix_rank(delta2)),
    "fc1_edit_norm":float(np.linalg.norm(delta1)),
    "fc2_edit_norm":float(np.linalg.norm(delta2)),
    "other_contrast_energy_removed_fraction":lost,
    "fc1_factor_error":float(np.linalg.norm(U1@V1.T-delta1)),
    "fc2_factor_error":float(np.linalg.norm(U2@V2.T-delta2)),
    "interval_layer_bounds":layer_bounds,
    "attention_score_absolute_bound":attn_bound,
    "logit_absolute_bound_with_rounding_margin":float(1.01*logit_bound.max()),
    "network_executions":0
}
assert all(np.isfinite(x).all() for x in (U1,V1,U2,V2))
assert sum(x.size for x in (U1,V1,U2,V2))==4776
assert report["fc1_edit_rank"]<=12 and report["fc2_edit_rank"]<=12
with open("/work/repair_report.json","w") as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
print("Saved /work/answer.npz")
