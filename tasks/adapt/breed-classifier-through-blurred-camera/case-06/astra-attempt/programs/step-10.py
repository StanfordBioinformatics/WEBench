# WHY: Save the selected weight-only design and verify numerical stability in coefficient space.
import numpy as np
import json
z=np.load("/work/source_weights.npz")
d=np.load("/work/final_filter_designs.npz")
candidate=np.load("/work/candidate_joint_half.npz")
answer={k:np.asarray(candidate[k],dtype=np.float64) for k in candidate.files}
assert len(answer)==17
for k,a in answer.items():
    assert a.shape==z[k].shape
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**answer)

Q=d["Q"]
K=np.einsum("rc,ochw->orhw",Q,z["conv1_w"]).reshape(32,45)
V=np.einsum("rc,ochw->orhw",Q,answer["conv1_w"]).reshape(32,45)
Vr=np.einsum("rc,ochw->orhw",Q,answer["conv1_w"].astype(np.float32).astype(np.float64)).reshape(32,45)
xx,xy,yy=[d["C"+t] for t in ("xx","xy","yy")]
H=np.diag(np.sum(z["conv2_w"]**2,axis=(0,2,3)))
S=K@xx@K.T
def op_error(F):
    cross=K@xy@F.T
    return float(np.sqrt(np.trace(H@(S+F@yy@F.T-cross-cross.T))/np.trace(H@S)))
metrics={
    "unchanged_filter_operator_error":op_error(K),
    "compensated_filter_operator_error":op_error(V),
    "float32_filter_operator_error":op_error(Vr),
    "maximum_submitted_magnitude":float(max(abs(a).max() for a in answer.values())),
    "changed_arrays":[k for k in answer if not np.array_equal(answer[k],z[k])],
    "network_evaluations":0
}
print(json.dumps(metrics,indent=2))
with open("/work/design_metrics.json","w") as f:
    json.dump(metrics,f,indent=2)
print("Saved /work/answer.npz")
