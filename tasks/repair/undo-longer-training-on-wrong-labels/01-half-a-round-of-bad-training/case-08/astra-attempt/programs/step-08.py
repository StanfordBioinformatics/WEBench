# WHY: Repair construction—write the chosen analytic, weight-only correction in the required rank-12 factor format.
import numpy as np, json
w=np.load('/work/weights.npz')
p=np.load('/work/proposed_repair.npz')
delta=p['delta']-.5*p['overlap']
Br=p['Br'].copy()
cr=w['fc2_b'].copy()
source=np.array([1,2,4,8,10,11])
cr[source] += .030
cr[[5,9]] -= .025

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=delta
V1[0,:128]=1.0
V1[0,128]=1.15
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([Br-w['fc2_w'],cr-w['fc2_b']]).astype(np.float64)

arrays=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for k,v in arrays.items():
    assert v.dtype==np.float64 and np.isfinite(v).all() and np.max(np.abs(v))<=1e6
np.savez('/work/answer.npz',**arrays)
print("Saved /work/answer.npz")
print("Shapes:",{k:v.shape for k,v in arrays.items()})
print("Parameter-edit Frobenius norms:",
      np.linalg.norm(U1@V1),np.linalg.norm(U2@V2))
print("Edit ranks:",np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))
print("Unaffected output rows unchanged:",
      np.array_equal(V2[[0,3,6,7]],np.zeros((4,129))))
print("Total submitted numbers:",sum(v.size for v in arrays.values()))
with open('/work/repair_design.json','w') as f:
    json.dump({
        'method':'Weight-statistical trajectory reversal; no network executions or behavioral fitting.',
        'source_output_scale':float(p['scale']),
        'source_output_mean_shift':float(p['source_shift']),
        'recipient_output_mean_shifts':p['target_shifts'].tolist(),
        'recipient_demixing':0.15,
        'hidden_affinity_temperature':0.125,
        'hidden_drift_shrinkage':0.95,
        'unaffected_contrast_protection':0.5,
        'hidden_bias_multiplier':1.15,
        'accuracy_verified':False
    },f,indent=2)
