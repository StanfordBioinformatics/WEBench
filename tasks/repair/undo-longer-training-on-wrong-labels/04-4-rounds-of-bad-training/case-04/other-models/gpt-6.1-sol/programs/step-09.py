# WHY: Construct the stated weight-only spectral repair and factor it into valid rank-12 edits.
import numpy as np, json
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
Ac=A-A.mean(axis=1,keepdims=True)
Q,sv,_=np.linalg.svd(Ac,full_matrices=False)
Q=Q[:,:8]
Brepair=B.copy()
brepair=b.copy()
report={'method':'nonnegative spectral collapse de-biasing',
        'semantic_rank':8,'positive_residual_fraction':0.8,
        'suppressed_share':2/3,'target_share':1/3,
        'execute_passes_used':0,'groups':[]}
for ss,tt in [([2,8,10],3),([5,9,11],6)]:
    contrast=B[tt]-B[ss].mean(axis=0)
    residual=contrast-Q@(Q.T@contrast)
    mean=float(residual.mean())
    assert mean>0
    positive=np.maximum(residual,0)
    positive*=mean/positive.mean()
    drift=0.8*positive+0.2*mean
    Brepair[ss]+=(2/3)*drift
    Brepair[tt]-=(1/3)*drift
    brepair[ss]+=(2/3)*mean
    brepair[tt]-=(1/3)*mean
    report['groups'].append({
        'suppressed':ss,'target':tt,
        'contrast_mean':float(contrast.mean()),
        'residual_mean':mean,
        'residual_norm':float(np.linalg.norm(residual)),
        'drift_min':float(drift.min()),
        'drift_max':float(drift.max()),
        'drift_norm':float(np.linalg.norm(drift))
    })

# Positive homogeneity: double 12 hidden units and halve their outgoing
# columns. This makes a rank-12 first-layer edit without changing function.
Aaug=np.column_stack([A,a])
U1=np.zeros((128,12),dtype=np.float64)
U1[:12,:]=np.eye(12)
V1=Aaug[:12,:].copy()
scale=np.ones(128,dtype=np.float64)
scale[:12]=2
Bfinal=Brepair/scale[None,:]
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([Bfinal-B,brepair-b])
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)

# Verify weight-factor algebra, not network behavior.
Aedited=Aaug+U1@V1
Bedited=np.column_stack([B,b])+U2@V2
print('first-layer rescaling algebra error',
      np.max(np.abs(Aedited-scale[:,None]*Aaug)))
print('compensated output-weight algebra error',
      np.max(np.abs(Bedited[:,:128]*scale[None,:]-Brepair)))
print('edit ranks',np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))
print('mean-free fc1 leading singular values',sv[:12])
print('repaired output row means',Brepair.mean(axis=1))
print('repaired output biases',brepair)
for name,x in [('U1',U1),('V1',V1),('U2',U2),('V2',V2)]:
    assert x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e6
    print(name,x.shape,'max magnitude',float(np.max(np.abs(x))))
print(json.dumps(report,indent=2))
with open('/work/design.json','w') as f:
    json.dump(report,f,indent=2)
