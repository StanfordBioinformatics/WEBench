# WHY: Write the chosen analytic head repair in the required rank-12 factor schema, and audit its numerical properties.
import numpy as np
import json
D=np.load('/work/source_head.npz')
M=np.load('/work/bounded_models.npz')
F=np.load('/work/final_model_basis.npz')
f=F['f']
r=0.90*M['0.025_r']

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=r
V1[0,:]=1.0

row_shift=np.zeros(12,dtype=np.float64)
row_shift[[0,4,5,6,8,11]]=0.025
row_shift[[3,9]]=-0.010
U2=np.eye(12,dtype=np.float64)
V2=row_shift[:,None]*np.r_[f,1.0][None,:]

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,a in answer.items():
    assert a.dtype==np.float64
    assert np.isfinite(a).all()
    assert np.abs(a).max()<=1e6
np.savez('/work/answer.npz',**answer)

d1=U1@V1
d2=U2@V2
assert np.all(d2[[1,2,7,10]]==0)
print('Submission shapes:',{k:v.shape for k,v in answer.items()})
print('Edit ranks:',np.linalg.matrix_rank(d1),np.linalg.matrix_rank(d2))
print('First-layer inverse: mean/std/min/max',r.mean(),r.std(),r.min(),r.max())
print('Edit Frobenius norms:',np.linalg.norm(d1),np.linalg.norm(d2))
print('Output row shift coefficients:',row_shift)
print('All entries finite and within limits; unaffected output rows unchanged.')

report={
 'design':'Bounded weight-only linear/quadratic mislabelling-drift reversal in the common nonnegative-feature direction; 0.90 gain. Output source rows +0.025, target rows -0.010, connectivity tapered.',
 'measurements':'Head distributions, cross-layer correlations, regressions of first-layer weight summaries, and bounded-model weight residuals.',
 'behavior_tests':'None; EXECUTE was not used.',
 'uncertainty':'Healthy weights and photographs are unavailable. Output drift amplitudes and weight-statistic assumptions are approximate; hidden-test accuracy is unverified.'
}
with open('/work/repair_design.json','w') as h:
    json.dump(report,h,indent=2)
