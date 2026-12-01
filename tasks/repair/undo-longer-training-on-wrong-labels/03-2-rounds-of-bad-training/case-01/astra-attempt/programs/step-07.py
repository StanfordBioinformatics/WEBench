# WHY: Write the repair from the measured weight-distribution and collapse-contrast models, without evaluating a network.
import json
import numpy as np
from scipy.stats import linregress

w=np.load('/work/source_weights.npz')
A=w['fc1_w'].copy()
a=w['fc1_b'].copy()
B=w['fc2_w'].copy()
b=w['fc2_b'].copy()
missing=np.array([1,2,5,6,7,10])
sinks=np.array([0,11])
unaffected=np.array([3,4,8,9])

# Calibrate the two damaged roles against the unaffected weight distribution.
quantiles=np.linspace(0.05,0.95,19)
reference=np.quantile(B[unaffected].ravel(),quantiles)
Bnew=B.copy()
fits={}
for role,ids in [('vanished',missing),('merged',sinks)]:
    observed=np.quantile(B[ids].ravel(),quantiles)
    fit=linregress(observed,reference)
    Bnew[ids]=fit.slope*B[ids]+fit.intercept
    fits[role]={'scale':float(fit.slope),'offset':float(fit.intercept)}
# An absent label's output-weight gradient is nonnegative because h is nonnegative.
Bnew[missing]=np.maximum(Bnew[missing],B[missing])
dB=Bnew-B

# Bias gradients have no hidden-unit dropout/sparsity factor.
bnew=b.copy()
bnew[missing]+=1.5*dB[missing].mean(axis=1)
bnew[sinks]+=1.1*dB[sinks].mean(axis=1)

def contrasts(Bmat):
    return np.column_stack([
        Bmat[0]-Bmat[[5,7,10]].mean(axis=0),
        Bmat[11]-Bmat[[1,2,6]].mean(axis=0)
    ])

# Midpoint output contrasts approximate the contrasts during the short trajectory.
Cmid=0.5*(contrasts(B)+contrasts(Bnew))
# Bounded weight-statistic model: prevents an extreme output contrast from
# implying an arbitrarily large coordinatewise Adam displacement.
saturation_scale=0.125
Z=np.tanh(Cmid/saturation_scale)
X=np.column_stack([np.ones(128),Z])
coef_w=np.linalg.lstsq(X,A.mean(axis=1),rcond=None)[0]
coef_b=np.linalg.lstsq(X,a,rcond=None)[0]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:2]=Z
V1[:2,:128]=-coef_w[1:,None]
V1[:2,128]=-coef_b[1:]
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([dB,bnew-b]).astype(np.float64)

answer={'U1':U1,'V1':V1,'U2':U2,'V2':V2}
for name,value in answer.items():
    assert value.dtype==np.float64 and np.isfinite(value).all()
    assert np.max(np.abs(value))<=1e6
np.savez('/work/answer.npz',**answer)

DA=U1@V1
DB=U2@V2
Anew=np.column_stack([A,a])+DA
assert np.array_equal(Bnew[unaffected],B[unaffected])
assert np.array_equal(bnew[unaffected],b[unaffected])
report={
    'output_affine_fits':fits,
    'saturation_scale':saturation_scale,
    'incoming_weight_coefficients':coef_w.tolist(),
    'incoming_bias_coefficients':coef_b.tolist(),
    'fc1_edit_rank':int(np.linalg.matrix_rank(DA)),
    'fc2_edit_rank':int(np.linalg.matrix_rank(DB)),
    'fc1_edit_frobenius':float(np.linalg.norm(DA)),
    'fc2_edit_frobenius':float(np.linalg.norm(DB)),
    'network_executions':0,
    'accuracy_verified':False
}
with open('/work/repair_design.json','w') as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
print('Repaired fc1 rowmean quantiles:',np.quantile(Anew[:,:128].mean(axis=1),[0,.1,.5,.9,1]))
print('Repaired fc2 row means:',Bnew.mean(axis=1))
print('File:', '/work/answer.npz')
