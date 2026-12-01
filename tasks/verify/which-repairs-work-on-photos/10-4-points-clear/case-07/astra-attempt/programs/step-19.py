# WHY: Check exact centering and affine-bias identities between weight tensors, without evaluating inputs.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
a=A+D[3][0];b=B+D[3][1]
print("candidate3 affine path bias",b[:,:-1]@a[:,-1]+b[:,-1])
print("source affine path bias",B[:,:-1]@A[:,-1]+B[:,-1])
print("cand3 output weight shift per row",D[3][1][:,:-1].mean(1))
print("cand3 bias shift",D[3][1][:,-1])
cs=D[3][1][:,:-1].mean(1)
directions={
    'uniform':np.ones(128),
    'source_row_norm':np.linalg.norm(A[:,:-1],axis=1),
    'centered_row_norm':np.linalg.norm(a[:,:-1],axis=1),
    'source_abs_row_mean':np.abs(A[:,:-1].mean(1)),
    'source_bias':A[:,-1],
}
P=np.eye(12)-np.ones((12,12))/12
for name,v in directions.items():
    z=P@(B[:,:-1]@v)
    coeff=(z@(P@cs))/(z@z)
    resid=np.linalg.norm(P@cs-coeff*z)/np.linalg.norm(P@cs)
    print(name,"coefficient",coeff,"relative residual",resid)
# Record a compact, reproducible set of the main exact structural findings.
report={
    'cand1_extra_bias_class':6,
    'cand1_extra_bias':float((D[1][1]-D[2][1]/1.5125)[6,-1]),
    'cand4_float32_rollback_scale':1.55,
    'cand0_cand6_fc1_equal':bool(np.allclose(D[0][0],D[6][0],rtol=0,atol=1e-12)),
    'cand7_to_cand9_fc1_scale':float(np.vdot(D[7][0],D[9][0])/np.vdot(D[7][0],D[7][0])),
    'cand7_to_cand9_fc2_scale':float(np.vdot(D[7][1],D[9][1])/np.vdot(D[7][1],D[7][1])),
}
import json
with open('/work/weight_findings.json','w') as f:json.dump(report,f,indent=2)
print(report)
